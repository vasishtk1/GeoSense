"""Phase 1: train the baseline geocell classifier.

Run from the repo root on a GPU runtime:
    python -m training.train

Add --quick for a few minutes of training on a small slice, to check that
everything works before the long run. Add --resume after a disconnect to
continue from the last uploaded epoch.

Add --teacher to also learn from the CLIP teacher's labels (Phase 3, see
training/distill.py). Run training.teacher_head first.

Every epoch saves the latest weights and the best weights so far (by
validation accuracy) and uploads them to the private model repo.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import keras
import pandas as pd
import tensorflow as tf

from data.hub import pull
from .dataset import cell_centers_xyz, make_dataset, shard_files
from .distill import TARGETS_FOLDER, load_teacher, teacher_lookup
from .hub import fetch_folder, push_folder
from .model import build_model, unfreeze_top


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="/content/geosense-data")
    p.add_argument("--runs-dir", default="/content/runs")
    p.add_argument("--run", default="baseline", help="name of this run, also its folder in the model repo")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--head-epochs", type=int, default=2, help="round 1: only the new layer trains")
    p.add_argument("--finetune-epochs", type=int, default=6, help="round 2: the top of the body trains too")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-4, help="starting rate, eases to near zero")
    p.add_argument("--unfreeze", type=int, default=100, help="layers at the top of the body to train in round 2")
    p.add_argument("--tau-km", type=float, default=75.0, help="how far partial credit spreads, 0 for one-hot")
    p.add_argument("--teacher", action="store_true", help="also learn from the teacher's labels")
    p.add_argument("--teacher-weight", type=float, default=0.7, help="share of the target from the teacher")
    p.add_argument("--teacher-temp", type=float, default=1.0, help="above 1 spreads the teacher's guesses out")
    p.add_argument("--steps-per-epoch", type=int, default=0, help="0 means one pass over the training set")
    p.add_argument("--val-steps", type=int, default=0, help="0 means the whole validation set")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="random start, for offline tests")
    p.add_argument("--resume", action="store_true", help="continue from the last epoch in the model repo")
    p.add_argument("--quick", action="store_true", help="short trial run, nothing uploaded")
    args = p.parse_args(argv)
    if args.quick:
        args.run = "quick"
        args.head_epochs, args.finetune_epochs = 1, 1
        args.steps_per_epoch, args.val_steps = 30, 5
        args.no_upload = True
    return args


def learning_rate(epoch, args):
    """Round 1 uses a flat rate. Round 2 eases down along a cosine curve."""
    if epoch < args.head_epochs:
        return args.head_lr
    progress = (epoch - args.head_epochs) / max(1, args.finetune_epochs)
    return args.finetune_lr * 0.5 * (1 + math.cos(math.pi * progress))


class SaveEachEpoch(keras.callbacks.Callback):
    """Save last and best weights plus history, then upload the run folder."""

    def __init__(self, run_dir, args, state):
        super().__init__()
        self.run_dir, self.args, self.state = run_dir, args, state

    def on_epoch_end(self, epoch, logs=None):
        logs = {k: float(v) for k, v in (logs or {}).items()}
        logs["epoch"] = epoch + 1
        logs["learning_rate"] = learning_rate(epoch, self.args)
        self.state["history"].append(logs)
        self.state["epochs_done"] = epoch + 1

        self.model.save_weights(self.run_dir / "last.weights.h5")
        if logs.get("val_top1", -1) > self.state["best_val_top1"]:
            self.state["best_val_top1"] = logs["val_top1"]
            self.state["best_epoch"] = epoch + 1
            self.model.save_weights(self.run_dir / "best.weights.h5")
        (self.run_dir / "state.json").write_text(json.dumps(self.state, indent=2))

        if not self.args.no_upload:
            try:
                push_folder(self.run_dir, self.args.run, f"{self.args.run}: epoch {epoch + 1}")
                print(f"\nuploaded epoch {epoch + 1}", flush=True)
            except Exception as e:  # a failed upload should not stop training
                print(f"\nupload failed, will retry next epoch: {e}", flush=True)


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="top1"),
            keras.metrics.TopKCategoricalAccuracy(5, name="top5"),
        ],
    )


def main(argv=None):
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    run_dir = Path(args.runs_dir) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "tfrecords").exists():
        print("downloading the dataset from Hugging Face", flush=True)
        pull(data_dir, token=os.environ.get("HF_TOKEN"))

    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    else:
        print("no GPU found, training will be very slow", flush=True)

    cells = pd.read_csv(data_dir / "geocells.csv")
    centers = cell_centers_xyz(cells)
    num_train = len(pd.read_parquet(data_dir / "metadata" / "train.parquet", columns=["id"]))
    steps = args.steps_per_epoch or num_train // args.batch_size

    teacher = None
    if args.teacher:
        path = Path(args.runs_dir) / TARGETS_FOLDER / "targets.npz"
        if not path.exists():
            fetch_folder(TARGETS_FOLDER, args.runs_dir)
        ids, top_cells, logits = load_teacher(path)
        teacher = teacher_lookup(ids, top_cells, logits, len(cells), args.teacher_temp)
        print(f"teacher labels for {len(ids)} photos, weight {args.teacher_weight}", flush=True)

    train_ds = make_dataset(shard_files(data_dir, "train"), centers, args.batch_size, True, args.tau_km,
                            teacher=teacher, teacher_weight=args.teacher_weight)
    val_ds = make_dataset(shard_files(data_dir, "val"), centers, args.batch_size, False, args.tau_km)
    if args.val_steps:
        val_ds = val_ds.take(args.val_steps)

    model, body = build_model(len(cells), pretrained=not args.no_pretrained)
    state = {"epochs_done": 0, "best_val_top1": -1.0, "best_epoch": 0, "history": [], "config": vars(args)}

    if args.resume:
        fetch_folder(args.run, args.runs_dir)
        state = json.loads((run_dir / "state.json").read_text())
        model.load_weights(run_dir / "last.weights.h5")
        print(f"resuming after epoch {state['epochs_done']}", flush=True)

    print(f"{num_train} training photos, {len(cells)} cells, {steps} steps per epoch", flush=True)
    callbacks = [
        keras.callbacks.LearningRateScheduler(lambda e: learning_rate(e, args)),
        SaveEachEpoch(run_dir, args, state),
    ]
    total = args.head_epochs + args.finetune_epochs
    start = time.time()

    if state["epochs_done"] < args.head_epochs:
        print("round 1: training the new layer only", flush=True)
        compile_model(model, args.head_lr)
        model.fit(train_ds, validation_data=val_ds, steps_per_epoch=steps,
                  initial_epoch=state["epochs_done"], epochs=args.head_epochs, callbacks=callbacks)

    if state["epochs_done"] < total:
        print(f"round 2: fine-tuning the top {args.unfreeze} layers of the body", flush=True)
        unfreeze_top(body, args.unfreeze)
        compile_model(model, args.finetune_lr)
        model.fit(train_ds, validation_data=val_ds, steps_per_epoch=steps,
                  initial_epoch=state["epochs_done"], epochs=total, callbacks=callbacks)

    minutes = (time.time() - start) / 60
    print(f"done in {minutes:.0f} min, best validation top-1 {state['best_val_top1']:.3f} "
          f"at epoch {state['best_epoch']}, weights in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
