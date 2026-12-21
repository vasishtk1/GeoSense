"""Phase 3, step 2: teach the CLIP summaries to guess geocells, and score the teacher.

Run from the repo root after training.teacher_embed:
    python -m training.teacher_head

CLIP's 768 number summaries already describe the photo, so turning them into
a geocell guess only needs a small network (one hidden layer). It trains in a
few minutes, on the same partial credit targets as the browser model.

Then two things happen:

1. Score. The teacher is scored on the test set exactly like the browser
   model, which shows how much better a big model does. This is also the
   rough ceiling for distillation: the student will not beat its teacher.

2. Labels for the student. The teacher writes down its top 32 guesses (as
   raw scores) for every training photo. These must come from a teacher that
   never trained on that photo: on photos it trained on, it would mostly
   repeat the true answer with full confidence, and there would be nothing
   extra to learn from it. So the training photos are split into 5 parts, and
   each part is labeled by a head trained on the other 4 (out-of-fold labels).

Output, in runs/teacher/:
  head/head.weights.h5, head/state.json   the head trained on all training photos
  results/results.json, predictions.csv   test scores, same format as training.evaluate
  targets/targets.npz                     ids, cells (n by 32) and logits for the student
"""

import argparse
import json
import math
import os
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers

from data.hub import pull
from .dataset import cell_centers_xyz, soft_targets
from .hub import fetch_folder, push_folder
from .metrics import cell_countries, score
from .teacher_embed import REPO_FOLDER as EMBED_FOLDER

TOP_K = 32


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="/content/geosense-data")
    p.add_argument("--runs-dir", default="/content/runs")
    p.add_argument("--hidden", type=int, default=1024, help="hidden layer size, 0 for a single linear layer")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3, help="starting rate, eases to near zero")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--tau-km", type=float, default=75.0)
    p.add_argument("--folds", type=int, default=5, help="parts for the out-of-fold student labels")
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--no-upload", action="store_true")
    return p.parse_args(argv)


def load_split(emb_dir, meta_dir, split):
    """Embeddings for one split, with each photo's location from the metadata, in the same order."""
    d = np.load(Path(emb_dir) / f"{split}.npz")
    ids = d["ids"].astype(str)
    meta = pd.read_parquet(Path(meta_dir) / f"{split}.parquet", columns=["id", "lat", "lon", "cell", "country"])
    meta = meta.assign(id=meta["id"].astype(str)).set_index("id").loc[ids].reset_index()
    return d["emb"].astype(np.float32), meta


def build_head(dim, num_cells, hidden=1024, dropout=0.3):
    inputs = keras.Input((dim,), name="embedding")
    x = inputs
    if hidden:
        x = layers.Dense(hidden, activation="gelu")(x)
        x = layers.Dropout(dropout)(x)
    logits = layers.Dense(num_cells, name="cells")(x)
    return keras.Model(inputs, logits, name="teacher_head")


def make_ds(emb, meta, centers, batch_size, tau_km, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((emb, meta["lat"].to_numpy(np.float32), meta["lon"].to_numpy(np.float32)))
    if shuffle:
        ds = ds.shuffle(len(emb), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    return ds.map(lambda e, lat, lon: (e, soft_targets(lat, lon, centers, tau_km))).prefetch(tf.data.AUTOTUNE)


def train_head(args, num_cells, centers, train, val=None, epochs=None):
    """Train a fresh head. With val, keep the epoch with the best validation top-1."""
    emb, meta = train
    epochs = epochs or args.epochs
    model = build_head(emb.shape[1], num_cells, args.hidden, args.dropout)
    model.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.CategoricalAccuracy(name="top1")],
    )
    # the same cosine curve over args.epochs, so a shorter run matches the start of a longer one
    schedule = keras.callbacks.LearningRateScheduler(
        lambda e: args.lr * 0.5 * (1 + math.cos(math.pi * e / args.epochs)))
    callbacks = [schedule]
    best = {}
    if val is not None:
        class KeepBest(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if logs["val_top1"] > best.get("val_top1", -1):
                    best.update(val_top1=float(logs["val_top1"]), epoch=epoch + 1,
                                weights=self.model.get_weights())
        callbacks.append(KeepBest())
    model.fit(
        make_ds(emb, meta, centers, args.batch_size, args.tau_km, shuffle=True),
        validation_data=None if val is None else make_ds(*val, centers, args.batch_size, args.tau_km),
        epochs=epochs, callbacks=callbacks, verbose=2,
    )
    if best:
        model.set_weights(best.pop("weights"))
    return model, best


def predict_logits(model, emb, batch_size=4096):
    return model.predict(emb, batch_size=batch_size, verbose=0)


def top_k(logits, k):
    """The k highest scoring cells per photo, best first, with their raw scores."""
    result = tf.math.top_k(logits, k)
    return result.indices.numpy(), result.values.numpy()


def out_of_fold_logits(args, num_cells, centers, train, epochs, seed=0):
    """Logits for every training photo from a head that never saw that photo."""
    emb, meta = train
    folds = np.random.default_rng(seed).permutation(len(emb)) % args.folds
    logits = np.zeros((len(emb), num_cells), np.float32)
    for f in range(args.folds):
        held = folds == f
        print(f"fold {f + 1} of {args.folds}: training on {(~held).sum()} photos", flush=True)
        model, _ = train_head(args, num_cells, centers, (emb[~held], meta[~held]), epochs=epochs)
        logits[held] = predict_logits(model, emb[held])
    return logits


def main(argv=None):
    args = parse_args(argv)
    data_dir, runs_dir = Path(args.data_dir), Path(args.runs_dir)
    if not (data_dir / "geocells.csv").exists():
        pull(data_dir, token=os.environ.get("HF_TOKEN"), allow_patterns=["geocells.csv", "metadata/*", "stats/*"])
    emb_dir = runs_dir / EMBED_FOLDER
    if not (emb_dir / "test.npz").exists():
        fetch_folder(EMBED_FOLDER, runs_dir)

    cells = pd.read_csv(data_dir / "geocells.csv")
    centers = cell_centers_xyz(cells)
    num_cells = len(cells)
    split = {s: load_split(emb_dir, data_dir / "metadata", s) for s in ("train", "val", "test")}
    print({s: len(e) for s, (e, _) in split.items()}, "photos", flush=True)

    out = runs_dir / "teacher"
    for sub in ("head", "results", "targets"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. the head on all training photos, scored on the test set
    model, best = train_head(args, num_cells, centers, split["train"], val=split["val"])
    print(f"best validation top-1 {best['val_top1']:.3f} at epoch {best['epoch']}", flush=True)
    model.save_weights(out / "head" / "head.weights.h5")
    (out / "head" / "state.json").write_text(json.dumps({**best, "config": vars(args)}, indent=2))

    test_emb, test_meta = split["test"]
    probs = tf.nn.softmax(predict_logits(model, test_emb)).numpy()
    cells_k, probs_k = top_k(probs, 5)
    train_meta = pd.read_parquet(data_dir / "metadata" / "train.parquet", columns=["cell", "country"])
    summary, per_photo = score(cells_k, probs_k, test_meta, cells, cell_countries(train_meta, num_cells))
    stats_path = data_dir / "stats" / "stats.json"
    ceiling = json.loads(stats_path.read_text()).get("cell_ceiling_pct_test", {}) if stats_path.exists() else {}
    results = {"run": "teacher", "model": summary, "cell_ceiling": ceiling,
               "teacher": "CLIP ViT-L/14 embeddings plus a small trained head"}
    (out / "results" / "results.json").write_text(json.dumps(results, indent=2))
    per_photo.to_csv(out / "results" / "predictions.csv", index=False)

    print(f"\nteacher on {summary['photos']} test photos, median error {summary['median_km']} km")
    for level in ["1km", "25km", "200km", "750km", "2500km"]:
        print(f"{level:>10} {summary[level]:>7}% {ceiling.get(level, float('nan')):>7}%")
    print(f"right country {summary['country_pct']}%, right cell {summary['cell_top1_pct']}%, "
          f"right cell in top 5 {summary['cell_top5_pct']}%", flush=True)
    if not args.no_upload:
        push_folder(out / "head", "teacher/head", "teacher: head")
        push_folder(out / "results", "teacher/results", "teacher: test results")

    # 2. out-of-fold labels for the student
    train_emb, train_meta_split = split["train"]
    logits = out_of_fold_logits(args, num_cells, centers, split["train"], best["epoch"])
    oof_top1 = float((logits.argmax(1) == train_meta_split["cell"].to_numpy()).mean())
    print(f"out-of-fold top-1 on training photos {oof_top1:.3f} "
          f"(validation was {best['val_top1']:.3f}, these should be close)", flush=True)
    idx, val = top_k(logits, min(args.top_k, num_cells))
    np.savez(out / "targets" / "targets.npz", ids=train_meta_split["id"].to_numpy(str),
             cells=idx.astype(np.int16), logits=val.astype(np.float16))
    if not args.no_upload:
        push_folder(out / "targets", "teacher/targets", "teacher: student labels")
        print("uploaded teacher head, results and student labels", flush=True)


if __name__ == "__main__":
    main()
