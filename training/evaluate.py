"""Score a trained model on the test set by distance on the globe.

Run from the repo root after training:
    python -m training.evaluate

Each test photo's guess is the center of the model's top cell. The script
prints the percent of guesses within 1, 25, 200, 750 and 2500 km next to the
cell ceiling (the best score possible with these cells), and saves:

  results/results.json      the summary
  results/predictions.csv   one row per test photo
  results/worst_misses.csv  confident guesses that landed on the wrong continent
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from data.hub import pull
from .dataset import cell_centers_xyz, make_dataset, shard_files
from .hub import fetch_folder, push_folder
from .metrics import cell_countries, score, worst_misses
from .model import build_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="/content/geosense-data")
    p.add_argument("--runs-dir", default="/content/runs")
    p.add_argument("--run", default="baseline")
    p.add_argument("--weights", default="best", help="best or last")
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-batches", type=int, default=0, help="0 means every photo")
    p.add_argument("--no-upload", action="store_true")
    return p.parse_args(argv)


def load_trained(data_dir, run_dir, run, runs_dir, weights, with_body=False):
    """Rebuild the model and load trained weights, downloading them if needed.

    Returns (model, cells), or (model, body) with with_body=True.
    """
    cells = pd.read_csv(Path(data_dir) / "geocells.csv")
    path = Path(run_dir) / f"{weights}.weights.h5"
    if not path.exists():
        fetch_folder(run, runs_dir)
    model, body = build_model(len(cells), pretrained=False)
    model.load_weights(path)
    return (model, body) if with_body else (model, cells)


def predict_top_k(model, ds, k=5, max_batches=0):
    """Run the model over a dataset and keep only the top k cells per photo."""

    @tf.function
    def top_k(images):
        probs = tf.nn.softmax(model(images, training=False), axis=-1)
        return tf.math.top_k(probs, k)

    cells, probs, rows = [], [], []
    for n, (images, _, info) in enumerate(ds, 1):
        result = top_k(images)
        cells.append(result.indices.numpy())
        probs.append(result.values.numpy())
        rows.append(pd.DataFrame({
            "id": info["id"].numpy().astype(str),
            "lat": info["lat"].numpy(),
            "lon": info["lon"].numpy(),
            "cell": info["cell"].numpy(),
            "country": info["country"].numpy().astype(str),
        }))
        if n % 20 == 0:
            print(f"{sum(len(r) for r in rows)} photos scored", flush=True)
        if max_batches and n >= max_batches:
            break
    return np.concatenate(cells), np.concatenate(probs), pd.concat(rows, ignore_index=True)


def main(argv=None):
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    run_dir = Path(args.runs_dir) / args.run
    if not (data_dir / "tfrecords").exists():
        pull(data_dir, token=os.environ.get("HF_TOKEN"))

    model, cells = load_trained(data_dir, run_dir, args.run, args.runs_dir, args.weights)
    ds = make_dataset(shard_files(data_dir, args.split), cell_centers_xyz(cells), args.batch_size,
                      training=False, with_info=True)
    top_cells, top_probs, truth = predict_top_k(model, ds, max_batches=args.max_batches)

    train_meta = pd.read_parquet(data_dir / "metadata" / "train.parquet", columns=["cell", "country"])
    summary, per_photo = score(top_cells, top_probs, truth, cells, cell_countries(train_meta, len(cells)))

    stats_path = data_dir / "stats" / "stats.json"
    ceiling = json.loads(stats_path.read_text()).get("cell_ceiling_pct_test", {}) if stats_path.exists() else {}
    results = {"run": args.run, "weights": args.weights, "split": args.split, "model": summary, "cell_ceiling": ceiling}

    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    per_photo.to_csv(out / "predictions.csv", index=False)
    worst_misses(per_photo).to_csv(out / "worst_misses.csv", index=False)

    print(f"\n{summary['photos']} {args.split} photos, median error {summary['median_km']} km")
    print(f"{'within':>10} {'model':>8} {'ceiling':>8}")
    for level in ["1km", "25km", "200km", "750km", "2500km"]:
        print(f"{level:>10} {summary[level]:>7}% {ceiling.get(level, float('nan')):>7}%")
    print(f"right country {summary['country_pct']}%, right cell {summary['cell_top1_pct']}%, "
          f"right cell in top 5 {summary['cell_top5_pct']}%")

    if not args.no_upload:
        push_folder(out, f"{args.run}/results", f"{args.run}: {args.split} results")
        print("uploaded results")


if __name__ == "__main__":
    main()
