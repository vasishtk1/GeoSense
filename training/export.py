"""Convert a trained model to TensorFlow.js for the website.

Run from the repo root after training:
    python -m training.export --converter /content/tfjs-env/bin/tensorflowjs_converter

The converter lives in its own Python 3.12 environment, made with uv. Installing
it next to Colab's TensorFlow would replace that TensorFlow, and its pinned
TensorFlow has no build for Colab's newer Python. The notebook sets that up.

Output, in runs/<run>/web_model/:
  model.json, group1-shard*.bin   the graph model, weights stored as float16
  cells.json                      cell centers and countries, in output order

The browser model takes a batch of 224 by 224 RGB images with raw 0 to 255
pixel values (the largest centered square of the photo) and returns two
outputs: one logit per cell (apply softmax to get probabilities), and a 7 by
7 map per cell showing which parts of the photo pushed toward it (see
training/model.py with_cam).

Add --public to also upload the web model to the public repo the site loads
from. Its new commit id then goes into web/src/lib/model/download.ts.
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from data.hub import pull
from .dataset import IMAGE_SIZE
from .evaluate import load_trained
from .hub import PUBLIC_REPO, push_folder
from .model import with_cam
from .metrics import cell_countries


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="/content/geosense-data")
    p.add_argument("--runs-dir", default="/content/runs")
    p.add_argument("--run", default="baseline")
    p.add_argument("--weights", default="best")
    p.add_argument("--converter", default="tensorflowjs_converter", help="path to tensorflowjs_converter")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--public", action="store_true", help="also upload to the public repo the website loads from")
    return p.parse_args(argv)


def write_cells(data_dir, path):
    cells = pd.read_csv(Path(data_dir) / "geocells.csv")
    train = pd.read_parquet(Path(data_dir) / "metadata" / "train.parquet", columns=["cell", "country"])
    countries = cell_countries(train, len(cells))
    payload = {
        "input": {"size": IMAGE_SIZE, "pixels": "0-255", "crop": "largest centered square"},
        "outputs": ["logits (batch, cells), apply softmax", "cam (batch, 7, 7, cells)"],
        "cells": [
            {"lat": round(float(lat), 4), "lon": round(float(lon), 4), "country": str(c)}
            for lat, lon, c in zip(cells["lat"], cells["lon"], countries)
        ],
    }
    path.write_text(json.dumps(payload))


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / args.run
    saved = run_dir / "saved_model"
    web = run_dir / "web_model"
    for d in (saved, web):
        shutil.rmtree(d, ignore_errors=True)

    if not (Path(args.data_dir) / "geocells.csv").exists():
        # a fresh session only needs the cell table and metadata, not the photos
        pull(args.data_dir, token=os.environ.get("HF_TOKEN"), allow_patterns=["geocells.csv", "metadata/*"])

    model, body = load_trained(args.data_dir, run_dir, args.run, args.runs_dir, args.weights, with_body=True)
    with_cam(model, body).export(str(saved), format="tf_saved_model")

    subprocess.run([
        args.converter,
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        "--signature_name=serving_default",
        "--saved_model_tags=serve",
        "--quantize_float16=*",
        str(saved),
        str(web),
    ], check=True)
    write_cells(args.data_dir, web / "cells.json")

    size_mb = sum(f.stat().st_size for f in web.iterdir()) / 1e6
    print(f"web model written to {web} ({size_mb:.1f} MB)")

    if not args.no_upload:
        push_folder(web, f"{args.run}/web_model", f"{args.run}: tfjs export")
        print("uploaded web model")
    if args.public:
        commit = push_folder(web, None, f"{args.run}: web model with activation maps", repo_id=PUBLIC_REPO)
        print(f"uploaded to {PUBLIC_REPO}, commit {commit}")


if __name__ == "__main__":
    main()
