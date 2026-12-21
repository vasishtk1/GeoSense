"""Phase 3, step 1: describe every photo with CLIP, the teacher model.

Run from the repo root on a GPU runtime:
    python -m training.teacher_embed

CLIP (OpenAI's ViT-L/14) learned from hundreds of millions of photos with
captions, so it already knows a lot about how places look. It is far too big
for a browser (about 300 million numbers in its image half alone, against 4
million in MobileNetV3), so it only helps during training: here it reads each
photo once and writes down a 768 number summary (an embedding). The next
step, training.teacher_head, learns to guess geocells from those summaries.

This script uses PyTorch, because CLIP's maintained code lives there. Only
the teacher does. The browser model is still trained with TensorFlow.

Each photo gets the same centered square as at evaluation time, so the
teacher and the website see the same part of the photo.

Output, one file per split, in runs/teacher/embeddings/:
  <split>.npz   ids (photo ids) and emb (n by 768, float16, length 1)

Each split is uploaded to the private model repo when it finishes, and a
split that is already there is downloaded instead of redone, so a disconnect
loses at most one split.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.hub import pull
from .dataset import cell_centers_xyz, make_dataset, shard_files
from .hub import fetch_folder, push_folder

CLIP_MODEL = "openai/clip-vit-large-patch14"
# CLIP's own input scaling, applied after dividing pixels by 255
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
REPO_FOLDER = "teacher/embeddings"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="/content/geosense-data")
    p.add_argument("--runs-dir", default="/content/runs")
    p.add_argument("--model", default=CLIP_MODEL)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-batches", type=int, default=0, help="0 means every photo")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--quick", action="store_true", help="a few batches of one split, nothing uploaded")
    args = p.parse_args(argv)
    if args.quick:
        args.splits, args.max_batches, args.no_upload = ["val"], 3, True
    return args


def load_clip(name, device):
    """The image half of CLIP, in half precision on a GPU."""
    import torch
    from transformers import CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(name).eval().to(device)
    if device == "cuda":
        model = model.half()
    return model


def embed_batch(model, images, device):
    """Turn a batch of 0 to 255 RGB images (n, 224, 224, 3) into unit-length embeddings."""
    import torch

    dtype = next(model.parameters()).dtype
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    x = ((x - mean) / std).to(dtype)
    with torch.inference_mode():
        emb = model(pixel_values=x).image_embeds.float()
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().astype(np.float16)


def embed_split(model, device, data_dir, centers, split, batch_size, max_batches=0):
    ds = make_dataset(shard_files(data_dir, split), centers, batch_size, training=False, with_info=True)
    ids, embs = [], []
    start = time.time()
    for n, (images, _, info) in enumerate(ds, 1):
        embs.append(embed_batch(model, images.numpy(), device))
        ids.append(info["id"].numpy().astype(str))
        if n % 50 == 0:
            done = sum(len(i) for i in ids)
            print(f"{split}: {done} photos, {done / (time.time() - start):.0f} per second", flush=True)
        if max_batches and n >= max_batches:
            break
    return np.concatenate(ids), np.concatenate(embs)


def main(argv=None):
    args = parse_args(argv)
    import tensorflow as tf
    import torch

    # TensorFlow only reads the photos here. Keep it off the GPU so CLIP has all of it.
    tf.config.set_visible_devices([], "GPU")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("no GPU found, this will be very slow", flush=True)

    data_dir = Path(args.data_dir)
    if not (data_dir / "tfrecords").exists():
        print("downloading the dataset from Hugging Face", flush=True)
        pull(data_dir, token=os.environ.get("HF_TOKEN"))
    centers = cell_centers_xyz(pd.read_csv(data_dir / "geocells.csv"))

    out = Path(args.runs_dir) / REPO_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_upload:
        fetch_folder(REPO_FOLDER, args.runs_dir)

    model = load_clip(args.model, device)
    for split in args.splits:
        path = out / (f"{split}-quick.npz" if args.quick else f"{split}.npz")
        if path.exists() and not args.quick:
            print(f"{split}: already done", flush=True)
            continue
        start = time.time()
        ids, emb = embed_split(model, device, data_dir, centers, split, args.batch_size, args.max_batches)
        np.savez(path, ids=ids, emb=emb)
        print(f"{split}: {len(ids)} photos in {(time.time() - start) / 60:.1f} min", flush=True)
        if not args.no_upload:
            push_folder(out, REPO_FOLDER, f"teacher: {split} embeddings")
            print(f"uploaded {split}", flush=True)


if __name__ == "__main__":
    main()
