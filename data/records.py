"""Write and read TFRecord files, TensorFlow's format for fast streaming.

Each record holds one photo:
  image    resized JPEG bytes
  id       photo id from OpenStreetView-5M
  lat, lon true location
  cell     index of the geocell (the class the model predicts)
  country  two-letter country code
"""

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .images import resize_chunk

IMAGES_PER_SHARD = 2000


def feature_spec():
    """How to parse a record. Used by the training code."""
    import tensorflow as tf

    return {
        "image": tf.io.FixedLenFeature([], tf.string),
        "id": tf.io.FixedLenFeature([], tf.string),
        "lat": tf.io.FixedLenFeature([], tf.float32),
        "lon": tf.io.FixedLenFeature([], tf.float32),
        "cell": tf.io.FixedLenFeature([], tf.int64),
        "country": tf.io.FixedLenFeature([], tf.string),
    }


def _example(tf, image, photo_id, lat, lon, cell, country):
    def b(v):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))

    def f(v):
        return tf.train.Feature(float_list=tf.train.FloatList(value=[v]))

    def i(v):
        return tf.train.Feature(int64_list=tf.train.Int64List(value=[v]))

    return tf.train.Example(features=tf.train.Features(feature={
        "image": b(image),
        "id": b(photo_id.encode()),
        "lat": f(lat),
        "lon": f(lon),
        "cell": i(cell),
        "country": b(country.encode()),
    }))


def write_split(df, split, out_dir, image_options, workers, chunk_size=256, log=print):
    """Resize every photo in `df` and write them into sharded TFRecord files.

    Rows are dealt out across shards in order, so `df` should already be
    shuffled. Resizing runs in parallel worker processes; this process only
    writes the results.
    """
    import tensorflow as tf

    df = df.reset_index(drop=True)
    num_shards = max(1, math.ceil(len(df) / IMAGES_PER_SHARD))
    split_dir = Path(out_dir) / "tfrecords" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    writers = [
        tf.io.TFRecordWriter(str(split_dir / f"{split}-{s:05d}-of-{num_shards:05d}.tfrecord"))
        for s in range(num_shards)
    ]

    ids = df["id"].to_numpy()
    lats = df["lat"].to_numpy()
    lons = df["lon"].to_numpy()
    cells = df["cell"].to_numpy()
    countries = df["country"].to_numpy()
    shard_of = np.arange(len(df)) % num_shards

    row_groups, tasks = [], []
    for zip_path, group in df.groupby("zip_path"):
        for start in range(0, len(group), chunk_size):
            part = group.iloc[start:start + chunk_size]
            row_groups.append(part.index.to_numpy())
            tasks.append((zip_path, part["member"].tolist(), image_options))

    written = failed = 0
    # "spawn" starts clean worker processes that never import TensorFlow.
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for n, (rows, images) in enumerate(zip(row_groups, pool.map(resize_chunk, tasks)), 1):
            for r, image in zip(rows, images):
                if image is None:
                    failed += 1
                    continue
                example = _example(
                    tf, image, ids[r], float(lats[r]), float(lons[r]), int(cells[r]), countries[r]
                )
                writers[shard_of[r]].write(example.SerializeToString())
                written += 1
            if n % 50 == 0 or n == len(tasks):
                log(f"{split}: {written + failed}/{len(df)} images processed")

    for w in writers:
        w.close()
    return {"written": written, "failed": failed, "shards": num_shards}
