"""Stream photos from TFRecord files into batches the model can train on.

Training photos get a random square crop and small color changes, so the
model sees a slightly different version of each photo every epoch. There are
no horizontal flips: flipping swaps which side of the road cars drive on and
mirrors text on signs, and both are clues.

Evaluation photos get the same crop every time: the largest centered square,
scaled to 224 by 224. The website does the same thing in the browser.

Pixel values stay in 0 to 255. The model scales them itself, so the browser
can pass raw pixels too.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from data.geo import EARTH_RADIUS_KM, to_xyz
from data.records import feature_spec
from .distill import mix_targets

IMAGE_SIZE = 224
AUTOTUNE = tf.data.AUTOTUNE


def shard_files(data_dir, split):
    files = sorted(str(p) for p in (Path(data_dir) / "tfrecords" / split).glob("*.tfrecord"))
    if not files:
        raise FileNotFoundError(f"no TFRecord files for {split} in {data_dir}")
    return files


def _decode(record):
    ex = tf.io.parse_single_example(record, feature_spec())
    image = tf.io.decode_jpeg(ex["image"], channels=3)
    return image, ex


def train_crop(image):
    """Random square crop covering 80 to 100% of the shorter side, then color jitter."""
    shape = tf.shape(image)
    short = tf.minimum(shape[0], shape[1])
    low = tf.cast(tf.cast(short, tf.float32) * 0.8, tf.int32)
    side = tf.random.uniform([], low, short + 1, dtype=tf.int32)
    image = tf.image.random_crop(image, tf.stack([side, side, 3]))
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE], antialias=True)
    image = tf.image.random_brightness(image, 20.0)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    image = tf.image.random_saturation(image, 0.85, 1.15)
    return tf.clip_by_value(image, 0.0, 255.0)


def center_crop(image):
    """The largest centered square, scaled to the model's input size."""
    shape = tf.shape(image)
    short = tf.minimum(shape[0], shape[1])
    image = tf.image.resize_with_crop_or_pad(image, short, short)
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE], antialias=True)
    return tf.clip_by_value(image, 0.0, 255.0)


def cell_centers_xyz(cells):
    """Geocell centers as unit vectors, ready to compare against photo locations."""
    return tf.constant(to_xyz(cells["lat"].to_numpy(), cells["lon"].to_numpy()), dtype=tf.float32)


def soft_targets(lat, lon, centers_xyz, tau_km):
    """Training targets that give partial credit to cells near the true location.

    A plain one-hot target says a guess one cell over is as wrong as a guess on
    another continent. Here each cell's share falls off with its distance from
    the photo: softmax(-distance / tau). With tau around 75 km, almost all the
    weight sits on the photo's own cell and its immediate neighbors.
    tau_km of 0 gives ordinary one-hot targets.
    """
    lat = tf.cast(lat, tf.float32) * (np.pi / 180)
    lon = tf.cast(lon, tf.float32) * (np.pi / 180)
    xyz = tf.stack([tf.cos(lat) * tf.cos(lon), tf.cos(lat) * tf.sin(lon), tf.sin(lat)], axis=-1)
    cos = tf.clip_by_value(tf.matmul(xyz, centers_xyz, transpose_b=True), -1.0, 1.0)
    dist_km = tf.acos(cos) * EARTH_RADIUS_KM
    if tau_km <= 0:
        return tf.one_hot(tf.argmin(dist_km, axis=-1), tf.shape(centers_xyz)[0])
    return tf.nn.softmax(-dist_km / tau_km, axis=-1)


def make_dataset(files, centers_xyz, batch_size, training, tau_km=75.0, shuffle_buffer=4096, with_info=False,
                 teacher=None, teacher_weight=0.0):
    """Build a tf.data pipeline over TFRecord shards.

    training=True: shards and photos are shuffled, augmented, and the dataset
    repeats forever (set steps_per_epoch when fitting).
    with_info=True: also yield id, lat, lon, cell and country for evaluation.
    teacher: a function from photo ids to teacher guesses (training.distill
    teacher_lookup). The targets then blend in the teacher's guesses with
    weight teacher_weight.
    """
    ds = tf.data.Dataset.from_tensor_slices(files)
    if training:
        ds = ds.shuffle(len(files), reshuffle_each_iteration=True)
    ds = ds.interleave(
        tf.data.TFRecordDataset,
        cycle_length=min(8, len(files)),
        num_parallel_calls=AUTOTUNE,
        deterministic=not training,
    )
    if training:
        ds = ds.shuffle(shuffle_buffer).repeat()

    crop = train_crop if training else center_crop

    def prepare(record):
        image, ex = _decode(record)
        image = crop(tf.cast(image, tf.float32))
        info = {k: ex[k] for k in ("id", "lat", "lon", "cell", "country")}
        return image, info

    ds = ds.map(prepare, num_parallel_calls=AUTOTUNE, deterministic=not training)
    ds = ds.batch(batch_size, drop_remainder=training)

    def add_targets(images, info):
        targets = soft_targets(info["lat"], info["lon"], centers_xyz, tau_km)
        if teacher is not None:
            teacher_probs, found = teacher(info["id"])
            targets = mix_targets(targets, teacher_probs, found, teacher_weight)
        if with_info:
            return images, targets, info
        return images, targets

    return ds.map(add_targets, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
