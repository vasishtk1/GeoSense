import numpy as np
import pandas as pd
import pytest

tf = pytest.importorskip("tensorflow")

from data.records import _example  # noqa: E402
from training.dataset import cell_centers_xyz, make_dataset, soft_targets  # noqa: E402

CELLS = pd.DataFrame({"cell": [0, 1, 2], "lat": [48.85, 48.0, -33.87], "lon": [2.35, 2.35, 151.21]})


def _write_records(path, n=6):
    with tf.io.TFRecordWriter(str(path)) as w:
        for i in range(n):
            image = tf.io.encode_jpeg(tf.zeros((256, 455, 3), tf.uint8)).numpy()
            w.write(_example(tf, image, str(i), 48.85, 2.35, 0, "FR").SerializeToString())
    return [str(path)]


def test_soft_targets_favor_nearby_cells():
    t = soft_targets(tf.constant([48.85]), tf.constant([2.35]), cell_centers_xyz(CELLS), tau_km=75).numpy()[0]
    assert np.isclose(t.sum(), 1.0)
    assert t[0] > t[1] > t[2]
    assert t[2] < 1e-6


def test_zero_tau_gives_one_hot():
    t = soft_targets(tf.constant([-33.0]), tf.constant([151.0]), cell_centers_xyz(CELLS), tau_km=0).numpy()[0]
    assert list(t) == [0, 0, 1]


def test_training_batches(tmp_path):
    files = _write_records(tmp_path / "a.tfrecord")
    ds = make_dataset(files, cell_centers_xyz(CELLS), batch_size=4, training=True)
    images, targets = next(iter(ds))
    assert images.shape == (4, 224, 224, 3)
    assert targets.shape == (4, 3)
    assert float(tf.reduce_max(images)) <= 255.0


def test_eval_batches_keep_every_photo_and_info(tmp_path):
    files = _write_records(tmp_path / "a.tfrecord", n=6)
    ds = make_dataset(files, cell_centers_xyz(CELLS), batch_size=4, training=False, with_info=True)
    batches = list(ds)
    assert [b[0].shape[0] for b in batches] == [4, 2]
    assert batches[0][2]["country"][0].numpy() == b"FR"
