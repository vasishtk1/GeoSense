import numpy as np
import pandas as pd
import pytest

tf = pytest.importorskip("tensorflow")

from data.records import _example  # noqa: E402
from training.dataset import cell_centers_xyz, make_dataset  # noqa: E402
from training.distill import load_teacher, mix_targets, teacher_lookup  # noqa: E402
from training.teacher_head import build_head, out_of_fold_logits, top_k  # noqa: E402

CELLS = pd.DataFrame({"cell": [0, 1, 2, 3], "lat": [48.85, 35.7, -33.87, 40.7], "lon": [2.35, 139.7, 151.21, -74.0]})


def _lookup(temperature=1.0):
    ids = np.array(["a", "b"])
    cells = np.array([[2, 0], [1, 3]], np.int32)
    logits = np.array([[2.0, 0.0], [1.0, 1.0]], np.float32)
    return teacher_lookup(ids, cells, logits, num_cells=4, temperature=temperature)


def test_lookup_spreads_top_k_over_all_cells():
    probs, found = _lookup()(tf.constant(["a", "b"]))
    probs = probs.numpy()
    assert probs.shape == (2, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 2] > probs[0, 0] > 0 and probs[0, 1] == probs[0, 3] == 0
    assert np.allclose(probs[1], [0, 0.5, 0, 0.5])
    assert found.numpy().tolist() == [True, True]


def test_unknown_photo_is_not_found():
    _, found = _lookup()(tf.constant(["a", "zzz"]))
    assert found.numpy().tolist() == [True, False]


def test_higher_temperature_spreads_guesses():
    sharp = _lookup(1.0)(tf.constant(["a"]))[0].numpy()[0]
    soft = _lookup(4.0)(tf.constant(["a"]))[0].numpy()[0]
    assert soft[2] < sharp[2] and soft[0] > sharp[0]


def test_mix_keeps_true_target_without_teacher():
    true = tf.constant([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    teacher = tf.constant([[0, 1.0, 0, 0], [0, 1.0, 0, 0]])
    mixed = mix_targets(true, teacher, tf.constant([True, False]), 0.7).numpy()
    assert np.allclose(mixed[0], [0.3, 0.7, 0, 0])
    assert np.allclose(mixed[1], [1, 0, 0, 0])


def test_training_batches_use_teacher(tmp_path):
    path = tmp_path / "a.tfrecord"
    with tf.io.TFRecordWriter(str(path)) as w:
        for i in range(4):
            image = tf.io.encode_jpeg(tf.zeros((256, 300, 3), tf.uint8)).numpy()
            w.write(_example(tf, image, f"p{i}", 48.85, 2.35, 0, "FR").SerializeToString())
    ids = np.array([f"p{i}" for i in range(4)])
    cells = np.tile(np.array([[1, 2]], np.int32), (4, 1))
    logits = np.zeros((4, 2), np.float32)
    teacher = teacher_lookup(ids, cells, logits, num_cells=4)
    ds = make_dataset([str(path)], cell_centers_xyz(CELLS), batch_size=4, training=True,
                      teacher=teacher, teacher_weight=1.0)
    _, targets = next(iter(ds))
    assert np.allclose(targets.numpy(), [[0, 0.5, 0.5, 0]] * 4)


def test_saved_targets_round_trip(tmp_path):
    np.savez(tmp_path / "t.npz", ids=np.array(["x", "y"]), cells=np.array([[1, 0], [0, 1]], np.int16),
             logits=np.array([[1, 0], [1, 0]], np.float16))
    ids, cells, logits = load_teacher(tmp_path / "t.npz")
    assert ids.tolist() == ["x", "y"] and cells.dtype == np.int32 and logits.dtype == np.float32


def test_top_k_is_best_first():
    cells, scores = top_k(np.array([[0.1, 3.0, 2.0, -1.0]], np.float32), 2)
    assert cells.tolist() == [[1, 2]] and np.allclose(scores, [[3.0, 2.0]])


def test_out_of_fold_labels_cover_every_photo():
    class Args:
        hidden, dropout, lr, batch_size, tau_km, folds, epochs = 0, 0.0, 1e-2, 8, 75.0, 2, 1

    rng = np.random.default_rng(0)
    meta = CELLS.sample(10, replace=True, random_state=0).reset_index(drop=True)
    emb = rng.normal(size=(10, 6)).astype(np.float32)
    logits = out_of_fold_logits(Args, 4, cell_centers_xyz(CELLS), (emb, meta), epochs=1)
    assert logits.shape == (10, 4)
    assert np.all(np.abs(logits).sum(axis=1) > 0)
    assert build_head(6, 4, hidden=0).count_params() == 6 * 4 + 4
