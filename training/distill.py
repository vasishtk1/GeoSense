"""Phase 3: let the browser model learn from the teacher (distillation).

Normally each training photo's target only says where the photo really is
(with partial credit for nearby cells). The teacher adds its own opinion,
for example "probably southern Chile, maybe Patagonian Argentina, surely not
Japan". That opinion carries more information than the true answer alone,
which cells look alike, so a small model learns faster from it.

The student's target is a blend of the two:

    target = (1 - w) * true_target + w * teacher_guesses

Cross-entropy is linear in the target, so this is the same as adding the two
losses with weights 1 - w and w.

The teacher's labels come from training.teacher_head: its 32 best cells per
training photo, as raw scores. They are turned into probabilities over those
32 cells (softmax divided by a temperature; above 1 spreads them out more),
and every other cell gets zero. A photo without a teacher label keeps its
true target.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

TARGETS_FOLDER = "teacher/targets"


def load_teacher(path):
    """ids, cells (n by k) and logits (n by k) from targets.npz."""
    d = np.load(Path(path))
    return d["ids"].astype(str), d["cells"].astype(np.int32), d["logits"].astype(np.float32)


def teacher_lookup(ids, cells, logits, num_cells, temperature=1.0):
    """Return a function from a batch of photo ids to (teacher probabilities, found).

    teacher probabilities: (batch, num_cells), zero outside the teacher's top k
    found: (batch,) bool, False for photos the teacher has no label for
    """
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(tf.constant(ids), tf.range(len(ids), dtype=tf.int64)),
        default_value=-1,
    )
    cells = tf.constant(cells)
    logits = tf.constant(logits)

    def lookup(photo_ids):
        rows = table.lookup(photo_ids)
        found = rows >= 0
        rows = tf.maximum(rows, 0)
        top_cells = tf.gather(cells, rows)
        probs = tf.nn.softmax(tf.gather(logits, rows) / temperature, axis=-1)
        batch, k = tf.shape(top_cells)[0], tf.shape(top_cells)[1]
        photo = tf.tile(tf.range(batch)[:, None], [1, k])
        dense = tf.scatter_nd(tf.stack([photo, top_cells], axis=-1), probs, [batch, num_cells])
        return dense, found

    return lookup


def mix_targets(true_targets, teacher_probs, found, weight):
    """Blend true targets with the teacher's guesses, only where the teacher has a label."""
    w = weight * tf.cast(found, tf.float32)[:, None]
    return (1.0 - w) * true_targets + w * teacher_probs
