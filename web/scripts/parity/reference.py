"""Prepare photos with the Python training pipeline, for comparing with the browser.

Run from the repo root (needs TensorFlow and Pillow):
    python web/scripts/parity/reference.py web/public/examples /tmp/parity

For each JPEG in the input folder this writes <name>.bin: 224 * 224 * 3
float32 values, RGB, 0 to 255. These are exactly the steps a training photo
went through: data/images.py resize_jpeg, then training/dataset.py center_crop.
"""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data.images import resize_jpeg  # noqa: E402
from training.dataset import center_crop  # noqa: E402


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(src).glob("*.jpg")):
        stored = resize_jpeg(path.read_bytes())  # what Phase 0 wrote into the TFRecords
        image = tf.cast(tf.io.decode_jpeg(stored, channels=3), tf.float32)
        x = center_crop(image).numpy().astype(np.float32)
        x.tofile(out / f"{path.stem}.bin")
        print(f"{path.name}: {x.shape}, mean {x.mean():.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
