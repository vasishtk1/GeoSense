"""The baseline model: a pretrained MobileNetV3 with a new final layer.

MobileNetV3 was trained on ImageNet, so it already knows edges, textures,
plants, road markings and buildings. We keep that body and replace its last
layer with one output per geocell. Training happens in two rounds:

  1. Head only. The body is frozen and only the new layer learns. This is
     fast and stops the random new layer from wrecking the pretrained body.
  2. Fine-tuning. The top of the body is unfrozen and trains slowly, so its
     features shift from "is this a dog" toward "which part of the world".

Batch normalization layers stay frozen in both rounds, the usual practice
when fine-tuning with small batches.
"""

import keras
from keras import layers

from .dataset import IMAGE_SIZE


def build_model(num_cells, dropout=0.2, pretrained=True):
    """Return (model, body). The model outputs one score (logit) per geocell."""
    body = keras.applications.MobileNetV3Large(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
        pooling="avg",
        include_preprocessing=True,  # takes raw 0 to 255 pixels
    )
    body.trainable = False

    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    # training=False keeps batch norm in inference mode even after unfreezing
    features = body(inputs, training=False)
    x = layers.Dropout(dropout)(features)
    # float32 output even when training in mixed precision
    logits = layers.Dense(num_cells, dtype="float32", name="cells")(x)
    return keras.Model(inputs, logits, name="geosense"), body


def unfreeze_top(body, num_layers):
    """Let the last `num_layers` layers of the body train, except batch norm."""
    body.trainable = True
    cutoff = len(body.layers) - num_layers
    for i, layer in enumerate(body.layers):
        layer.trainable = i >= cutoff and not isinstance(layer, layers.BatchNormalization)
