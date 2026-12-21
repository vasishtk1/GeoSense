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


def with_cam(model, body):
    """The same model, also returning a class activation map (CAM) for the browser.

    The body ends in a 7 by 7 grid of 960 features, which is averaged and then
    scored by the final layer. Scoring each grid square before averaging gives
    a 7 by 7 map per cell: how much each part of the photo pushed toward that
    cell. Averaging and scoring are both linear, so the average of the map is
    exactly the original score. This is why the map needs no gradients here:
    for a model that ends in average pooling plus one dense layer, Grad-CAM
    gives the same map up to a constant factor.

    Outputs: [logits (batch, cells), cam (batch, 7, 7, cells)].
    """
    grid_body = keras.Model(body.input, body.layers[-2].output)  # the layer before avg_pool
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    grid = grid_body(inputs, training=False)
    cam = model.get_layer("cells")(grid)  # the dense layer, applied to every grid square
    logits = layers.GlobalAveragePooling2D(name="logits")(cam)
    return keras.Model(inputs, [logits, cam], name="geosense_cam")
