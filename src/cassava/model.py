"""Lightweight transfer-learning models (Section 4.3 of the proposal).

The backbone is built *inside* the main functional graph (``input_tensor=``),
so Grad-CAM can read the last convolutional layer directly.
"""

from __future__ import annotations

import tensorflow as tf

BACKBONES = {
    "efficientnetb0": tf.keras.applications.EfficientNetB0,
    "mobilenetv3large": tf.keras.applications.MobileNetV3Large,
    "mobilenetv3small": tf.keras.applications.MobileNetV3Small,
}


def build_model(
    backbone: str,
    n_classes: int = 5,
    image_size: int = 224,
    dropout: float = 0.3,
    weights: str | None = "imagenet",
):
    """Return ``(model, backbone_layers)``.

    Input: float images in [0, 255]. Each Keras backbone includes its own
    ImageNet preprocessing (EfficientNet: ImageNet mean/std normalisation).
    Head: global average pooling -> dropout -> 5-way softmax.
    """
    if backbone == "cnn":
        inputs = tf.keras.Input((image_size, image_size, 3), name="image")
        x = tf.keras.layers.Rescaling(1 / 255)(inputs)
        for filters in (16, 32, 64):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
        x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
        return (
            tf.keras.Model(
                inputs,
                tf.keras.layers.Dense(n_classes, activation="softmax", name="pred")(x),
                name="cassava_cnn",
            ),
            [],
        )
    if backbone not in BACKBONES:
        raise ValueError(
            f"Unknown backbone {backbone!r}; choose from {list(BACKBONES)}"
        )
    inputs = tf.keras.Input((image_size, image_size, 3), name="image")
    kwargs = dict(include_top=False, weights=weights, input_tensor=inputs)
    if backbone.startswith("mobilenetv3"):
        kwargs["include_preprocessing"] = True
    base = BACKBONES[backbone](**kwargs)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    # float32 output keeps softmax stable under mixed precision
    outputs = tf.keras.layers.Dense(
        n_classes, activation="softmax", dtype="float32", name="pred"
    )(x)
    model = tf.keras.Model(inputs, outputs, name=f"cassava_{backbone}")
    backbone_layers = [
        l for l in base.layers if not isinstance(l, tf.keras.layers.InputLayer)
    ]
    return model, backbone_layers


def freeze_backbone(backbone_layers) -> None:
    """Stage 1: train only the new head."""
    for layer in backbone_layers:
        layer.trainable = False


def unfreeze_top(backbone_layers, fraction: float) -> int:
    """Stage 2: unfreeze the top ``fraction`` of backbone layers.

    BatchNormalization layers stay frozen (standard practice for small datasets),
    so their ImageNet statistics are not destroyed by small batches.
    Returns the number of layers that became trainable.
    """
    n = len(backbone_layers)
    start = int(round(n * (1.0 - fraction)))
    count = 0
    for i, layer in enumerate(backbone_layers):
        trainable = i >= start and not isinstance(
            layer, tf.keras.layers.BatchNormalization
        )
        layer.trainable = trainable
        count += int(trainable)
    return count


def last_conv_layer_name(model: tf.keras.Model) -> str:
    """Name of the last layer with a 4-D (spatial) output, used by Grad-CAM."""
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        shape = getattr(shape, "shape", None)
        if shape is not None and len(shape) == 4:
            return layer.name
    raise ValueError("No 4-D layer found for Grad-CAM")


def count_params(model: tf.keras.Model) -> int:
    return int(model.count_params())
