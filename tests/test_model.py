import numpy as np
import pytest
import tensorflow as tf

from cassava.model import (
    build_model,
    freeze_backbone,
    last_conv_layer_name,
    unfreeze_top,
)


@pytest.mark.parametrize("backbone", ["efficientnetb0", "mobilenetv3large"])
def test_output_is_5_class_softmax(backbone):
    model, _ = build_model(backbone, 5, image_size=64, weights=None)
    p = model.predict(
        np.random.uniform(0, 255, (2, 64, 64, 3)).astype("float32"), verbose=0
    )
    assert p.shape == (2, 5)
    assert np.allclose(p.sum(1), 1.0, atol=1e-4)


def test_freeze_then_unfreeze_keeps_batchnorm_frozen():
    model, layers = build_model("efficientnetb0", 5, image_size=64, weights=None)
    freeze_backbone(layers)
    assert not any(l.trainable for l in layers)
    n = unfreeze_top(layers, 0.3)
    assert n > 0
    assert not any(l.trainable for l in layers[: int(len(layers) * 0.6)])
    assert not any(
        l.trainable for l in layers if isinstance(l, tf.keras.layers.BatchNormalization)
    )
    assert model.get_layer("pred").trainable  # the head always trains


def test_last_conv_layer_is_spatial():
    model, _ = build_model("efficientnetb0", 5, image_size=64, weights=None)
    name = last_conv_layer_name(model)
    assert name == "top_activation"
    assert len(model.get_layer(name).output.shape) == 4


def test_unknown_backbone_raises():
    with pytest.raises(ValueError):
        build_model("resnet9000")
