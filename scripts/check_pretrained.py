"""Optional 224 px ImageNet probe on training images only, no optimization."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import tensorflow as tf
from cassava.model import build_model
from cassava.explain import GradCAM
from cassava.utils import save_json


def probe(x):
    result = {}
    for arch in ("efficientnetb0", "mobilenetv3large"):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        model, _ = build_model(arch, 5, 224, weights="imagenet")
        pool = model.get_layer("gap")
        features = tf.keras.Model(model.input, pool.input)(x).numpy()
        assert features.shape[1:3] == (7, 7)
        scale = next(
            l for l in model.layers if isinstance(l, tf.keras.layers.Rescaling)
        )
        transformed = tf.keras.Model(model.input, scale.output)(x).numpy()
        expected = x / 255 if arch == "efficientnetb0" else x / 127.5 - 1
        np.testing.assert_allclose(transformed, expected, atol=1e-6)
        if arch == "efficientnetb0":
            norm = next(
                l for l in model.layers if isinstance(l, tf.keras.layers.Normalization)
            )
            np.testing.assert_allclose(
                norm.mean.numpy().ravel(), [0.485, 0.456, 0.406], atol=1e-5
            )
        cam = GradCAM(model)
        maps, probs = cam(x)
        np.testing.assert_allclose(probs, model(x, training=False), atol=1e-5)
        cls = probs.argmax(axis=1)
        weights = model.get_layer("pred").kernel.numpy()[:, cls].T
        closed = np.maximum(0, np.einsum("bhwc,bc->bhw", features, weights) / 49.0)
        closed = tf.image.resize(closed[..., None], (224, 224)).numpy()[..., 0]
        closed /= np.maximum(closed.max(axis=(1, 2), keepdims=True), 1e-8)
        np.testing.assert_allclose(maps, closed, atol=2e-5)
        assert maps.max() > 0
        result[arch] = dict(
            spatial=list(features.shape[1:]),
            layer=cam.layer_name,
            max_error=float(abs(maps - closed).max()),
            samples=len(x),
        )
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if not path.name.endswith("_224_train.npy"):
        raise ValueError("Expected training cache")
    x = np.load(path, mmap_mode="r")[:3].astype("float32")
    results = probe(x)
    print(results)
    save_json(results, Path("reports/pretrained_probe.json"))
