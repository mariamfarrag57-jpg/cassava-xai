"""Explainable AI for the cassava classifier (Section 4.7).

* Grad-CAM  - main method; class-discriminative heatmap from the last conv layer.
* LIME-image - model-agnostic check; which superpixels push the prediction.
* Three simple numbers so the heatmaps are *checked*, not only shown:
    - leaf-focus ratio : share of Grad-CAM energy on the leaf / share of image that is leaf
                         (>1 means the model looks at the leaf more than chance)
    - deletion drop    : confidence drop when the top-20% Grad-CAM pixels are blurred,
                         compared with blurring random regions of the same size
    - LIME/Grad-CAM IoU: overlap of the two methods' most important regions
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from scipy import ndimage

from .model import last_conv_layer_name


# --------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------
class GradCAM:
    def __init__(self, model: tf.keras.Model, layer_name: str | None = None):
        self.model = model
        self.layer_name = layer_name or last_conv_layer_name(model)
        pool = next(
            (
                l
                for l in reversed(model.layers)
                if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)
            ),
            None,
        )
        features = (
            pool.input
            if pool is not None and layer_name is None
            else model.get_layer(self.layer_name).output
        )
        head = model.layers[-1]
        self.linear = (
            isinstance(head, tf.keras.layers.Dense)
            and head.activation == tf.keras.activations.softmax
        )
        outputs = [features, model.output]
        if self.linear:
            outputs.append(head.input)
        self.grad_model = tf.keras.Model(model.input, outputs)

    def __call__(
        self, images: np.ndarray, class_idx=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cams [N,H,W] in [0,1], probs [N,K])``.

        ``class_idx`` = None explains the predicted class.
        """
        x = tf.convert_to_tensor(images, tf.float32)
        if x.shape.rank == 3:
            x = x[None]
        with tf.GradientTape() as tape:
            tape.watch(x)
            conv, probs, *penultimate = self.grad_model(x, training=False)
            if class_idx is None:
                idx = tf.argmax(probs, axis=1)
            else:
                idx = tf.broadcast_to(
                    tf.convert_to_tensor(class_idx, tf.int64), [tf.shape(x)[0]]
                )
            head = self.model.layers[-1]
            if self.linear:
                logits = tf.matmul(penultimate[0], head.kernel) + (
                    head.bias if head.use_bias else 0.0
                )
            else:
                logits = probs
            if self.linear:
                tf.debugging.assert_near(tf.nn.softmax(logits), probs, atol=1e-5)
            score = tf.gather(logits, idx, axis=1, batch_dims=1)
        grads = tape.gradient(score, conv)
        if grads is None:
            raise ValueError("Disconnected Grad-CAM layer")
        tf.debugging.assert_all_finite(grads, "Invalid gradients")
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)  # alpha_k^c
        cam = tf.nn.relu(
            tf.reduce_sum(weights * conv, axis=-1)
        )  # ReLU(sum_k alpha_k A^k)
        cam = tf.image.resize(cam[..., None], x.shape[1:3], method="bilinear")[..., 0]
        cam = cam.numpy()
        mx = cam.reshape(len(cam), -1).max(1)[:, None, None]
        cam = np.where(mx > 0, cam / np.maximum(mx, 1e-8), 0.0)
        return cam.astype(np.float32), probs.numpy()


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    import matplotlib

    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * (image.astype(np.float32) / 255.0) + alpha * heat
    return np.clip(out, 0, 1)


# --------------------------------------------------------------------------
# Approximate leaf mask (no pixel labels exist in iCassava)
# --------------------------------------------------------------------------
def leaf_mask(image: np.ndarray) -> np.ndarray:
    """Vegetation mask from the Excess-Green index (ExG = 2g - r - b) + Otsu threshold.

    It is an approximation: very yellow/brown diseased tissue can be missed,
    so it is used only for a coarse "leaf vs background" check.
    """
    from skimage.filters import threshold_otsu

    rgb = image.astype(np.float32)
    s = rgb.sum(-1, keepdims=True) + 1e-6
    r, g, b = np.moveaxis(rgb / s, -1, 0)
    exg = 2 * g - r - b
    try:
        t = threshold_otsu(exg)
    except ValueError:
        t = 0.0
    m = exg > t
    m = ndimage.binary_opening(m, iterations=2)
    m = ndimage.binary_closing(m, iterations=3)
    m = ndimage.binary_fill_holes(m)
    return m


def leaf_focus(cam: np.ndarray, mask: np.ndarray) -> dict:
    energy_on_leaf = float((cam * mask).sum() / max(cam.sum(), 1e-8))
    leaf_area = float(mask.mean())
    return {
        "energy_on_leaf": energy_on_leaf,
        "leaf_area": leaf_area,
        "ratio": energy_on_leaf / max(leaf_area, 1e-8),
    }


# --------------------------------------------------------------------------
# Faithfulness: deletion test
# --------------------------------------------------------------------------
def top_region(cam: np.ndarray, frac: float) -> np.ndarray:
    n = max(1, round(cam.size * frac))
    mask = np.zeros(cam.size, bool)
    mask[np.argpartition(cam.ravel(), -n)[-n:]] = True
    return mask.reshape(cam.shape)


def _blur(image: np.ndarray, sigma: float = 12) -> np.ndarray:
    return ndimage.gaussian_filter(image.astype(np.float32), sigma=(sigma, sigma, 0))


def deletion_test(
    model, images, cams, frac: float = 0.2, seed: int = 0, grid: int = 7
) -> dict:
    """Blur the top-``frac`` Grad-CAM pixels vs random blocky regions of equal size.

    A faithful explanation should cause a much larger confidence drop than random.
    """
    rng = np.random.default_rng(seed)
    x = images.astype(np.float32)
    p0 = model.predict(x, verbose=0)
    cls = p0.argmax(1)
    base = p0[np.arange(len(x)), cls]
    blurred = np.stack([_blur(im) for im in x])
    x_cam, x_rand = x.copy(), x.copy()
    for i, cam in enumerate(cams):
        m = top_region(cam, frac)
        x_cam[i][m] = blurred[i][m]
        rnd = tf.image.resize(
            rng.random((grid, grid, 1)), cam.shape, "nearest"
        ).numpy()[..., 0]
        rnd = rnd + 1e-3 * rng.random(cam.shape)  # break ties
        mr = top_region(rnd, frac)
        x_rand[i][mr] = blurred[i][mr]
    p_cam = model.predict(x_cam, verbose=0)[np.arange(len(x)), cls]
    p_rand = model.predict(x_rand, verbose=0)[np.arange(len(x)), cls]
    return {
        "conf_before": base,
        "drop_gradcam": base - p_cam,
        "drop_random": base - p_rand,
        "flip_gradcam": (model.predict(x_cam, verbose=0).argmax(1) != cls),
        "flip_random": (model.predict(x_rand, verbose=0).argmax(1) != cls),
    }


# --------------------------------------------------------------------------
# LIME (image)
# --------------------------------------------------------------------------
def lime_explain(
    model, image: np.ndarray, num_samples: int = 1000, top_k: int = 5, seed: int = 0
):
    """Return ``(lime_mask [H,W] bool, explanation, label)`` for the predicted class."""
    from lime import lime_image

    def predict_fn(batch):
        return model(batch.astype(np.float32), training=False).numpy()

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    exp = explainer.explain_instance(
        image.astype(np.double) / 255.0,
        lambda batch: predict_fn(batch * 255.0),
        top_labels=1,
        hide_color=None,
        num_samples=num_samples,
        random_seed=seed,
    )
    label = exp.top_labels[0]
    _, mask = exp.get_image_and_mask(
        label, positive_only=True, num_features=top_k, hide_rest=False
    )
    return mask.astype(bool), exp, label


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def gradcam_lime_iou(cam: np.ndarray, lime_mask: np.ndarray) -> float:
    """IoU between LIME's region and the Grad-CAM region of the *same* area."""
    frac = max(lime_mask.mean(), 1e-3)
    return iou(top_region(cam, frac), lime_mask)


# --------------------------------------------------------------------------
# Picking examples
# --------------------------------------------------------------------------
def pick_examples(
    y_true, probs, n_correct: int = 2, n_wrong: int = 2
) -> list[tuple[int, str]]:
    """Per true class: seeded draws within correctness strata."""
    pred = probs.argmax(1)
    rng = np.random.default_rng(42)
    picks = []
    for c in np.unique(y_true):
        ok = np.where((y_true == c) & (pred == c))[0]
        bad = np.where((y_true == c) & (pred != c))[0]
        picks += [(int(i), "correct") for i in rng.permutation(ok)[:n_correct]]
        picks += [(int(i), "wrong") for i in rng.permutation(bad)[:n_wrong]]
    return picks
