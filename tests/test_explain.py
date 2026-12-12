import numpy as np

from cassava.explain import (
    GradCAM,
    deletion_test,
    iou,
    leaf_focus,
    leaf_mask,
    top_region,
)
from cassava.model import build_model


def _model():
    model, _ = build_model("efficientnetb0", 5, image_size=64, weights=None)
    return model


def test_gradcam_shape_and_range():
    model = _model()
    x = np.random.uniform(0, 255, (3, 64, 64, 3)).astype("float32")
    cams, probs = GradCAM(model)(x)
    assert cams.shape == (3, 64, 64) and probs.shape == (3, 5)
    assert cams.min() >= 0.0 and cams.max() <= 1.0 + 1e-6


def test_gradcam_for_a_chosen_class():
    model = _model()
    x = np.random.uniform(0, 255, (2, 64, 64, 3)).astype("float32")
    cams, _ = GradCAM(model)(x, class_idx=2)
    assert cams.shape == (2, 64, 64)


def test_leaf_mask_finds_green_square():
    img = np.zeros((64, 64, 3), np.uint8)
    img[...] = (120, 90, 60)  # brown soil
    img[16:48, 16:48] = (40, 160, 40)  # green leaf
    m = leaf_mask(img)
    assert m[20:44, 20:44].mean() > 0.95 and m[:8, :8].mean() < 0.05


def test_leaf_focus_ratio():
    mask = np.zeros((10, 10), bool)
    mask[:5] = True
    cam_on_leaf = mask.astype(float)
    r = leaf_focus(cam_on_leaf, mask)
    assert np.isclose(r["energy_on_leaf"], 1.0) and np.isclose(r["ratio"], 2.0)


def test_top_region_and_iou():
    cam = np.linspace(0, 1, 100).reshape(10, 10)
    assert abs(top_region(cam, 0.2).mean() - 0.2) < 0.02
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert iou(a, a) == 1.0 and iou(a, ~a) == 0.0


def test_deletion_test_runs():
    model = _model()
    x = np.random.uniform(0, 255, (2, 64, 64, 3)).astype("float32")
    cams, _ = GradCAM(model)(x)
    r = deletion_test(model, x, cams, frac=0.2)
    assert r["drop_gradcam"].shape == (2,) and r["drop_random"].shape == (2,)
