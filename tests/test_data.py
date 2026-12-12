import numpy as np

from cassava.data import (
    build_augmenter,
    compute_class_weights,
    make_dataset,
    make_split,
)

# class sizes of iCassava 2019 (cbb, cbsd, cgm, cmd, healthy)
COUNTS = [466, 1443, 773, 2658, 316]
LABELS = np.concatenate([np.full(n, c) for c, n in enumerate(COUNTS)])


def test_split_is_disjoint_and_complete():
    s = make_split(LABELS, 0.15, 0.15, seed=42)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert len(all_idx) == len(LABELS)
    assert len(np.unique(all_idx)) == len(LABELS)  # no image in two sets (no leakage)


def test_split_is_stratified_70_15_15():
    s = make_split(LABELS, 0.15, 0.15, seed=42)
    full = np.bincount(LABELS) / len(LABELS)
    for part, frac in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(len(s[part]) / len(LABELS) - frac) < 0.01
        dist = np.bincount(LABELS[s[part]], minlength=5) / len(s[part])
        assert np.allclose(dist, full, atol=0.01)


def test_split_is_reproducible():
    a, b = make_split(LABELS, 0.15, 0.15, 42), make_split(LABELS, 0.15, 0.15, 42)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_class_weights_formula():
    w = compute_class_weights(LABELS, 5)
    n, k = len(LABELS), 5
    for c, cnt in enumerate(COUNTS):
        assert np.isclose(w[c], n / (k * cnt))
    assert w[4] > w[3]  # rare "healthy" weighs more than common CMD
    # weighted counts are equal for every class
    assert np.allclose([w[c] * COUNTS[c] for c in range(5)], n / k)


def test_dataset_shapes_and_range():
    x = np.random.randint(0, 256, (10, 32, 32, 3), dtype=np.uint8)
    y = np.arange(10) % 5
    aug = build_augmenter(
        {
            "flip": True,
            "rotation": 0.05,
            "zoom": 0.1,
            "brightness": 0.15,
            "contrast": 0.15,
        }
    )
    ds = make_dataset(x, y, batch_size=4, training=True, augmenter=aug)
    xb, yb = next(iter(ds))
    assert xb.shape == (4, 32, 32, 3) and yb.shape == (4,)
    assert float(xb.numpy().min()) >= 0.0 and float(xb.numpy().max()) <= 255.0
