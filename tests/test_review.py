"""Adversarial protocol, attribution and analytical checks for the second review."""

import json
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from cassava import workflow as W, train
from cassava.explain import GradCAM
from cassava.metrics import report
from cassava.utils import load_config, run_name


def test_all_cross_split_distances():
    # Exhaust every cross-partition pair independently of the hash buckets.
    df = pd.read_csv("reports/audit/manifest.csv", dtype={"phash": str})
    bits = np.array([int(x, 16) for x in df.phash], dtype=np.uint64)
    pop = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    for a, b in [("train", "test"), ("train", "val"), ("test", "val")]:
        left, right = bits[df.split == a], bits[df.split == b]
        for i in range(0, len(left), 128):
            xor = left[i : i + 128, None] ^ right
            distances = pop[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(2)
            assert distances.min() > 5


def test_no_unfrozen_evaluation(tmp_path):
    with pytest.raises(RuntimeError, match="Freeze"):
        W.evaluate({}, {}, tmp_path, [])
    with pytest.raises(ValueError):
        W.setup(tmp_path, "experiment")


def test_inconsistent_grid():
    cfg = load_config()
    rows = [
        dict(
            run=run_name(b, w, s),
            backbone=b,
            weighted=w,
            seed=s,
            id=str(i),
            split="x",
            val={"macro_f1": 0.5},
        )
        for i, (b, w, s) in enumerate(train.grid(cfg))
    ]
    assert len(train.rank(rows, cfg)) == 15
    rows[1]["id"] = rows[0]["id"]
    with pytest.raises(ValueError):
        train.rank(rows, cfg)


def test_nontrivial_class_metrics():
    y = np.array([0, 0, 1, 2, 3, 4])
    pred = np.array([0, 1, 1, 2, 2, 4])
    m = report(y, np.eye(5)[pred], list("abcde"))
    assert np.isclose(m["macro_f1"], 0.6)
    assert np.isclose(m["weighted_f1"], 11 / 18)
    assert np.isclose(m["macro_precision"], 0.6)
    assert np.isclose(m["macro_recall"], 0.7)
    assert np.isclose(m["macro_auc_ovr"], 0.81)


def test_exact_gradcam_matches_class_activation():
    # The logit gradient for GAP followed by a linear classifier is W / area.
    inp = tf.keras.Input((3, 3, 2))
    maps = tf.keras.layers.Activation("linear")(inp)
    pool = tf.keras.layers.GlobalAveragePooling2D()(maps)
    pred = tf.keras.layers.Dense(2, activation="softmax", use_bias=False)(pool)
    model = tf.keras.Model(inp, pred)
    model.layers[-1].set_weights([np.array([[1.0, -1.0], [-2.0, 1.0]])])
    x = np.arange(9, dtype=np.float32).reshape(3, 3)
    batch = np.stack([x, np.full_like(x, 2)], axis=-1)[None]
    heat, _ = GradCAM(model)(batch, 0)
    np.testing.assert_allclose(heat[0], np.maximum(x - 4, 0) / 4, atol=1e-6)
