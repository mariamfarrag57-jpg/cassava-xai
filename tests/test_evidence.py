"""Independent checks on the supplied audit and Keras normalization round trip."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from cassava.audit import digest, check
from cassava.model import build_model


def test_published_manifest():
    folder = Path(__file__).resolve().parents[1] / "reports" / "audit"
    manifest = folder / "manifest.csv"
    assert digest(manifest) == json.loads((folder / "split.json").read_text())["sha256"]
    d = pd.read_csv(manifest, dtype={"phash": str})
    check(d)
    assert len(d) == 9430 and not d[["missing", "invalid", "corrupt"]].any().any()
    pairs = pd.read_csv(folder / "duplicates.csv")
    assert (d.split.to_numpy()[pairs.left] == d.split.to_numpy()[pairs.right]).all()
    assert pairs.exact.sum() == 59 and (pairs.exact & pairs.conflict).sum() == 50
    assert d.split.value_counts().to_dict() == dict(train=6601, val=1415, test=1414)


def test_normalization_checkpoint(tmp_path):
    model, _ = build_model("efficientnetb0", 5, 64, weights=None)
    norm = next(l for l in model.layers if isinstance(l, tf.keras.layers.Normalization))
    norm.adapt_mean.assign([0.485, 0.456, 0.406])
    norm.finalize_state()
    file = tmp_path / "stage.weights.h5"
    model.save_weights(file)
    clean = tf.keras.models.clone_model(model)
    clean.load_weights(file)
    restored = next(
        l for l in clean.layers if isinstance(l, tf.keras.layers.Normalization)
    )
    np.testing.assert_allclose(restored.mean, norm.mean)
    assert float(tf.reduce_sum(restored.mean)) > 1
