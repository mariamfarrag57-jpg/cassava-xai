import io, inspect
import numpy as np
import pandas as pd
import pytest
from PIL import Image
import tensorflow as tf
from cassava import audit, train, workflow as W
from cassava.metrics import report
from cassava.explain import GradCAM, top_region
from cassava.model import build_model
from cassava.utils import load_config, run_name


def raw(seed):
    f = io.BytesIO()
    Image.fromarray(
        np.random.default_rng(seed).integers(0, 256, (40, 48, 3), dtype="uint8")
    ).save(f, format="PNG")
    return f.getvalue()


def test_audit(tmp_path):
    names = list("abcde")
    records = [(str(i), names[i % 5], raw(i)) for i in range(100)]
    df = audit.audit(records + [("copy", "c", raw(0))], names, tmp_path)
    assert df.conflict_group.sum() == 2 and df.width.min() == 48
    audit.partition(df, load_config()["data"])
    assert df.split.iloc[0] == df.split.iloc[-1]
    df.loc[0, "split"] = "test" if df.split.iloc[0] != "test" else "train"
    with pytest.raises(ValueError):
        audit.check(df)
    with pytest.raises(ValueError):
        audit.audit(
            [("a", "", "bad".encode()), ("b", "unknown", raw(1))], names, tmp_path
        )


def test_connected_near():
    df = pd.DataFrame(
        dict(phash=["00", "1f", "3ff", "ffff"], sha256=list("abcd"), label=list("abcd"))
    )
    ids, pairs = audit.groups(df)
    assert ids[0] == ids[2] != ids[3] and len(pairs) == 2
    assert top_region(np.zeros((5, 5)), 0.2).sum() == 5


def test_ranking_and_freeze(tmp_path):
    cfg = load_config()
    rows = [
        dict(
            run=run_name(b, w, s),
            backbone=b,
            weighted=w,
            seed=s,
            split="same",
            id=str(i),
            hash=str(i),
            val={"macro_f1": 0.9 if b == "cnn" else (0.95 if s == 0 else 0.4)},
            test={"macro_f1": 0 if b == "cnn" else 1},
        )
        for i, (b, w, s) in enumerate(train.grid(cfg))
    ]
    assert len(rows) == 15
    with pytest.raises(ValueError):
        train.rank(rows[:-1], cfg)
    assert train.freeze(rows, cfg, tmp_path)["champion"] == "cnn_unweighted_seed0"
    rows[0]["val"]["macro_f1"] = 0
    with pytest.raises(ValueError):
        train.freeze(rows, cfg, tmp_path)
    assert "x_test" not in inspect.getsource(train.train_one)
    m = report(np.arange(5), np.eye(5), list("abcde"))
    assert m["macro_auc_ovr"] == m["macro_recall"] == m["macro_precision"] == 1


@pytest.mark.parametrize("bb", ["cnn", "efficientnetb0", "mobilenetv3large"])
def test_scale_and_gradient(bb):
    model, _ = build_model(bb, 5, 64, weights=None)
    scale = next(l for l in model.layers if isinstance(l, tf.keras.layers.Rescaling))
    x = np.full((2, 64, 64, 3), 255, dtype="float32")
    np.testing.assert_allclose(
        tf.keras.Model(model.input, scale.output)(x), 1, atol=1e-5
    )
    assert np.isfinite(GradCAM(model)(x)[0]).all()
    if bb != "cnn":
        base = tf.keras.Model(model.input, model.get_layer("gap").input)
        base.trainable = False
        inp = tf.keras.Input((64, 64, 3))
        pool = tf.keras.layers.GlobalAveragePooling2D()(base(inp))
        nested = tf.keras.Model(
            inp, tf.keras.layers.Dense(5, activation="softmax")(pool)
        )
        cams, p = GradCAM(nested)(x)
        assert cams.shape == (2, 64, 64)
        np.testing.assert_allclose(p, nested(x), atol=1e-6)


def test_registry_lite(tmp_path):
    cfg, out = W.setup(tmp_path, "fixture")
    train.tracking(out, cfg)
    import mlflow

    model, _ = build_model("cnn", 5, 64, weights=None)
    x = np.random.default_rng(1).integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    with mlflow.start_run() as r:
        mlflow.log_metric("probe", 1)
        mlflow.keras.log_model(
            model,
            artifact_path="keras",
            pip_requirements=["tensorflow==" + tf.__version__],
        )
        rid = r.info.run_id
    v = mlflow.register_model("runs:/" + rid + "/keras", W.NAME)
    mlflow.MlflowClient().set_registered_model_alias(W.NAME, "champion", v.version)
    loaded = mlflow.keras.load_model("models:/CassavaLeafDiseaseClassifier@champion")
    np.testing.assert_allclose(model(x), loaded(x), atol=1e-5)
    model.save(out / "tiny.keras")
    stats = W.P.measure_efficiency(
        cfg, dict(x_test=x, y_test=np.arange(5)), out / "tiny.keras", out
    )
    assert stats["tflite_fp32_mb"] > 0 and stats["tflite_dynint8_p95_ms"] > 0
