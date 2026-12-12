"""Read-only cross-check of completed evidence against MLflow and saved predictions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import mlflow, mlflow.keras
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score
from cassava.utils import load_json, save_json
from cassava.audit import digest, check
from cassava.train import rank
from cassava.workflow import NAME


def verify(out):
    cfg = load_json(out / "protocol.json")["config"]
    complete = load_json(out / "COMPLETE.json")
    lock = load_json(out / "selection.json")
    assert complete == dict(mode=cfg["mode"], selection=lock)
    assert lock == load_json(out / "evaluated.json")
    assert digest(out / "manifest.csv") == lock["split"]
    df = pd.read_csv(out / "manifest.csv", dtype={"phash": str})
    check(df)
    if cfg["mode"] == "smoke":
        master = pd.read_csv(Path(__file__).parents[1] / "reports/audit/manifest.csv")
        assert set(df.id) <= set(master.loc[master.split == "train", "id"])
    names = cfg["data"]["class_names"]
    truth = lambda part: np.array([names.index(l) for l in df[df.split == part].label])
    y = truth("test")
    counts = np.bincount(truth("train"))
    uri = "sqlite:///" + (out / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    exported = pd.read_csv(out / "mlflow_runs.csv")
    rows = []
    scores = []
    for name, (rid, sha, val) in lock["runs"].items():
        folder = out / "runs" / name
        row = load_json(folder / "validation.json")
        rows.append(row)
        assert (
            row["id"] == rid
            and row["split"] == lock["split"]
            and digest(folder / "model.keras") == sha
        )
        run = client.get_run(rid)
        assert (
            run.info.status == "FINISHED" and run.data.params["split"] == lock["split"]
        )
        assert set(
            [
                "keras",
                "curve.png",
                "model.keras",
                "final",
                "report.json",
                "protocol.json",
            ]
        ) <= {a.path for a in client.list_artifacts(rid)}
        hist = pd.read_csv(out / "history" / (name + ".csv"))
        np.testing.assert_allclose(hist.val_macro_f1.max(), val)
        epochs = {
            m.step: m.value for m in client.get_metric_history(rid, "val_macro_f1")
        }
        np.testing.assert_allclose(
            [epochs[i] for i in range(len(hist))], hist.val_macro_f1
        )
        if row["weighted"]:
            np.testing.assert_allclose(
                [row["class_weights"][str(i)] for i in range(5)],
                counts.sum() / (5 * counts),
            )
        else:
            assert row["class_weights"] is None
        prob = np.load(folder / "probabilities.npy")
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-5)
        report = classification_report(
            y, prob.argmax(1), target_names=names, output_dict=True, zero_division=0
        )
        metrics = load_json(folder / "test.json")
        expected = [
            report["accuracy"],
            report["macro avg"]["f1-score"],
            report["weighted avg"]["f1-score"],
            report["macro avg"]["precision"],
            report["macro avg"]["recall"],
            roc_auc_score(y, prob, multi_class="ovr"),
        ]
        np.testing.assert_allclose(
            [
                metrics[k]
                for k in [
                    "accuracy",
                    "macro_f1",
                    "weighted_f1",
                    "macro_precision",
                    "macro_recall",
                    "macro_auc_ovr",
                ]
            ],
            expected,
        )
        for c in names:
            np.testing.assert_allclose(
                [
                    metrics["per_class"][c][k]
                    for k in ("precision", "recall", "f1", "support")
                ],
                [report[c][k] for k in ("precision", "recall", "f1-score", "support")],
            )
        np.testing.assert_allclose(
            [
                run.data.metrics["test_macro_f1"],
                exported.set_index("run_id").loc[rid, "metrics.test_macro_f1"],
            ],
            expected[1],
        )
        scores.append(
            dict(run=name, id=rid, epochs=len(hist), test_macro_f1=expected[1])
        )
    assert (
        rank(rows, cfg).drop_duplicates(["backbone", "weighted"]).run.tolist()
        == lock["representatives"]
    )
    probe = np.load(
        out.parent / "data" / f"{lock['split']}_{cfg['data']['image_size']}_val.npy",
        mmap_mode="r",
    )[:8].astype("float32")
    errors = {}
    for alias in ("champion", "challenger"):
        name = lock[alias]
        info = client.get_model_version_by_alias(NAME, alias)
        assert info.run_id == lock["runs"][name][0]
        model = mlflow.keras.load_model(f"models:/{NAME}@{alias}")
        original = tf.keras.models.load_model(
            out / "runs" / name / "model.keras", compile=False
        )
        a = model(probe, training=False).numpy()
        b = original(probe, training=False).numpy()
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        errors[alias] = float(abs(a - b).max())
    eff = pd.read_csv(out / "efficiency_all.csv")
    assert len(eff) == 5 and eff.cpu.nunique() == 1 and eff.platform.nunique() == 1
    for name in lock["representatives"]:
        for kind in ["tflite_fp32", "tflite_dynint8"]:
            assert (out / "efficiency" / f"{name}_{kind}.tflite").stat().st_size > 0
    return dict(
        mode=cfg["mode"],
        split=lock["split"],
        runs=scores,
        alias_max_error=errors,
        train_counts=counts.tolist(),
        timed_models=len(eff),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    result = verify(Path(sys.argv[1]).resolve())
    if len(sys.argv) > 2:
        save_json(result, sys.argv[2])
    print(result)
