"""Shared orchestrator for Colab and CLI."""

import sys, subprocess, platform
from pathlib import Path
import mlflow, mlflow.keras
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from . import pipeline as P
from .audit import digest
from .utils import load_config, save_json, load_json
from .metrics import report, predict_proba
from .train import run_grid, tracking, freeze, scalars

NAME = "CassavaLeafDiseaseClassifier"


def setup(root="outputs", mode="smoke"):
    import importlib_resources, tensorflow_datasets as tfds

    if mode not in ("smoke", "full", "fixture"):
        raise ValueError(mode)
    cfg = load_config(Path(__file__).parents[2] / "configs/config.yaml")
    cfg["mode"] = mode
    out = Path(root).resolve() / mode
    out.mkdir(parents=True, exist_ok=True)
    cfg["data"]["data_dir"] = str(Path(root).resolve() / "data")
    gpu = tf.config.list_physical_devices("GPU")
    print(
        platform.python_version(),
        tf.__version__,
        tf.keras.__version__,
        tfds.__version__,
        mlflow.__version__,
        gpu,
    )
    if mode == "full" and not gpu:
        raise RuntimeError("Select a Colab GPU for full mode")
    if mode != "full":
        cfg["train"].update(head_epochs=1, finetune_epochs=1, batch_size=8)
        cfg["experiments"]["seeds"] = [0]
        cfg["data"]["image_size"] = 64
        cfg["efficiency"].update(warmup=2, n_timing_images=8)
        cfg["xai"].update(n_per_class_correct=1, n_per_class_wrong=1, lime_samples=30)
    env = (
        platform.platform()
        + "\n"
        + sys.version
        + "\n"
        + str(gpu)
        + "\n"
        + subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    env_path = out / "environment.txt"
    if not env_path.exists():
        env_path.write_text(env, encoding="utf8")
    else:
        (out / "resume_environment.txt").write_text(env, encoding="utf8")
    return cfg, out


def verify_inputs(cfg, data, out):
    if (
        load_json(out / "protocol.json")["config"] != cfg
        or load_json(out / "split.json")["sha256"] != data["split"]
    ):
        raise ValueError("Configuration or split differs from preparation")


def validated(cfg, data, out, rows):
    if not (out / "selection.json").exists():
        raise RuntimeError("Freeze the validation ranking first")
    verify_inputs(cfg, data, out)
    lock = freeze(rows, cfg, out)
    tracking(out, cfg)
    for r in rows:
        if (
            r["split"] != data["split"]
            or digest(out / "runs" / r["run"] / "model.keras") != r["hash"]
        ):
            raise ValueError("Changed checkpoint or split")
    return lock


def evaluate(cfg, data, out, rows):
    lock = validated(cfg, data, out, rows)
    records = []
    for r in rows:
        name = r["run"]
        folder = out / "runs" / name
        result = folder / "test.json"
        if not result.exists():
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(folder / "model.keras", compile=False)
            probs = predict_proba(model, data["x_test"])
            metrics = report(data["y_test"], probs, data["class_names"])
            np.save(folder / "probabilities.npy", probs)
            pd.DataFrame(
                {
                    "actual": data["y_test"],
                    "predicted": probs.argmax(1),
                    "confidence": probs.max(1),
                }
            ).to_csv(folder / "predictions.csv", index_label="index")
            plt.close(P.plot_confusion(r | {"test": metrics}, folder / "confusion.png"))
            save_json(metrics, folder / "test_report.json")
            with mlflow.start_run(run_id=r["id"]):
                mlflow.log_metrics(
                    {"test_" + k: v for k, v in scalars(metrics).items()}
                )
                for f in [
                    out / "selection.json",
                    folder / "test_report.json",
                    folder / "confusion.png",
                    folder / "predictions.csv",
                ]:
                    mlflow.log_artifact(str(f), "final")
            save_json(metrics, result)
        saved = load_json(result)
        if saved != report(
            data["y_test"], np.load(folder / "probabilities.npy"), data["class_names"]
        ):
            raise ValueError("Cached test report differs from saved predictions")
        records.append(
            {k: r[k] for k in ("run", "backbone", "weighted", "seed")}
            | scalars(load_json(result))
        )
    table = pd.DataFrame(records)
    table.to_csv(out / "all_runs.csv", index=False)
    cols = [c for c in table.columns[4:] if not c.startswith("support_")]
    keys = ["backbone", "weighted"]
    means = table.groupby(keys)[cols].mean()
    std = table.groupby(keys)[cols].std()
    summary = means.copy().astype(object)
    for c in cols:
        summary[c] = [
            f"{m:.4f} ± {s:.4f}" if pd.notna(s) else f"{m:.4f} (one seed)"
            for m, s in zip(means[c], std[c])
        ]
    summary.to_csv(out / "summary_mean_std.csv")
    minority = data["counts"].drop(index="Total").train.idxmin()
    transfers = table[table.backbone != "cnn"].set_index(["backbone", "seed"])
    delta = transfers[transfers.weighted][cols] - transfers[~transfers.weighted][cols]
    delta["minority_class"] = minority
    delta.to_csv(out / "weighted_minus_unweighted.csv")
    plt.close(P.plot_per_class_f1(table, out / "per_class.png"))
    means[["accuracy", "macro_f1", "weighted_f1"]].plot.bar(
        yerr=std[["accuracy", "macro_f1", "weighted_f1"]].fillna(0),
        ylim=(0, 1.1),
        rot=30,
    )
    plt.tight_layout()
    plt.savefig(out / "comparison.png")
    plt.close()
    save_json(lock, out / "evaluated.json")
    return summary


def register(cfg, data, out, rows):
    lock = validated(cfg, data, out, rows)
    if load_json(out / "evaluated.json") != lock:
        raise ValueError("Final evaluation incomplete")
    client = mlflow.MlflowClient()
    metadata = {}
    for alias in ("challenger", "champion"):
        name = lock[alias]
        rid = lock["runs"][name][0]
        existing = [
            v for v in client.search_model_versions(f"name='{NAME}'") if v.run_id == rid
        ]
        version = (
            existing[0]
            if existing
            else mlflow.register_model(f"runs:/{rid}/keras", NAME)
        )
        client.set_registered_model_alias(NAME, alias, version.version)
        info = client.get_model_version_by_alias(NAME, alias)
        if info.run_id != rid:
            raise ValueError("Wrong registered source")
        uri = f"models:/{NAME}@{alias}"
        model = mlflow.keras.load_model(uri)
        original = tf.keras.models.load_model(
            out / "runs" / name / "model.keras", compile=False
        )
        probe = data["x_val"][:16].astype("float32")
        a, b = (
            original(probe, training=False).numpy(),
            model(probe, training=False).numpy(),
        )
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        metadata[alias] = dict(
            uri=uri,
            version=info.version,
            source=info.source,
            run_id=rid,
            run=name,
            max_absolute_error=float(abs(a - b).max()),
        )
    export = out / "cassava_final.keras"
    model.save(export)
    metadata["champion"]["export_sha256"] = digest(export)
    save_json(metadata, out / "registry.json")
    return metadata


def verify_registry(cfg, data, out):
    verify_inputs(cfg, data, out)
    lock = load_json(out / "selection.json")
    if lock != load_json(out / "evaluated.json") or lock["split"] != data["split"]:
        raise RuntimeError("Final evaluation incomplete")
    tracking(out, cfg)
    metadata = load_json(out / "registry.json")
    client = mlflow.MlflowClient()
    for alias in ("champion", "challenger"):
        v = client.get_model_version_by_alias(NAME, alias)
        if (
            v.run_id != lock["runs"][lock[alias]][0]
            or v.run_id != metadata[alias]["run_id"]
            or v.version != metadata[alias]["version"]
        ):
            raise RuntimeError("Registry no longer matches frozen selection")
    if digest(out / "cassava_final.keras") != metadata["champion"]["export_sha256"]:
        raise ValueError("Champion export changed")


def explain(cfg, data, out):
    verify_registry(cfg, data, out)
    meta = load_json(out / "registry.json")["champion"]
    version = mlflow.MlflowClient().get_model_version_by_alias(NAME, "champion")
    if version.run_id != meta["run_id"] or version.version != meta["version"]:
        raise RuntimeError("Alias changed")
    model = mlflow.keras.load_model("models:/CassavaLeafDiseaseClassifier@champion")
    result = P.run_xai(cfg, data, model, out, run_lime=True)
    with mlflow.start_run(run_id=meta["run_id"]):
        mlflow.log_artifacts(str(out / "xai"), "xai")
        mlflow.log_metrics(
            {
                "xai_" + k: v
                for k, v in result["summary"].items()
                if isinstance(v, (int, float))
            }
        )
        mlflow.log_artifact(str(out / "registry.json"))
    save_json(
        dict(
            run_id=meta["run_id"],
            split=data["split"],
            summary=digest(out / "xai" / "xai_summary.json"),
        ),
        out / "explained.json",
    )
    return result


def finish(cfg, data, out, rows):
    lock = validated(cfg, data, out, rows)
    verify_registry(cfg, data, out)
    if load_json(out / "explained.json") != dict(
        run_id=lock["runs"][lock["champion"]][0],
        split=data["split"],
        summary=digest(out / "xai" / "xai_summary.json"),
    ):
        raise RuntimeError("XAI results do not match champion")
    summary = load_json(out / "xai" / "xai_summary.json")
    records = []
    for name in lock["representatives"]:
        row = next(r for r in rows if r["run"] == name)
        path = out / "runs" / name / "model.keras"
        if name == lock["champion"]:
            path = out / "cassava_final.keras"
        target = out / "bench" / (name + ".keras")
        target.parent.mkdir(exist_ok=True)
        import shutil

        shutil.copyfile(path, target)
        eff = P.measure_efficiency(cfg, data, target, out)
        records.append(eff)
        with mlflow.start_run(run_id=row["id"]):
            mlflow.log_metrics(
                {"eff_" + k: v for k, v in eff.items() if isinstance(v, (float, int))}
            )
            for f in (out / "efficiency").glob(name + "*"):
                mlflow.log_artifact(str(f), "efficiency")
        if name == lock["champion"]:
            P.write_final_metrics(
                row
                | dict(
                    mode=cfg["mode"], test=load_json(out / "runs" / name / "test.json")
                ),
                eff,
                summary,
                out,
            )
    table = pd.DataFrame(records)
    table.to_csv(out / "efficiency_all.csv", index=False)
    table.plot.scatter("tflite_fp32_mean_ms", "tflite_fp32_macro_f1")
    for _, r in table.iterrows():
        plt.annotate(
            r.model, (r.tflite_fp32_mean_ms, r.tflite_fp32_macro_f1), fontsize=7
        )
    plt.savefig(out / "tradeoff.png", bbox_inches="tight")
    plt.close()
    runs = mlflow.search_runs(experiment_ids=[tracking(out, cfg)])
    runs.to_csv(out / "mlflow_runs.csv", index=False)
    if not all(
        r["id"] in set(runs.loc[runs.status == "FINISHED", "run_id"]) for r in rows
    ):
        raise RuntimeError("Missing tracked run")
    save_json(dict(mode=cfg["mode"], selection=lock), out / "COMPLETE.json")
    return table
