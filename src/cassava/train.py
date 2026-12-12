"""Training is blind to held-out inputs. Resume at the last completed stage."""

import time
from pathlib import Path
import mlflow
import mlflow.keras
import numpy as np
import pandas as pd
import tensorflow as tf
from .data import make_dataset, build_augmenter, compute_class_weights
from .model import build_model, freeze_backbone, unfreeze_top
from .metrics import MacroF1EarlyStopping, predict_proba, report
from .utils import save_json, load_json, run_name, set_seed
from .audit import digest


def tracking(out, cfg):
    out = Path(out).resolve()
    uri = "sqlite:///" + (out / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    name = cfg["project"] + "-" + cfg["mode"]
    if not mlflow.get_experiment_by_name(name):
        mlflow.create_experiment(name, artifact_location=(out / "artifacts").as_uri())
    return mlflow.set_experiment(name).experiment_id


def grid(cfg):
    e = cfg["experiments"]
    return [
        (b, w, s)
        for b in ["cnn", *e["backbones"]]
        for w in ([False] if b == "cnn" else e["class_weighting"])
        for s in e["seeds"]
    ]


def scalars(metrics):
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float))} | {
        k + "_" + c: v
        for c, row in metrics["per_class"].items()
        for k, v in row.items()
    }


def train_one(cfg, data, backbone, weighted, seed, out, verbose=2):
    from .pipeline import plot_history
    import matplotlib.pyplot as plt

    name = run_name(backbone, weighted, seed)
    folder = out / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "validation.json"
    path = folder / "model.keras"
    if done.exists():
        row = load_json(done)
        if row["split"] != data["split"] or digest(path) != row["hash"]:
            raise ValueError("Run mismatch")
        # Final artifact logging may have been interrupted after training.
        if (
            mlflow.get_run(row["id"]).info.status != "FINISHED"
            and not (out / "selection.json").exists()
        ):
            raise ValueError("Training tracking incomplete")
        return row
    if (out / "selection.json").exists():
        raise RuntimeError("Selection frozen")
    t = cfg["train"]
    tf.keras.backend.clear_session()
    set_seed(seed)
    tf.keras.mixed_precision.set_global_policy("float32")
    scratch = backbone == "cnn"
    params = dict(
        backbone=backbone, weighted=weighted, seed=seed, split=data["split"], run=name
    )
    cw = compute_class_weights(data["y_train"], 5) if weighted else None
    state = folder / "started.json"
    with mlflow.start_run(
        run_name=name, run_id=load_json(state)["id"] if state.exists() else None
    ) as active:
        rid = active.info.run_id
        save_json(dict(id=rid), state)
        init = None if scratch or cfg["mode"] == "fixture" else "imagenet"
        mlflow.log_params(
            params
            | t
            | dict(
                split_seed=cfg["data"]["split_seed"],
                dataset=cfg["data"]["tfds_name"],
                weights=str(cw),
                initialization=str(init),
                mode=cfg["mode"],
                image_size=cfg["data"]["image_size"],
                optimizer="Adam",
                max_epochs=(
                    t["head_epochs"] + t["finetune_epochs"]
                    if not scratch or cfg["mode"] == "full"
                    else t["head_epochs"]
                ),
            )
        )
        for file in ["protocol.json", "split.json", "audit.json", "environment.txt"]:
            mlflow.log_artifact(str(out / file))
        model, layers = build_model(
            backbone, 5, cfg["data"]["image_size"], t["dropout"], weights=init
        )
        train = make_dataset(
            data["x_train"],
            data["y_train"],
            t["batch_size"],
            True,
            build_augmenter(cfg["augment"]),
            seed,
        )
        val = make_dataset(data["x_val"], data["y_val"], t["batch_size"], False)
        history = []
        stages = ["head"] if scratch else ["head", "finetune"]
        best = -1
        elapsed = 0
        for stage in stages:
            if stage == "head":
                freeze_backbone(layers)
            else:
                unfreeze_top(layers, t["unfreeze_fraction"])
            stage_file = folder / (stage + ".json")
            checkpoint = folder / (stage + ".weights.h5")
            if not stage_file.exists():
                start = time.monotonic()
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(t[stage + "_lr"]),
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"],
                    jit_compile=False,
                )
                es = MacroF1EarlyStopping(
                    data["x_val"],
                    data["y_val"],
                    t["early_stopping_patience"],
                    t["batch_size"],
                )
                schedule = tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=t["lr_factor"], patience=t["lr_patience"]
                )

                def log_epoch(epoch, logs):
                    if not np.isfinite(list(logs.values())).all():
                        raise FloatingPointError(str(logs))
                    mlflow.log_metrics(
                        {k: float(v) for k, v in logs.items()},
                        step=len(history) + epoch,
                    )

                epochs = t[stage + "_epochs"] + (
                    t["finetune_epochs"] if scratch and cfg["mode"] == "full" else 0
                )
                h = model.fit(
                    train,
                    validation_data=val,
                    epochs=epochs,
                    verbose=verbose,
                    class_weight=cw,
                    callbacks=[
                        es,
                        schedule,
                        tf.keras.callbacks.LambdaCallback(on_epoch_end=log_epoch),
                    ],
                )
                model.save_weights(checkpoint)
                save_json(
                    dict(
                        best=es.best,
                        epoch=es.best_epoch + 1,
                        seconds=time.monotonic() - start,
                        history=pd.DataFrame(h.history)
                        .assign(stage=stage)
                        .to_dict("records"),
                    ),
                    stage_file,
                )
            result = load_json(stage_file)
            model.load_weights(checkpoint)
            history.extend(result["history"])
            elapsed += result["seconds"]
            if result["best"] > best:
                best = result["best"]
                winner = checkpoint
        model.load_weights(winner)
        # Clone the actual graph, retaining ImageNet-specific preprocessing layers.
        clean = tf.keras.models.clone_model(model)
        # Loading through Keras refreshes Normalization's cached mean and variance.
        clean.load_weights(winner)
        clean.save(path)
        clean = tf.keras.models.load_model(path, compile=False)
        probe = data["x_val"][:8].astype("float32")
        np.testing.assert_allclose(
            model(probe, training=False),
            clean(probe, training=False),
            rtol=1e-5,
            atol=1e-6,
        )
        val_metrics = report(
            data["y_val"], predict_proba(clean, data["x_val"]), data["class_names"]
        )
        np.testing.assert_allclose(best, val_metrics["macro_f1"], atol=1e-6)
        row = params | dict(
            id=rid,
            val=val_metrics,
            seconds=elapsed,
            selected=winner.name,
            hash=digest(path),
            class_weights=cw,
        )
        hist = out / "history" / (name + ".csv")
        hist.parent.mkdir(exist_ok=True)
        pd.DataFrame(history).to_csv(hist, index=False)
        plt.close(plot_history(out, row, folder / "curve.png"))
        save_json(row, folder / "report.json")
        mlflow.log_metrics(
            {"selected_val_" + k: v for k, v in scalars(val_metrics).items()}
            | dict(train_seconds=elapsed, parameters=clean.count_params())
        )
        mlflow.log_artifact(str(hist))
        for file in [path, folder / "curve.png", folder / "report.json"]:
            mlflow.log_artifact(str(file))
        if not any(
            a.path == "keras" for a in mlflow.MlflowClient().list_artifacts(rid)
        ):
            probe = data["x_val"][:2].astype("float32")
            mlflow.keras.log_model(
                clean,
                artifact_path="keras",
                signature=mlflow.models.infer_signature(
                    probe, clean(probe, training=False).numpy()
                ),
                pip_requirements=[
                    "tensorflow==" + tf.__version__,
                    "keras==" + tf.keras.__version__,
                ],
            )
        logged = mlflow.keras.load_model("runs:/" + rid + "/keras")
        probe = data["x_val"][:2].astype("float32")
        np.testing.assert_allclose(
            clean(probe, training=False),
            logged(probe, training=False),
            rtol=1e-5,
            atol=1e-6,
        )
    save_json(row, done)
    return row


def run_grid(cfg, data, out, verbose=2):
    from .workflow import verify_inputs

    verify_inputs(cfg, data, out)
    tracking(out, cfg)
    limited = {
        k: data[k]
        for k in ("x_train", "y_train", "x_val", "y_val", "class_names", "split")
    }
    return [train_one(cfg, limited, *spec, out, verbose) for spec in grid(cfg)]


def rank(rows, cfg):
    expected = {run_name(*spec) for spec in grid(cfg)}
    if (
        len(rows) != len(expected)
        or {r["run"] for r in rows} != expected
        or any(
            run_name(r["backbone"], r["weighted"], r["seed"]) != r["run"] for r in rows
        )
        or len({r["id"] for r in rows}) != len(rows)
        or len({r["split"] for r in rows}) != 1
    ):
        raise ValueError("Incomplete grid")
    table = pd.DataFrame(
        [
            {k: r[k] for k in ("backbone", "weighted", "seed", "run")}
            | dict(f1=r["val"]["macro_f1"])
            for r in rows
        ]
    )
    if not np.isfinite(table.f1).all():
        raise ValueError("Invalid validation F1")
    keys = ["backbone", "weighted"]
    table["mean"] = table.groupby(keys).f1.transform("mean")
    table["std"] = table.groupby(keys).f1.transform("std")
    return table.sort_values(
        ["mean", *keys, "f1", "seed"], ascending=[False, True, True, False, True]
    )


def freeze(rows, cfg, out):
    table = rank(rows, cfg)
    reps = table.drop_duplicates(["backbone", "weighted"]).run.tolist()
    lock = {
        "split": rows[0]["split"],
        "champion": reps[0],
        "challenger": reps[1],
        "representatives": reps,
        "runs": {r["run"]: [r["id"], r["hash"], r["val"]["macro_f1"]] for r in rows},
    }
    file = out / "selection.json"
    if file.exists():
        if load_json(file) != lock:
            raise ValueError("Frozen decisions changed")
    else:
        table.to_csv(out / "validation.csv", index=False)
        save_json(lock, file)
    return lock
