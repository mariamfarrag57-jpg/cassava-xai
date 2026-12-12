"""End-to-end steps used by the notebook (and by scripts/run_pipeline.py).

Each step reads/writes files under ``out_dir`` so steps can be re-run separately.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_json, run_name, save_json

# Figure style: thin marks, recessive grid, fixed categorical order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_LABELS = {
    "cbb": "CBB",
    "cbsd": "CBSD",
    "cgm": "CGM",
    "cmd": "CMD",
    "healthy": "Healthy",
}


def _style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
        }
    )
    return plt


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
from .audit import prepare as prepare_data


def plot_class_distribution(data, out_path):
    plt = _style()
    c = data["counts"].drop(index="Total")["total"].sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ax.barh(c.index, c.values, color=BLUE, height=0.6)
    for y, v in enumerate(c.values):
        ax.text(v * 1.01, y, f"{v:,}", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Images")
    ax.grid(axis="y", visible=False)
    ax.set_title("iCassava 2019 labelled images per class", loc="left")
    fig.savefig(out_path)
    return fig


def plot_samples(data, out_path, per_class=4, seed=0):
    plt = _style()
    rng = np.random.default_rng(seed)
    names = data["class_names"]
    fig, axes = plt.subplots(
        len(names), per_class, figsize=(per_class * 1.6, len(names) * 1.7)
    )
    for c, n in enumerate(names):
        idx = rng.choice(np.where(data["y_train"] == c)[0], per_class, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(data["x_train"][i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(
                    CLASS_LABELS.get(n, n), rotation=0, ha="right", va="center"
                )
    fig.savefig(out_path)
    return fig


# --------------------------------------------------------------------------
# 2. Results of the experiment grid
# --------------------------------------------------------------------------
def plot_per_class_f1(df, out_path):
    """Per-class test F1 (mean over seeds): weighted vs unweighted, one panel per backbone."""
    plt = _style()
    f1_cols = [c for c in df.columns if c.startswith("f1_")]
    backbones = sorted(df.backbone.unique())
    fig, axes = plt.subplots(
        1,
        len(backbones),
        figsize=(5.2 * len(backbones), 3.0),
        sharey=True,
        squeeze=False,
    )
    x = np.arange(len(f1_cols))
    for ax, bb in zip(axes[0], backbones):
        for k, (w, color, lab) in enumerate(
            ((False, ORANGE, "Unweighted"), (True, BLUE, "Class-weighted"))
        ):
            s = df[(df.backbone == bb) & (df.weighted == w)]
            if s.empty:
                continue
            m, sd = s[f1_cols].mean(), s[f1_cols].std(ddof=1).fillna(0)
            ax.bar(
                x + (k - 0.5) * 0.36,
                m.values,
                0.34,
                yerr=sd.values,
                color=color,
                label=lab,
                error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 2},
            )
        ax.set_xticks(x, [CLASS_LABELS.get(c[3:], c[3:]) for c in f1_cols])
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(bb, loc="right", fontsize=10, color=INK2)
    axes[0, 0].set_ylabel("Test F1 (mean ± std, across seeds)")
    axes[0, 0].legend(
        loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, borderaxespad=0
    )
    fig.savefig(out_path)
    return fig


def plot_confusion(run, out_path, normalize=True):
    plt = _style()
    cm = np.array(run["test"]["confusion_matrix"], dtype=float)
    names = [CLASS_LABELS.get(n, n) for n in run["test"]["per_class"]]
    shown = cm / cm.sum(1, keepdims=True) if normalize else cm
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            txt = (
                f"{shown[i, j]:.2f}\n({int(cm[i, j])})"
                if normalize
                else f"{int(cm[i, j])}"
            )
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if shown[i, j] > 0.55 * shown.max() else INK,
            )
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (test) - {run['run']}", loc="left", fontsize=9)
    fig.savefig(out_path)
    return fig


def plot_history(out_dir, run, out_path):
    plt = _style()
    h = pd.read_csv(Path(out_dir) / "history" / f"{run['run']}.csv")
    h["step"] = np.arange(1, len(h) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    axes[0].plot(h.step, h.loss, color=BLUE, lw=2, label="train")
    axes[0].plot(h.step, h.val_loss, color=ORANGE, lw=2, label="validation")
    axes[0].set_title("Loss", loc="left")
    axes[0].legend()
    axes[1].plot(h.step, h.val_macro_f1, color=BLUE, lw=2)
    axes[1].set_title("Validation macro F1", loc="left")
    n_head = int((h.stage == "head").sum())
    for ax in axes:
        ax.axvline(n_head + 0.5, color=INK2, lw=1, ls="--")
        ax.set_xlabel("Epoch (head | fine-tune)")
    fig.savefig(out_path)
    return fig


# --------------------------------------------------------------------------
# 3. Efficiency (runs in a subprocess with the GPU hidden -> true CPU timing)
# --------------------------------------------------------------------------
def measure_efficiency(cfg, data, model_path, out_dir) -> dict:
    out_dir = Path(out_dir)
    eff_dir = out_dir / "efficiency"
    eff_dir.mkdir(parents=True, exist_ok=True)
    sample = eff_dir / "timing_images.npy"
    if not sample.exists():
        n = len(data["x_test"])
        tmp = sample.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, data["x_test"][:n])
        tmp.replace(sample)
    np.save(eff_dir / "labels.npy", data["y_test"])
    out_json = eff_dir / f"{Path(model_path).stem}.json"
    if not out_json.exists():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2")
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cassava.efficiency",
                "--model",
                str(model_path),
                "--images",
                str(sample),
                "--out",
                str(out_json),
                "--n",
                str(cfg["efficiency"]["n_timing_images"]),
                "--warmup",
                str(cfg["efficiency"]["warmup"]),
            ],
            check=True,
            env=env,
        )
    return load_json(out_json)


# --------------------------------------------------------------------------
# 4. XAI
# --------------------------------------------------------------------------
def run_xai(cfg, data, model, out_dir, run_lime=True) -> dict:
    """Grad-CAM (+LIME) on correct and wrong test images of every class, with checks."""
    from .explain import (
        GradCAM,
        deletion_test,
        gradcam_lime_iou,
        leaf_focus,
        leaf_mask,
        lime_explain,
        overlay,
        pick_examples,
    )
    from .metrics import predict_proba

    plt = _style()
    xcfg = cfg["xai"]
    out_dir = Path(out_dir) / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = data["class_names"]
    x, y = data["x_test"], data["y_test"]
    probs = predict_proba(model, x)
    pred = probs.argmax(1)
    gc = GradCAM(model)

    # --- quantitative checks on the WHOLE test set -------------------------
    cams = np.concatenate(
        [
            gc(x[i : i + 32].astype(np.float32), pred[i : i + 32])[0]
            for i in range(0, len(x), 32)
        ]
    )
    focus = pd.DataFrame([leaf_focus(c, leaf_mask(im)) for c, im in zip(cams, x)])
    import tensorflow as tf
    from .utils import set_seed

    set_seed(73)
    randomized = tf.keras.models.clone_model(model)
    randomized.set_weights(model.get_weights())
    for src, dst in zip(model.layers, randomized.layers):
        if isinstance(src, tf.keras.layers.Normalization):
            dst.set_weights(src.get_weights())
            dst.finalize_state()
    # Serialized initializers may carry the training seed. Explicitly redraw kernels.
    rng = np.random.default_rng(73)
    for v in randomized.weights:
        if "kernel" in v.name:
            v.assign(
                rng.normal(
                    0, np.sqrt(2 / np.prod(v.shape[:-1])), tuple(v.shape)
                ).astype("float32")
            )
    random_gc = GradCAM(randomized)

    def similarity(other):
        a = cams.reshape(len(x), -1)
        b = other.reshape(len(x), -1)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        return np.divide(
            (a * b).sum(1), den, out=np.full(len(x), np.nan), where=den > 0
        )

    for key, engine, offset in [
        ("brightness_cosine", gc, 8),
        ("randomized_cosine", random_gc, 0),
    ]:
        maps = np.concatenate(
            [
                engine(
                    np.minimum(x[i : i + 16].astype("float32") + offset, 255),
                    pred[i : i + 16],
                )[0]
                for i in range(0, len(x), 16)
            ]
        )
        focus[key] = similarity(maps)
        del maps
    focus["blank"] = cams.max(axis=(1, 2)) == 0
    focus["index"] = range(len(x))
    focus["predicted"] = [names[i] for i in pred]
    focus["confidence"] = probs.max(1)
    focus["background"] = 1 - focus.energy_on_leaf
    pad = max(1, x.shape[1] // 10)
    border = np.ones(cams.shape[1:], bool)
    border[pad:-pad, pad:-pad] = False
    focus["border_ratio"] = [leaf_focus(c, border)["ratio"] for c in cams]
    focus.loc[
        focus.blank, ["ratio", "energy_on_leaf", "background", "border_ratio"]
    ] = np.nan
    focus.loc[focus.leaf_area == 0, "ratio"] = np.nan
    focus["true"] = [CLASS_LABELS.get(names[t], names[t]) for t in y]
    focus["correct"] = pred == y
    dele = {
        k: []
        for k in (
            "conf_before",
            "drop_gradcam",
            "drop_random",
            "flip_gradcam",
            "flip_random",
        )
    }
    for i in range(0, len(x), 64):
        r = deletion_test(
            model, x[i : i + 64], cams[i : i + 64], frac=xcfg["top_frac"], seed=i
        )
        for k in dele:
            dele[k].append(r[k])
    dele = {k: np.concatenate(v) for k, v in dele.items()}
    focus["drop_gradcam"], focus["drop_random"] = (
        dele["drop_gradcam"],
        dele["drop_random"],
    )
    focus.loc[focus.blank, ["drop_gradcam", "drop_random"]] = np.nan
    focus.to_csv(out_dir / "gradcam_checks_per_image.csv", index=False)

    by_class = focus.groupby("true").agg(
        blank=("blank", "sum"),
        brightness_cosine=("brightness_cosine", "mean"),
        randomized_cosine=("randomized_cosine", "mean"),
        background=("background", "mean"),
        border_ratio=("border_ratio", "mean"),
        leaf_focus_ratio=("ratio", "mean"),
        energy_on_leaf=("energy_on_leaf", "mean"),
        leaf_area=("leaf_area", "mean"),
        drop_gradcam=("drop_gradcam", "mean"),
        drop_random=("drop_random", "mean"),
        n=("ratio", "size"),
    )
    by_correct = focus.groupby("correct")[
        ["ratio", "energy_on_leaf", "drop_gradcam", "drop_random"]
    ].mean()
    by_class.to_csv(out_dir / "gradcam_checks_by_class.csv")

    # --- qualitative grids --------------------------------------------------
    picks = pick_examples(
        y, probs, xcfg["n_per_class_correct"], xcfg["n_per_class_wrong"]
    )
    _gradcam_grid(
        plt,
        x,
        y,
        pred,
        probs,
        cams,
        picks,
        names,
        overlay,
        out_dir / "gradcam_examples.png",
    )

    review = focus.iloc[[i for i, _ in picks]].copy()
    for col in [
        "symptom",
        "soil",
        "hand",
        "other_vegetation",
        "border",
        "lighting",
        "other_shortcut",
        "notes",
    ]:
        review[col] = "unreviewed"
    review.to_csv(out_dir / "review_template.csv", index=False)
    by_correct.to_csv(out_dir / "by_correct.csv")
    by_class[["brightness_cosine", "randomized_cosine"]].plot.bar(ylim=(0, 1))
    plt.tight_layout()
    plt.savefig(out_dir / "stability.png")
    plt.close()
    lime_rows = []
    if run_lime:
        from skimage.segmentation import mark_boundaries

        sel = [p for p in picks if p[1] == "correct"][
            :: max(1, xcfg["n_per_class_correct"])
        ]
        sel += [p for p in picks if p[1] == "wrong"][
            :: max(1, xcfg["n_per_class_wrong"])
        ][:3]
        fig, axes = plt.subplots(
            len(sel), 3, figsize=(7.2, 2.4 * len(sel)), squeeze=False
        )
        for row, (i, kind) in enumerate(sel):
            lmask, _, lab = lime_explain(
                model, x[i], xcfg["lime_samples"], xcfg["lime_top_superpixels"], seed=i
            )
            agree = gradcam_lime_iou(cams[i], lmask)
            lime_rows.append(
                {
                    "index": i,
                    "kind": kind,
                    "true": names[y[i]],
                    "pred": names[pred[i]],
                    "iou_gradcam_lime": agree,
                }
            )
            axes[row, 0].imshow(x[i])
            axes[row, 1].imshow(overlay(x[i], cams[i]))
            axes[row, 2].imshow(
                mark_boundaries(x[i] / 255.0, lmask, color=(1, 1, 0), mode="thick")
            )
            t = f"true {CLASS_LABELS[names[y[i]]]} / pred {CLASS_LABELS[names[pred[i]]]} ({probs[i].max():.2f})"
            axes[row, 0].set_title(t, fontsize=8, loc="left")
            axes[row, 1].set_title("Grad-CAM", fontsize=8, loc="left")
            axes[row, 2].set_title(
                f"LIME top-{xcfg['lime_top_superpixels']}  IoU={agree:.2f}",
                fontsize=8,
                loc="left",
            )
            for a in axes[row]:
                a.set_xticks([])
                a.set_yticks([])
                a.grid(False)
        fig.savefig(out_dir / "gradcam_vs_lime.png")
        pd.DataFrame(lime_rows).to_csv(out_dir / "lime_agreement.csv", index=False)

    def average(series):
        return float(series.mean()) if series.count() else None

    summary = {
        "blank_maps": int(focus.blank.sum()),
        "brightness_cosine": average(focus.brightness_cosine),
        "randomized_cosine": average(focus.randomized_cosine),
        "valid_brightness_pairs": int(focus.brightness_cosine.count()),
        "valid_randomized_pairs": int(focus.randomized_cosine.count()),
        "background": average(focus.background),
        "border_ratio": average(focus.border_ratio),
        "n_test_images": int(len(x)),
        "mean_leaf_focus_ratio": average(focus.ratio),
        "mean_energy_on_leaf": average(focus.energy_on_leaf),
        "mean_leaf_area": float(focus.leaf_area.mean()),
        "share_images_ratio_gt_1": average(focus.ratio.dropna() > 1),
        "deletion_mean_drop_gradcam": average(focus.drop_gradcam),
        "deletion_mean_drop_random": average(focus.drop_random),
        "deletion_flip_rate_gradcam": average(
            pd.Series(dele["flip_gradcam"])[~focus.blank]
        ),
        "deletion_flip_rate_random": average(
            pd.Series(dele["flip_random"])[~focus.blank]
        ),
        "leaf_focus_correct": (
            average(focus.loc[focus.correct, "ratio"])
            if True in by_correct.index
            else None
        ),
        "leaf_focus_wrong": (
            average(focus.loc[~focus.correct, "ratio"])
            if False in by_correct.index
            else None
        ),
        "lime_mean_iou": (
            float(np.mean([r["iou_gradcam_lime"] for r in lime_rows]))
            if lime_rows
            else None
        ),
        "gradcam_layer": gc.layer_name,
    }
    save_json(summary, out_dir / "xai_summary.json")
    return {
        "summary": summary,
        "by_class": by_class,
        "by_correct": by_correct,
        "lime": pd.DataFrame(lime_rows),
    }


def _gradcam_grid(plt, x, y, pred, probs, cams, picks, names, overlay, out_path):
    rows = (len(picks) + 1) // 2
    fig, axes = plt.subplots(rows, 6, figsize=(13, 2.45 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (i, kind) in enumerate(picks):
        a, b, c = axes[k // 2, 3 * (k % 2) : 3 * (k % 2) + 3]
        a.imshow(x[i])
        a.set_title(f"#{i} true {names[y[i]]}")
        b.imshow(cams[i], cmap="jet", vmin=0, vmax=1)
        b.set_title(kind)
        c.imshow(overlay(x[i], cams[i]))
        c.set_title(f"{names[pred[i]]} {probs[i].max():.2%}")
    fig.tight_layout()
    fig.savefig(out_path)
    return fig


def write_final_metrics(final_run, efficiency, xai_summary, repo_reports_dir) -> dict:
    out = {
        "mode": final_run["mode"],
        "model": final_run["run"],
        "backbone": final_run["backbone"],
        "weighted": final_run["weighted"],
        "seed": final_run["seed"],
        "val_macro_f1": final_run["val"]["macro_f1"],
        "test": final_run["test"],
        "efficiency": efficiency,
        "xai": xai_summary,
    }
    save_json(out, Path(repo_reports_dir) / "final_metrics.json")
    return out
