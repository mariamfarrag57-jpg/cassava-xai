"""Imbalance-aware evaluation (Section 4.5): macro F1, per-class P/R/F1, confusion matrix."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def evaluate_predictions(y_true, y_pred, class_names) -> dict:
    k = len(class_names)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(k)), zero_division=0
    )
    return {
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, average="macro", labels=list(range(k)), zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                labels=list(range(k)),
                zero_division=0,
            )
        ),
        "per_class": {
            name: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(k))
        ).tolist(),
    }


def predict_proba(model, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    ds = (
        tf.data.Dataset.from_tensor_slices(images)
        .batch(batch_size)
        .map(lambda x: tf.cast(x, tf.float32))
    )
    return model.predict(ds, verbose=0)


class MacroF1EarlyStopping(tf.keras.callbacks.Callback):
    """Computes validation macro F1 each epoch, keeps the best weights,
    stops after ``patience`` epochs without improvement and restores the best
    weights at the end (early stopping on val macro F1, Section 4.3)."""

    def __init__(self, val_images, val_labels, patience: int = 5, batch_size: int = 64):
        super().__init__()
        self.val_images = val_images
        self.val_labels = val_labels
        self.patience = patience
        self.batch_size = batch_size
        self.best = -np.inf
        self.best_epoch = -1
        self.best_weights = None
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        probs = predict_proba(self.model, self.val_images, self.batch_size)
        f1 = f1_score(
            self.val_labels,
            probs.argmax(1),
            average="macro",
            labels=range(self.model.output_shape[-1]),
            zero_division=0,
        )
        logs["val_macro_f1"] = float(f1)
        if f1 > self.best:
            self.best, self.best_epoch, self.wait = float(f1), epoch, 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def report(y, probs, names):
    from sklearn.metrics import roc_auc_score

    result = evaluate_predictions(y, probs.argmax(1), names)
    if len(np.unique(y)) == len(names):
        result["macro_auc_ovr"] = float(roc_auc_score(y, probs, multi_class="ovr"))
    return result
