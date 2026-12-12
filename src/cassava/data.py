"""Training input and class weighting. Source checks live in audit.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


def make_split(
    labels: np.ndarray, val_frac: float, test_frac: float, seed: int
) -> dict:
    """Stratified train / val / test split of indices (70 / 15 / 15 by default)."""
    idx = np.arange(len(labels))
    trainval, test = train_test_split(
        idx, test_size=test_frac, stratify=labels, random_state=seed
    )
    rel_val = val_frac / (1.0 - test_frac)
    train, val = train_test_split(
        trainval, test_size=rel_val, stratify=labels[trainval], random_state=seed
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def class_counts(labels: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(labels, minlength=n_classes)


def compute_class_weights(labels: np.ndarray, n_classes: int) -> dict:
    """w_c = N / (K * n_c)  (Section 4.4 of the proposal)."""
    counts = class_counts(labels, n_classes)
    if len(counts) != n_classes or min(counts) == 0:
        raise ValueError("Incomplete training labels")
    n, k = len(labels), n_classes
    return {c: float(n / (k * counts[c])) for c in range(n_classes)}


# --------------------------------------------------------------------------
# tf.data pipelines
# --------------------------------------------------------------------------
def build_augmenter(acfg: dict) -> tf.keras.Sequential:
    layers = []
    if acfg.get("flip"):
        layers.append(tf.keras.layers.RandomFlip("horizontal_and_vertical"))
    if acfg.get("rotation"):
        layers.append(
            tf.keras.layers.RandomRotation(acfg["rotation"], fill_mode="reflect")
        )
    if acfg.get("zoom"):
        layers.append(
            tf.keras.layers.RandomZoom((-acfg["zoom"], 0.0), fill_mode="reflect")
        )
    if acfg.get("brightness"):
        layers.append(
            tf.keras.layers.RandomBrightness(acfg["brightness"], value_range=(0, 255))
        )
    if acfg.get("contrast"):
        layers.append(tf.keras.layers.RandomContrast(acfg["contrast"]))
    return tf.keras.Sequential(layers, name="augment")


def make_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    training: bool,
    augmenter: tf.keras.Sequential | None = None,
    seed: int = 0,
) -> tf.data.Dataset:
    """Images stay in [0, 255]; each backbone applies its own ImageNet preprocessing."""
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(
        lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE
    )
    if training and augmenter is not None:
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=1,  # Serialize stateful augmentation RNG updates.
        )
    return ds.prefetch(tf.data.AUTOTUNE)
