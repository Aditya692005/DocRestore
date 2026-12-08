"""Fine-tune a trained model on real (dirty, clean) image pairs.

Used with Kaggle's 'Denoising Dirty Documents' (train/ + train_cleaned/), but works with any
two folders of images that share file names. Random 128x128 crops are drawn from the pairs
each step, and a small learning rate keeps what the model learned on synthetic data.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from .. import PATCH
from .common import make_ds


def load_pairs(dirty_dir: str | Path, clean_dir: str | Path, names: list[str]):
    pairs = []
    for n in names:
        d = cv2.imread(str(Path(dirty_dir, n)), cv2.IMREAD_GRAYSCALE)
        c = cv2.imread(str(Path(clean_dir, n)), cv2.IMREAD_GRAYSCALE)
        if d is not None and c is not None and d.shape == c.shape:
            pairs.append((d, c))
    return pairs


def random_crops(pairs, n: int, rng: np.random.Generator):
    xs, ys = np.empty((n, PATCH, PATCH), np.uint8), np.empty((n, PATCH, PATCH), np.uint8)
    for i in range(n):
        d, c = pairs[rng.integers(len(pairs))]
        y0, x0 = rng.integers(0, d.shape[0] - PATCH + 1), rng.integers(0, d.shape[1] - PATCH + 1)
        xs[i], ys[i] = d[y0:y0 + PATCH, x0:x0 + PATCH], c[y0:y0 + PATCH, x0:x0 + PATCH]
        if rng.random() < 0.5:   # flips keep text statistics close enough and add variety
            xs[i], ys[i] = xs[i][:, ::-1], ys[i][:, ::-1]
    return xs, ys


def finetune(model_path: str | Path, out_path: str | Path, dirty_dir: str | Path, clean_dir: str | Path,
             train_names: list[str], val_names: list[str], epochs: int = 20, lr: float = 1e-4,
             crops_per_epoch: int = 4000, batch: int = 32, seed: int = 0,
             synthetic: tuple[np.ndarray, np.ndarray] | None = None, mix: float = 0.0):
    """Fine-tune on real pairs. With `synthetic` (x, y patch arrays) and mix > 0, that fraction of every
    epoch's crops comes from the synthetic training set, so the model keeps what it learned there.
    Validation uses only real images, so the saved checkpoint is the one that is best on real data."""
    rng = np.random.default_rng(seed)
    train_pairs = load_pairs(dirty_dir, clean_dir, train_names)
    val_pairs = load_pairs(dirty_dir, clean_dir, val_names)
    print(f"Fine-tuning on {len(train_pairs)} real images, validating on {len(val_pairs)}"
          + (f", {mix:.0%} synthetic crops mixed in" if synthetic is not None and mix > 0 else ""))
    xv, yv = random_crops(val_pairs, 1000, rng)
    val_ds = make_ds(xv, yv, batch, shuffle=False)

    model = tf.keras.models.load_model(str(model_path), compile=False)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mae")
    n_syn = int(crops_per_epoch * mix) if synthetic is not None else 0
    best = float("inf")
    for epoch in range(epochs):
        xt, yt = random_crops(train_pairs, crops_per_epoch - n_syn, rng)
        if n_syn:
            idx = rng.choice(len(synthetic[0]), n_syn, replace=False)
            xt, yt = np.concatenate([xt, synthetic[0][idx]]), np.concatenate([yt, synthetic[1][idx]])
        hist = model.fit(make_ds(xt, yt, batch, shuffle=True), validation_data=val_ds, epochs=1, verbose=0)
        val = hist.history["val_loss"][0]
        print(f"Epoch {epoch + 1}/{epochs}  train L1 {hist.history['loss'][0]:.4f}  val L1 {val:.4f}")
        if val < best:
            best = val
            model.save(str(out_path))
    print(f"Best val L1 {best:.4f}. Saved {out_path}")
    return tf.keras.models.load_model(str(out_path), compile=False)
