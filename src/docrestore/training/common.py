"""Shared training utilities."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def make_ds(x: np.ndarray, y: np.ndarray, batch: int, shuffle: bool) -> tf.data.Dataset:
    """uint8 patch arrays -> batched float [0, 1] dataset. Conversion happens per batch to save RAM."""
    ds = tf.data.Dataset.from_tensor_slices((x[..., None], y[..., None]))
    if shuffle:
        ds = ds.shuffle(5000, reshuffle_each_iteration=True)
    ds = ds.map(lambda a, b: (tf.cast(a, tf.float32) / 255.0, tf.cast(b, tf.float32) / 255.0),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)


def ssim_metric(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)


CUSTOM_OBJECTS = {"psnr": psnr_metric, "ssim": ssim_metric, "psnr_metric": psnr_metric, "ssim_metric": ssim_metric}


def predict_patches(model, x_u8: np.ndarray, batch: int = 64) -> np.ndarray:
    """uint8 (N, 128, 128) -> float [0, 1] (N, 128, 128) predictions."""
    out = model.predict(x_u8[..., None].astype(np.float32) / 255, batch_size=batch, verbose=0)
    return out[..., 0]
