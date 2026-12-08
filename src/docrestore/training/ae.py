"""Train the U-Net denoising autoencoder (or the plain autoencoder for the ablation).

Loss = L1 (sharper text than MSE, which blurs where it is unsure).
Resumable: re-running continues an interrupted run, and skips a finished one.
"""
from __future__ import annotations

import pandas as pd
import tensorflow as tf

from ..config import Config
from ..data.dataset import load_patches
from ..models import build_unet
from .common import CUSTOM_OBJECTS, make_ds, psnr_metric, ssim_metric


def train_autoencoder(cfg: Config, skips: bool = True, epochs: int | None = None):
    name = "unet_ae" if skips else "plain_ae"
    path, log = cfg.path("models", f"{name}.keras"), cfg.path("logs", f"{name}_history.csv")
    marker = path.with_suffix(".done")
    epochs = epochs or cfg.ae.epochs
    done = len(pd.read_csv(log)) if log.exists() else 0

    if path.exists() and (marker.exists() or done >= epochs):
        print(f"[skip] {name} already trained ({done} epochs). Loading {path}")
        return tf.keras.models.load_model(path, compile=False)

    if cfg.ae.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        x_tr, y_tr, x_va, y_va = load_patches(cfg)
        train_ds = make_ds(x_tr, y_tr, cfg.ae.batch, shuffle=True)
        val_ds = make_ds(x_va, y_va, cfg.ae.batch, shuffle=False)

        if path.exists() and done > 0:
            print(f"Resuming {name} from epoch {done + 1}/{epochs}")
            model = tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS)
            best = float(pd.read_csv(log)["val_loss"].min())
        else:
            print(f"Training {name} from scratch")
            done, best = 0, None
            model = build_unet(cfg.ae.base_filters, skips=skips, name=name)
            model.compile(optimizer=tf.keras.optimizers.Adam(cfg.ae.lr), loss="mae",
                          metrics=[psnr_metric, ssim_metric])

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                               initial_value_threshold=best, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
            tf.keras.callbacks.CSVLogger(str(log), append=done > 0),
        ]
        model.fit(train_ds, validation_data=val_ds, epochs=epochs, initial_epoch=done, callbacks=callbacks)
        marker.touch()
    finally:
        tf.keras.mixed_precision.set_global_policy("float32")
    return tf.keras.models.load_model(path, compile=False)
