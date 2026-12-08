"""pix2pix-style GAN fine-tuning of the U-Net.

Generator: the U-Net, initialised from the trained autoencoder.
Discriminator: PatchGAN on (damaged, candidate) pairs.
Losses:
    D: BCE(real pairs -> 1) + BCE(restored pairs -> 0)
    G: BCE(D(restored) -> 1) + l1_weight * L1(restored, clean)

Diagnostics logged every epoch, because GAN losses do not fall like a normal loss:
    d_loss ~ 0.69 (= ln 2) for the whole run means the discriminator is at chance level,
    i.e. it is not giving the generator any useful signal. d_real_acc / d_fake_acc show
    how often the discriminator is right on real and restored patches.

Weights are saved after every epoch, so an interrupted run resumes automatically.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import tensorflow as tf

from ..config import Config
from ..data.dataset import load_patches
from ..metrics import dataset_psnr
from ..models import build_discriminator, build_unet
from .common import make_ds, predict_patches


def train_gan(cfg: Config, init_from: str | None = None):
    g = cfg.gan
    gen_path = cfg.path("models", "gan_generator.keras")
    gen_w, disc_w = cfg.path("models", "gan_gen_latest.weights.h5"), cfg.path("models", "gan_disc_latest.weights.h5")
    log = cfg.path("logs", "gan_history.csv")
    done = len(pd.read_csv(log)) if log.exists() else 0

    if gen_path.exists() and done >= g.epochs:
        print(f"[skip] GAN already trained ({done} epochs). Loading {gen_path}")
        return tf.keras.models.load_model(gen_path, compile=False)

    tf.keras.mixed_precision.set_global_policy("float32")
    x_tr, y_tr, x_va, y_va = load_patches(cfg)
    batches = iter(make_ds(x_tr, y_tr, g.batch, shuffle=True).repeat())
    x_mon, y_mon = x_va[:1024], y_va[:1024]

    gen, disc = build_unet(cfg.ae.base_filters, name="gan_generator"), build_discriminator()
    if done > 0 and gen_w.exists() and disc_w.exists():
        gen.load_weights(gen_w)
        disc.load_weights(disc_w)
        print(f"Resuming GAN from epoch {done + 1}/{g.epochs}")
        warmup = 0
    else:
        done = 0
        log.unlink(missing_ok=True)
        init = init_from or cfg.path("models", "unet_ae.keras")
        gen.set_weights(tf.keras.models.load_model(init, compile=False).get_weights())
        print(f"Starting GAN (generator initialised from {init})")
        warmup = g.d_warmup_steps

    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    g_opt = tf.keras.optimizers.Adam(g.g_lr, beta_1=0.5)
    d_opt = tf.keras.optimizers.Adam(g.d_lr, beta_1=0.5)
    l1_weight = tf.constant(g.l1_weight, tf.float32)

    @tf.function
    def d_step(x, y):
        fake = gen(x, training=False)
        with tf.GradientTape() as tape:
            d_real, d_fake = disc([x, y], training=True), disc([x, fake], training=True)
            d_loss = 0.5 * (bce(tf.ones_like(d_real), d_real) + bce(tf.zeros_like(d_fake), d_fake))
        d_opt.apply_gradients(zip(tape.gradient(d_loss, disc.trainable_variables), disc.trainable_variables))
        return d_loss

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
            fake = gen(x, training=True)
            d_real, d_fake = disc([x, y], training=True), disc([x, fake], training=True)
            g_adv = bce(tf.ones_like(d_fake), d_fake)
            g_l1 = tf.reduce_mean(tf.abs(y - fake))
            g_loss = g_adv + l1_weight * g_l1
            d_loss = 0.5 * (bce(tf.ones_like(d_real), d_real) + bce(tf.zeros_like(d_fake), d_fake))
        g_opt.apply_gradients(zip(g_tape.gradient(g_loss, gen.trainable_variables), gen.trainable_variables))
        d_opt.apply_gradients(zip(d_tape.gradient(d_loss, disc.trainable_variables), disc.trainable_variables))
        real_acc = tf.reduce_mean(tf.cast(d_real > 0, tf.float32))
        fake_acc = tf.reduce_mean(tf.cast(d_fake < 0, tf.float32))
        return tf.stack([g_adv, g_l1, d_loss, real_acc, fake_acc])

    if warmup:
        print(f"Discriminator warm-up: {warmup} steps")
        for step in range(warmup):
            d_loss = d_step(*next(batches))
        print(f"  d_loss after warm-up: {float(d_loss):.3f}")

    for epoch in range(done, g.epochs):
        t0, acc = time.time(), tf.zeros(5)
        for step in range(g.steps_per_epoch):
            acc += train_step(*next(batches))
        g_adv, g_l1, d_loss, real_acc, fake_acc = (acc / g.steps_per_epoch).numpy()
        val_psnr = dataset_psnr(predict_patches(gen, x_mon), y_mon.astype(np.float32) / 255)
        gen.save_weights(gen_w)
        disc.save_weights(disc_w)
        row = dict(epoch=epoch, g_adv=g_adv, g_l1=g_l1, d_loss=d_loss,
                   d_real_acc=real_acc, d_fake_acc=fake_acc, val_psnr=val_psnr)
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(f"Epoch {epoch + 1}/{g.epochs}  G_adv {g_adv:.3f}  G_L1 {g_l1:.4f}  D {d_loss:.3f}  "
              f"D acc real/fake {real_acc:.2f}/{fake_acc:.2f}  val PSNR {val_psnr:.2f}  ({time.time() - t0:.0f}s)")

    gen.save(gen_path)
    print("Saved", gen_path)
    return gen
