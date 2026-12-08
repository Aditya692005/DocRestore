"""PatchGAN discriminator (pix2pix).

Looks at a (damaged, candidate) pair and outputs a 16x16 grid of real/fake logits, one
for each ~46x46 pixel region, so it judges local texture such as stroke edges.
"""
from tensorflow.keras import Model, layers

from .. import PATCH


def build_discriminator() -> Model:
    damaged = layers.Input((PATCH, PATCH, 1), name="damaged")
    candidate = layers.Input((PATCH, PATCH, 1), name="candidate")
    x = layers.Concatenate()([damaged, candidate])
    for i, f in enumerate([64, 128, 256]):          # 128 -> 64 -> 32 -> 16
        x = layers.Conv2D(f, 4, strides=2, padding="same", use_bias=i == 0)(x)
        if i > 0:
            x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)
    x = layers.Conv2D(256, 4, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.2)(x)
    out = layers.Conv2D(1, 4, padding="same")(x)    # 16x16 logits
    return Model([damaged, candidate], out, name="patchgan_discriminator")
