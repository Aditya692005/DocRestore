"""U-Net denoising autoencoder (also used as the GAN generator).

    128 -> [32] -> 64 -> [64] -> 32 -> [128] -> 16 -> [256] -> 8 -> [512 bottleneck]
    128 <- [32] <- 64 <- [64] <- 32 <- [128] <- 16 <- [256] <- 8 <-----------'
    (each decoder level is concatenated with the matching encoder level)

Skip connections carry thin letter strokes straight to the decoder, so text stays sharp.
With skips=False this is a plain convolutional autoencoder (used for the ablation study).
"""
from tensorflow.keras import Model, layers

from .. import PATCH


def conv_block(x, filters: int):
    """Two (Conv 3x3 -> BatchNorm -> ReLU) layers."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return x


def build_unet(base: int = 32, skips: bool = True, name: str = "unet_ae", size: int | None = PATCH) -> Model:
    """size=None builds a fully convolutional model that accepts any multiple of 16."""
    inp = layers.Input((size, size, 1))
    x, saved = inp, []
    for i in range(4):
        x = conv_block(x, base * 2 ** i)
        saved.append(x)
        x = layers.MaxPooling2D()(x)
    x = conv_block(x, base * 16)
    for i in reversed(range(4)):
        x = layers.Conv2DTranspose(base * 2 ** i, 2, strides=2, padding="same")(x)
        if skips:
            x = layers.Concatenate()([x, saved[i]])
        x = conv_block(x, base * 2 ** i)
    out = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x)
    return Model(inp, out, name=name)
