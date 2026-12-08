# Models

| File | What it is |
|---|---|
| `unet_ae.onnx` | U-Net denoising autoencoder |
| `gan_generator.onnx` | U-Net fine-tuned as a pix2pix GAN generator |
| `unet_ae_kaggle.onnx` | U-Net fine-tuned on real noisy scans (optional) |
| `*.int8.onnx` | dynamically quantized copies (~3x smaller), used in the speed benchmark |

Model files are not stored in git. They are hosted in a Hugging Face model repository and fetched with:

```bash
docrestore download-models <your-username>/docrestore-models
```

The API loads every `*.onnx` file in this folder (except `*.int8.onnx`).

To make the ONNX files from trained Keras models:

```bash
docrestore export path/to/unet_ae.keras models/unet_ae.onnx --quantize
docrestore export path/to/gan_generator.keras models/gan_generator.onnx --quantize
```
