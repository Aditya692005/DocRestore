# DocRestore

**Restore stained, faded, folded and noisy document scans with deep learning, and turn them into searchable text.**

A U-Net denoising autoencoder and a pix2pix GAN, trained on 37K synthetic damaged/clean page patches,
evaluated on held-out synthetic pages **and on real historical documents (H-DIBCO)**, and served as a
full-stack web app (React + FastAPI + ONNX Runtime) that also turns damaged PDFs into searchable PDFs.

<!-- Replace with your links after deploying (see DEPLOYMENT.md) -->
**[Live demo](https://huggingface.co/spaces/YOUR-USERNAME/docrestore)** ·
**[Models on Hugging Face](https://huggingface.co/YOUR-USERNAME/docrestore-models)** ·
[Training notebook](notebooks/train_colab.ipynb) ·
[API docs](https://YOUR-USERNAME-docrestore.hf.space/docs)

![Damaged pages and the simulated damage types](docs/images/damage_samples.png)

## Results

### Synthetic test set: 50 pages never seen in training

| Method | PSNR (dB) | SSIM | OCR character accuracy |
|---|---:|---:|---:|
| Damaged input | 10.26 | 0.535 | 52.4% |
| **U-Net autoencoder** | **29.51** | **0.987** | **97.7%** |
| GAN (pix2pix) | 29.20 | 0.986 | 97.6% |
| Clean page (upper bound) | – | – | 99.8% |

OCR accuracy (Tesseract, 1 − character error rate) improved on **100% of test pages**.

### Real historical documents: H-DIBCO 2016 + 2018 (20 images)

Standard document-binarization benchmark. The neural outputs are thresholded with Otsu so all methods
are scored the same way.

| Method | F-measure ↑ | Pseudo-F ↑ | PSNR ↑ | DRD ↓ |
|---|---:|---:|---:|---:|
| Otsu (global threshold) | 69.02 | 71.73 | 13.76 | 32.49 |
| Sauvola (local threshold) | 75.30 | 79.74 | 15.43 | 11.10 |

The metric code is checked against published scores: for Otsu it gives F-measure 86.59 / PSNR 17.79 /
DRD 5.59 on H-DIBCO 2016, against the published 86.61 / 17.80 / 5.56. Pseudo-F uses the common
skeleton-based approximation of the official tool.

## Findings

* **The GAN did not beat the plain autoencoder.** The GAN started from the trained autoencoder, and adversarial
  fine-tuning did not improve any metric. Its discriminator loss stayed at ≈0.69 (= ln 2) for all 15 epochs:
  the discriminator was at chance, so the adversarial term gave the generator no signal next to the 100× L1
  term. Document text is nearly binary, so a pixel loss alone already gives sharp strokes.
  `configs/gan_balanced.yaml` tests the fix (lower L1 weight, discriminator warm-up), and the training loop now
  logs discriminator accuracy so this failure is visible.
* **Overlapping tiles remove seams.** Restoring 128×128 tiles side by side leaves visible grid lines.
  50%-overlap windows blended with a 2-D Hann window remove them at about 4× the compute.
* **A metric bug in the first version:** averaging per-patch PSNR gave "∞ dB" for the damaged input,
  because a few blank patches came out unchanged. PSNR is now computed from the mean squared error over all
  patches (`metrics.dataset_psnr`), and per-image PSNR is capped.
* **Synthetic → real gap.** The model has only seen synthetic damage on printed text. The DIBCO benchmark
  (handwriting, real ink degradation) measures how far that carries, and the Kaggle fine-tuning
  experiment measures how much a small set of real pairs helps.

## Architecture

```mermaid
flowchart LR
    subgraph Training ["Training (Colab GPU, TensorFlow)"]
        A[Render pages<br/>random fonts + Gutenberg text] --> B[Damage simulator<br/>9 damage types]
        B --> C[37K aligned<br/>128×128 patch pairs]
        C --> D[U-Net autoencoder<br/>L1 loss]
        D --> E[pix2pix GAN<br/>PatchGAN discriminator]
        D & E --> F[Export to ONNX<br/>+ int8 quantization]
    end
    subgraph Serving ["Serving (Docker, CPU)"]
        F --> G[FastAPI + ONNX Runtime<br/>overlapping-tile inference]
        G --> H[Tesseract OCR<br/>searchable PDF]
        I[React + Tailwind web app] <--> G
    end
```

* **Data**: 500 synthetic 768×1024 pages, split **by page** into 400 train / 50 val / 50 test, so no part of
  a test page is seen in training. Damage: stains, folds, tears, bleed-through, fading, aging, blur, noise,
  JPEG. At most two damages that affect every letter are applied per page, so pages stay humanly readable.
* **Model**: 4-level U-Net (7.8M parameters), Conv-BN-ReLU blocks, sigmoid output, L1 loss, mixed precision.
* **GAN**: generator = U-Net initialised from the autoencoder; PatchGAN discriminator that outputs 16×16
  real/fake logits per 128×128 input (each covering a ~46 px region); BCE + λ·L1.
* **Serving**: models are exported to ONNX (max difference from Keras 1.2e-7), so the API image contains no
  TensorFlow. A quantized int8 copy is 3× smaller (31 → 10 MB).

## Quick start

### Run the app with Docker

```bash
docker build -t docrestore --build-arg MODELS_REPO=YOUR-USERNAME/docrestore-models .
docker run -p 7860:7860 docrestore
# open http://localhost:7860
```

Without models the app still runs, with the classical methods only.

### Local development

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e ".[api,dev]"                            # add ,train for TensorFlow training code
docrestore download-models YOUR-USERNAME/docrestore-models

uvicorn backend.app.main:app --reload                  # API on :8000, docs at /docs
cd frontend && npm install && npm run dev              # web app on :5173 (proxies /api to :8000)
pytest                                                 # tests
```

Tesseract must be installed for OCR (`apt install tesseract-ocr`, or the UB-Mannheim installer on Windows).

### Command line

```bash
docrestore restore damaged.jpg restored.png --model models/unet_ae.onnx --auto-scale
docrestore evaluate --suite dibco --models models/unet_ae.onnx models/gan_generator.onnx
docrestore evaluate --suite synthetic --baselines --models models/*.onnx
```

### Training

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) on Colab with a T4 GPU. It runs
`docrestore data → train-ae → train-gan → export → evaluate`, and saves everything to Google Drive so an
interrupted run resumes where it stopped. Experiments are YAML configs in [`configs/`](configs/).

## API

| Endpoint | |
|---|---|
| `GET /api/health` | status, loaded methods, OCR availability |
| `GET /api/methods` | neural models and classical baselines |
| `POST /api/restore` | `file` (image), `method`, `auto_scale`, `run_ocr` → restored PNG (base64), OCR text before/after, timings |
| `POST /api/restore-pdf` | `file` (PDF, ≤10 pages), `method` → restored **searchable** PDF |
| `GET /api/samples` | example damaged pages |

Interactive documentation: `/docs` (OpenAPI).

## Project structure

```
src/docrestore/
  data/render.py, degrade.py, dataset.py   page rendering, 9 damage types, patch dataset
  models/unet.py, discriminator.py         U-Net and PatchGAN (Keras)
  training/ae.py, gan.py, finetune.py      resumable training loops
  inference.py                             overlapping-tile restoration, ONNX / Keras backends, auto-scale
  baselines.py                             Otsu, Sauvola, adaptive threshold, background division
  metrics.py                               PSNR, SSIM, OCR accuracy, DIBCO F-measure / pseudo-F / DRD
  evaluate.py                              synthetic, isolated-damage, DIBCO, Kaggle and speed suites
  export.py, pdf.py, cli.py
backend/app/                               FastAPI service
frontend/                                  React + Vite + Tailwind web app
configs/                                   experiment configs (YAML)
notebooks/train_colab.ipynb                Colab training and evaluation
tests/                                     pytest suite (metrics, damage, inference, API, PDF)
```

## Limitations

* Grayscale only, trained on printed English text of 18–26 px height. Use auto-scale for other sizes.
* Text that is completely destroyed (e.g. torn off) cannot be recovered. The model fills torn areas with
  plausible paper, but it should not be trusted to invent missing words.
* Free CPU hosting restores a page in a few seconds. Batch processing would need a GPU.

## License

MIT
