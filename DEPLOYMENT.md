# Deployment

The app is one Docker container (React app + FastAPI + ONNX Runtime + Tesseract). It runs free on a
**Hugging Face Docker Space** (2 vCPU, 16 GB RAM). The models live in a separate **Hugging Face model
repository**, and the container downloads them at build time.

```
GitHub repo ──(GitHub Action on push)──> Hugging Face Space (Docker) ──(build)──> downloads models from
                                                                               HF model repo
Optional: React app on Vercel ──calls──> the Space's API
```

## 1. Models → Hugging Face model repo

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login                                   # token with write access
huggingface-cli repo create docrestore-models --type model
huggingface-cli upload YOUR-USERNAME/docrestore-models models/ . --include "*.onnx" "README.md"
```

## 2. Code → GitHub

```bash
git init && git add . && git commit -m "DocRestore"
gh repo create docrestore --public --source . --push     # or create the repo on github.com and push
```

CI (`.github/workflows/ci.yml`) runs the tests, builds the web app and smoke-tests the Docker image.

## 3. App → Hugging Face Space

1. On huggingface.co: **New Space**, name `docrestore`, SDK **Docker**, hardware **CPU basic (free)**.
2. In the Space **Settings → Variables and secrets**, add the variable `MODELS_REPO = YOUR-USERNAME/docrestore-models`.
3. In the GitHub repo **Settings → Secrets and variables → Actions**:
   * secret `HF_TOKEN`: a Hugging Face token with write access
   * variable `HF_SPACE` = `YOUR-USERNAME/docrestore`
4. Push to `main` (or run the *Deploy to Hugging Face Spaces* workflow by hand). The Space builds and
   is live at `https://YOUR-USERNAME-docrestore.hf.space`.

Free Spaces sleep after 48 h without visitors and take about 30 s to wake up.

## 4. (Optional) Web app on Vercel

Only needed if you want the frontend on its own domain; the Space already serves it.

1. Import the GitHub repo in Vercel, set **Root Directory** to `frontend` (framework: Vite).
2. Environment variables: `VITE_API_URL = https://YOUR-USERNAME-docrestore.hf.space` and
   `VITE_REPO_URL = https://github.com/Aditya692005/DocRestore`.
3. In the Space, add the variable `CORS_ORIGINS = https://your-app.vercel.app`.

## Configuration

| Variable | Default | |
|---|---|---|
| `MODELS_REPO` | – | HF model repo to download ONNX models from (build time) |
| `MODELS_DIR` | `/app/models` | where the API looks for `*.onnx` |
| `MAX_UPLOAD_MB` | 15 | upload size limit |
| `MAX_SIDE` | 2400 | larger images are processed downscaled |
| `MAX_PDF_PAGES` | 10 | PDF page limit |
| `ORT_THREADS` | 0 (auto) | onnxruntime threads |
| `CORS_ORIGINS` | `http://localhost:5173` | comma-separated origins for a separately hosted frontend |
