# One container serves the React web app and the FastAPI backend.
# Inference uses ONNX Runtime, so TensorFlow is not installed (much smaller image).
#
#   docker build -t docrestore .
#   docker run -p 7860:7860 docrestore      ->  http://localhost:7860

# ---------- stage 1: build the web app ----------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_REPO_URL="https://github.com/Aditya692005/DocRestore"
ENV VITE_REPO_URL=$VITE_REPO_URL
RUN npm run build

# ---------- stage 2: API + static files ----------
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir ".[api]"

COPY backend/ backend/
COPY --from=web /web/dist frontend/dist

# Models: local models/*.onnx are copied if present; otherwise they are downloaded from the
# Hugging Face model repo given in MODELS_REPO (on Spaces, set it as a Space variable).
COPY models/ models/
ARG MODELS_REPO=""
RUN if [ -n "$MODELS_REPO" ]; then docrestore download-models "$MODELS_REPO" --dest models; fi \
 && chown -R app:app models

ENV PORT=7860 \
    MODELS_DIR=/app/models \
    SAMPLES_DIR=/app/backend/samples \
    FRONTEND_DIST=/app/frontend/dist \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')"
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
