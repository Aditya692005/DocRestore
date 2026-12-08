"""Runtime settings, read from environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", ROOT / "backend" / "samples"))
FRONTEND_DIST = Path(os.environ.get("FRONTEND_DIST", ROOT / "frontend" / "dist"))

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 15))
MAX_SIDE = int(os.environ.get("MAX_SIDE", 2400))        # larger images are processed downscaled
MAX_PDF_PAGES = int(os.environ.get("MAX_PDF_PAGES", 10))
THREADS = int(os.environ.get("ORT_THREADS", 0))         # 0 = onnxruntime default
# Comma-separated origins allowed to call the API from a browser (e.g. a Vercel frontend)
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
