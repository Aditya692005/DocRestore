"""DocRestore REST API.

    GET  /api/health          status, loaded methods, whether OCR is available
    GET  /api/methods         restoration methods (neural models + classical baselines)
    GET  /api/samples         example damaged pages;  GET /api/samples/{name} serves one
    POST /api/restore         image -> restored image (PNG, base64) + OCR text before/after
    POST /api/restore-pdf     PDF -> restored, searchable PDF

The built React app (frontend/dist) is served from / when present, so one container
serves both the API and the web app.
"""
from __future__ import annotations

import base64
import logging
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from docrestore import __version__, metrics, ocr
from docrestore.inference import to_gray

from . import settings
from .registry import Method, load_methods

log = logging.getLogger("docrestore")
METHODS: dict[str, Method] = {}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    METHODS.update(load_methods(settings.MODELS_DIR, settings.THREADS))
    log.warning("Loaded methods: %s", ", ".join(METHODS))
    yield


app = FastAPI(title="DocRestore API", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------- helpers
async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > settings.MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"File too large (limit {settings.MAX_UPLOAD_MB:.0f} MB)")
    if not data:
        raise HTTPException(400, "Empty file")
    return data


def _decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(415, "Could not read the image. Supported: PNG, JPEG, BMP, TIFF, WebP")
    if img.ndim == 3:   # OpenCV decodes colour as BGR(A); to_gray expects RGB(A)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    if img.dtype != np.uint8:   # 16-bit scans
        img = (img / 257).astype(np.uint8)
    return to_gray(img)


def _limit_size(page: np.ndarray) -> np.ndarray:
    h, w = page.shape
    if max(h, w) <= settings.MAX_SIDE:
        return page
    s = settings.MAX_SIDE / max(h, w)
    return cv2.resize(page, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode()


def _method(mid: str) -> Method:
    if mid not in METHODS:
        raise HTTPException(404, f"Unknown method '{mid}'. Available: {', '.join(METHODS)}")
    return METHODS[mid]


# --------------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__, "ocr": ocr.available(), "methods": list(METHODS)}


@app.get("/api/methods")
def methods():
    return [m.info() for m in METHODS.values()]


@app.get("/api/samples")
def samples():
    if not settings.SAMPLES_DIR.exists():
        return []
    return [{"name": p.name, "url": f"/api/samples/{p.name}"}
            for p in sorted(settings.SAMPLES_DIR.iterdir()) if p.suffix.lower() in IMAGE_TYPES]


@app.get("/api/samples/{name}")
def sample(name: str):
    path = (settings.SAMPLES_DIR / name).resolve()
    if path.parent != settings.SAMPLES_DIR.resolve() or not path.is_file():
        raise HTTPException(404, "Sample not found")
    return FileResponse(path)


@app.post("/api/restore")
async def restore(file: UploadFile = File(...), method: str = Form("unet-ae"),
                  auto_scale: bool = Form(False), run_ocr: bool = Form(True)):
    m = _method(method)
    data = await _read_upload(file)
    # CPU-heavy work runs in a worker thread so the server keeps answering other requests
    return await run_in_threadpool(_restore_sync, m, data, auto_scale, run_ocr)


def _restore_sync(m: Method, data: bytes, auto_scale: bool, run_ocr: bool) -> dict:
    page = _limit_size(_decode_image(data))
    t0 = time.perf_counter()
    restored = m.restorer.restore(page, auto_scale=auto_scale)
    seconds = time.perf_counter() - t0

    result = {
        "method": m.info(),
        "width": int(page.shape[1]),
        "height": int(page.shape[0]),
        "seconds": round(seconds, 3),
        "original": _png_b64(page),
        "restored": _png_b64(restored),
        "sharpness": {"original": metrics.sharpness(page), "restored": metrics.sharpness(restored)},
        "ocr": None,
    }
    if run_ocr and ocr.available():
        t1 = time.perf_counter()
        before, after = ocr.ocr(page), ocr.ocr(restored)
        result["ocr"] = {
            "before": before,
            "after": after,
            "words_before": len(before.split()),
            "words_after": len(after.split()),
            "seconds": round(time.perf_counter() - t1, 3),
        }
    return result


@app.post("/api/restore-pdf")
async def restore_pdf_endpoint(file: UploadFile = File(...), method: str = Form("unet-ae"),
                               auto_scale: bool = Form(False)):
    from docrestore.pdf import restore_pdf

    if not ocr.available():
        raise HTTPException(503, "Tesseract OCR is not installed on the server")
    m = _method(method)
    data = await _read_upload(file)
    try:
        pdf, _ = await run_in_threadpool(
            restore_pdf, data, lambda p: m.restorer.restore(_limit_size(p), auto_scale=auto_scale),
            max_pages=settings.MAX_PDF_PAGES)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:   # PyMuPDF raises RuntimeError subclasses for broken files
        raise HTTPException(415, f"Could not read the PDF: {e}")
    name = (file.filename or "document").rsplit(".", 1)[0] + "_restored.pdf"
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{name}"'})


# --------------------------------------------------------------------------- web app
if settings.FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=settings.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/") or path == "api":
            raise HTTPException(404, "Not found")
        f = (settings.FRONTEND_DIST / path).resolve()
        if path and f.is_file() and settings.FRONTEND_DIST.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(settings.FRONTEND_DIST / "index.html")
