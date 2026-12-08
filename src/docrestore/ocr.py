"""Thin wrapper around Tesseract OCR."""
from __future__ import annotations

import os
import shutil
from functools import lru_cache

import numpy as np

_WINDOWS_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]


@lru_cache(maxsize=1)
def _configure() -> bool:
    """Point pytesseract at the tesseract binary. Returns False if it is not installed."""
    import pytesseract

    cmd = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not cmd:
        cmd = next((p for p in _WINDOWS_PATHS if os.path.exists(p)), None)
    if not cmd:
        return False
    pytesseract.pytesseract.tesseract_cmd = cmd
    return True


def available() -> bool:
    try:
        return _configure()
    except ImportError:
        return False


def ocr(img: np.ndarray) -> str:
    """Plain text read from a uint8 grayscale image."""
    import pytesseract

    if not _configure():
        raise RuntimeError("Tesseract is not installed (or set TESSERACT_CMD)")
    return pytesseract.image_to_string(img)


def ocr_pdf_page(img: np.ndarray) -> bytes:
    """A one-page PDF: the image with an invisible, selectable text layer on top."""
    import pytesseract

    if not _configure():
        raise RuntimeError("Tesseract is not installed (or set TESSERACT_CMD)")
    return pytesseract.image_to_pdf_or_hocr(img, extension="pdf")
