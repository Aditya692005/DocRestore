"""PDF in -> restored, searchable PDF out."""
from __future__ import annotations

import io
from typing import Callable

import numpy as np

from . import ocr


def pdf_to_images(data: bytes, dpi: int = 200, max_pages: int = 20) -> list[np.ndarray]:
    """Render every page of a PDF to a grayscale uint8 image."""
    import pymupdf as fitz

    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.page_count > max_pages:
            raise ValueError(f"PDF has {doc.page_count} pages; the limit is {max_pages}")
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
            pages.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy())
    return pages


def images_to_searchable_pdf(images: list[np.ndarray]) -> bytes:
    """One PDF page per image, each with an invisible Tesseract text layer (selectable, searchable)."""
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for img in images:
        for page in PdfReader(io.BytesIO(ocr.ocr_pdf_page(img))).pages:
            writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def restore_pdf(data: bytes, restore: Callable[[np.ndarray], np.ndarray], dpi: int = 200,
                max_pages: int = 20) -> tuple[bytes, list[str]]:
    """Restore every page of a PDF. Returns (searchable PDF bytes, OCR text of each page)."""
    restored = [restore(p) for p in pdf_to_images(data, dpi, max_pages)]
    texts = [ocr.ocr(p) for p in restored]
    return images_to_searchable_pdf(restored), texts
