"""Full-page restoration with any patch model.

A page of any size is covered with 128x128 windows at 50% overlap. Every window is restored,
and the overlapping outputs are blended with a 2-D Hann window (high in the centre, low at
the edges). Patch borders have the least context, so they get the least weight: this removes
the grid-like seams that appear when patches are restored side by side.

Backends:
    OnnxRestorer   onnxruntime, no TensorFlow needed (used by the API and the Docker image)
    KerasRestorer  a loaded .keras model (used in training and evaluation)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import PATCH

PredictFn = Callable[[np.ndarray], np.ndarray]   # (N, 128, 128, 1) float32 -> same shape

_w1 = np.hanning(PATCH + 2)[1:-1]
WINDOW = np.outer(_w1, _w1).astype(np.float32)

# Median height of connected ink components on the synthetic training pages: measured as
# 8-10 px at 18 px fonts, 11-12 px at 22 px and 12-14 px at 26 px (median 11.5).
# Pages whose text is much smaller or larger are rescaled towards it when auto_scale=True.
TRAIN_TEXT_HEIGHT = 11.5


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        code = cv2.COLOR_RGBA2GRAY if img.shape[2] == 4 else cv2.COLOR_RGB2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def estimate_text_height(page: np.ndarray) -> float | None:
    """Median height (px) of the ink blobs on a page, or None if there is too little text."""
    _, ink = cv2.threshold(page, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h, area = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
    keep = (area >= 8) & (h >= 4) & (h <= page.shape[0] // 8)
    if keep.sum() < 30:
        return None
    return float(np.median(h[keep]))


def restore_page(predict: PredictFn, page: np.ndarray, stride: int = PATCH // 2,
                 batch_size: int = 64) -> np.ndarray:
    """Restore a uint8 grayscale page of any size. stride=PATCH means no overlap."""
    h, w = page.shape
    H = PATCH + max(0, int(np.ceil((h - PATCH) / stride))) * stride
    W = PATCH + max(0, int(np.ceil((w - PATCH) / stride))) * stride
    padded = np.full((H, W), 255, np.uint8)           # pad with white paper
    padded[:h, :w] = page
    coords = [(y, x) for y in range(0, H - PATCH + 1, stride) for x in range(0, W - PATCH + 1, stride)]
    out = np.zeros((H, W), np.float32)
    weight = np.zeros((H, W), np.float32)
    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        batch = np.stack([padded[y:y + PATCH, x:x + PATCH] for y, x in chunk])[..., None]
        preds = predict(batch.astype(np.float32) / 255)[..., 0]
        for (y, x), p in zip(chunk, preds):
            out[y:y + PATCH, x:x + PATCH] += p * WINDOW
            weight[y:y + PATCH, x:x + PATCH] += WINDOW
    return np.rint(np.clip(out / weight, 0, 1)[:h, :w] * 255).astype(np.uint8)


class Restorer:
    """Base class: wraps a patch model and restores full pages."""

    name = "model"

    def predict(self, batch: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def restore(self, img: np.ndarray, auto_scale: bool = False, max_side: int | None = None) -> np.ndarray:
        """Restore an image (gray, RGB or RGBA). The output has the same size as the input."""
        page = to_gray(img)
        h, w = page.shape
        scale = 1.0
        if max_side and max(h, w) > max_side:
            scale = max_side / max(h, w)
        if auto_scale:
            th = estimate_text_height(page)
            if th:
                scale *= float(np.clip(TRAIN_TEXT_HEIGHT / th, 0.4, 3.0))
        if abs(scale - 1) > 0.05:
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            work = cv2.resize(page, None, fx=scale, fy=scale, interpolation=interp)
            out = restore_page(self.predict, work)
            return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        return restore_page(self.predict, page)


class OnnxRestorer(Restorer):
    def __init__(self, path: str | Path, name: str | None = None, threads: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), opts, providers=providers)
        self.input = self.session.get_inputs()[0].name
        self.name = name or Path(path).stem

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input: batch.astype(np.float32)})[0]


class KerasRestorer(Restorer):
    def __init__(self, model, name: str | None = None):
        self.model = model
        self.name = name or model.name

    @classmethod
    def load(cls, path: str | Path, name: str | None = None) -> "KerasRestorer":
        import tensorflow as tf

        return cls(tf.keras.models.load_model(str(path), compile=False), name or Path(path).stem)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(self.model(batch, training=False))


class FunctionRestorer(Restorer):
    """Wraps a whole-page function (e.g. a classical baseline) in the same interface."""

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray], name: str):
        self.fn, self.name = fn, name

    def restore(self, img: np.ndarray, auto_scale: bool = False, max_side: int | None = None) -> np.ndarray:
        return self.fn(to_gray(img))
