"""Classical (non-learning) document cleaning methods, used as baselines.

Each takes a uint8 grayscale page and returns a uint8 grayscale page, so they plug into
exactly the same evaluation as the neural models.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola


def otsu(img: np.ndarray) -> np.ndarray:
    """Single global threshold chosen by Otsu's method."""
    _, out = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def adaptive(img: np.ndarray, block: int = 41, c: int = 15) -> np.ndarray:
    """Local Gaussian-weighted mean threshold."""
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)


def sauvola(img: np.ndarray, window: int = 31, k: float = 0.2) -> np.ndarray:
    """Sauvola local thresholding, the classic method for degraded documents."""
    t = threshold_sauvola(img, window_size=window, k=k)
    return np.where(img > t, 255, 0).astype(np.uint8)


def background_division(img: np.ndarray, kernel: int = 31) -> np.ndarray:
    """Estimate the paper background with a large median filter and divide it out.

    Removes stains, shadows and yellowing while keeping gray levels (no hard threshold).
    """
    bg = cv2.medianBlur(cv2.dilate(img, np.ones((7, 7), np.uint8)), kernel)
    norm = cv2.divide(img, bg, scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


BASELINES = {
    "Otsu": otsu,
    "Adaptive": adaptive,
    "Sauvola": sauvola,
    "Background division": background_division,
}
