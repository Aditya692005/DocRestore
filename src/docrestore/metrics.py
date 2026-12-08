"""Image-quality, OCR and binarization metrics. NumPy only (no TensorFlow).

Images are uint8 grayscale (0 = black ink, 255 = white paper) unless noted otherwise.
"""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

PSNR_CAP = 100.0   # dB, returned for identical images instead of infinity


# --------------------------------------------------------------------------- image quality
def psnr(img: np.ndarray, ref: np.ndarray, data_range: float = 255.0) -> float:
    """PSNR in dB, capped at PSNR_CAP so identical images do not give infinity."""
    mse = np.mean((img.astype(np.float64) - ref.astype(np.float64)) ** 2)
    if mse == 0:
        return PSNR_CAP
    return float(min(PSNR_CAP, 10 * np.log10(data_range ** 2 / mse)))


def dataset_psnr(preds: np.ndarray, refs: np.ndarray, data_range: float = 1.0) -> float:
    """PSNR of a whole set of patches, computed from the mean squared error over all of them.

    Averaging per-patch PSNR breaks when a single patch is unchanged (its PSNR is infinite,
    and so is the mean): this was the 'Damaged input PSNR = inf' bug in the original notebook.
    """
    mse = np.mean((preds.astype(np.float64) - refs.astype(np.float64)) ** 2)
    return float(10 * np.log10(data_range ** 2 / max(mse, 1e-12)))


def ssim(img: np.ndarray, ref: np.ndarray) -> float:
    return float(structural_similarity(ref, img, data_range=255))


def rmse(img: np.ndarray, ref: np.ndarray) -> float:
    """Root mean squared error on [0, 1] intensities (the Kaggle 'Denoising Dirty Documents' metric)."""
    return float(np.sqrt(np.mean((img.astype(np.float64) / 255 - ref.astype(np.float64) / 255) ** 2)))


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: higher means crisper edges."""
    import cv2

    return float(cv2.Laplacian(img.astype(np.float32) / 255, cv2.CV_32F).var())


# --------------------------------------------------------------------------- OCR
def _norm(text: str) -> str:
    return " ".join(text.split())


def char_accuracy(pred: str, truth: str) -> float:
    """1 - character error rate (Levenshtein distance / length of the true text), floored at 0."""
    import Levenshtein

    pred, truth = _norm(pred), _norm(truth)
    return max(0.0, 1 - Levenshtein.distance(pred, truth) / max(1, len(truth)))


def word_accuracy(pred: str, truth: str) -> float:
    """1 - word error rate (word-level Levenshtein distance / number of true words), floored at 0."""
    import Levenshtein

    p, t = pred.split(), truth.split()
    return max(0.0, 1 - Levenshtein.distance(p, t) / max(1, len(t)))


# --------------------------------------------------------------------------- binarization (DIBCO)
def to_foreground(img: np.ndarray) -> np.ndarray:
    """Boolean text mask (True = ink) from a binary or grayscale uint8 image."""
    return img < 128


def f_measure(pred_fg: np.ndarray, gt_fg: np.ndarray) -> float:
    tp = np.logical_and(pred_fg, gt_fg).sum()
    precision = tp / max(1, pred_fg.sum())
    recall = tp / max(1, gt_fg.sum())
    return float(100 * 2 * precision * recall / max(1e-12, precision + recall))


def pseudo_f_measure(pred_fg: np.ndarray, gt_fg: np.ndarray) -> float:
    """Pseudo F-measure: recall is measured against the skeleton of the ground truth.

    This is the common approximation of the official DIBCO tool, which also weights precision.
    """
    from skimage.morphology import skeletonize

    skel = skeletonize(gt_fg)
    tp = np.logical_and(pred_fg, gt_fg).sum()
    precision = tp / max(1, pred_fg.sum())
    p_recall = np.logical_and(pred_fg, skel).sum() / max(1, skel.sum())
    return float(100 * 2 * precision * p_recall / max(1e-12, precision + p_recall))


def binary_psnr(pred_fg: np.ndarray, gt_fg: np.ndarray) -> float:
    mse = np.mean(pred_fg != gt_fg)
    return PSNR_CAP if mse == 0 else float(10 * np.log10(1 / mse))


def _drd_weights(n: int = 5) -> np.ndarray:
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    w = np.zeros((n, n))
    nz = (yy != c) | (xx != c)
    w[nz] = 1 / np.sqrt((yy[nz] - c) ** 2 + (xx[nz] - c) ** 2)
    return w / w.sum()


def drd(pred_fg: np.ndarray, gt_fg: np.ndarray, block: int = 8) -> float:
    """Distance-Reciprocal Distortion (Lu et al., 2004). Lower is better."""
    gt = gt_fg.astype(np.float64)
    pred = pred_fg.astype(np.float64)
    w = _drd_weights(5)
    pad = np.pad(gt, 2, mode="edge")
    h, wd = gt.shape
    total = np.zeros_like(gt)
    for dy in range(5):
        for dx in range(5):
            if w[dy, dx]:
                total += w[dy, dx] * np.abs(pad[dy:dy + h, dx:dx + wd] - pred)
    flipped = pred_fg != gt_fg
    hb, wb = h // block, wd // block
    blocks = gt[:hb * block, :wb * block].reshape(hb, block, wb, block).sum(axis=(1, 3))
    nubn = np.count_nonzero((blocks != 0) & (blocks != block * block))
    return float(total[flipped].sum() / max(1, nubn))


def binarization_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """All four DIBCO metrics. pred and gt are uint8 images (ink = dark)."""
    p, g = to_foreground(pred), to_foreground(gt)
    return {"fm": f_measure(p, g), "pfm": pseudo_f_measure(p, g), "psnr": binary_psnr(p, g), "drd": drd(p, g)}
