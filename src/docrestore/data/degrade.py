"""Realistic document damage simulation.

Every function takes a float32 image in [0, 1] (1 = white paper, 0 = black ink) and a
numpy random Generator, and returns a damaged copy.

| name   | simulates                               | kind   |
|--------|-----------------------------------------|--------|
| bleed  | text showing through from the back      | local  |
| fade   | unevenly faded ink                      | global |
| aging  | yellowed, uneven old paper              | paper  |
| stains | coffee / water stains and rings         | local  |
| folds  | fold creases with shadows               | local  |
| tears  | torn-off edges and cracks               | local  |
| blur   | out-of-focus or shaky camera            | global |
| noise  | sensor noise and dust                   | global |
| jpeg   | low-quality scan compression            | global |

Global damages affect every letter on the page, so at most two are applied per page:
a model cannot restore information that has been completely destroyed.
"""
from __future__ import annotations

from typing import Callable, Iterable

import cv2
import numpy as np

Rng = np.random.Generator


def smooth_field(shape: tuple[int, int], scale: int, rng: Rng) -> np.ndarray:
    """Smooth, low-frequency random map in [0, 1]."""
    h, w = shape
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return (field - field.min()) / (field.max() - field.min() + 1e-6)


def add_blur(img: np.ndarray, rng: Rng) -> np.ndarray:
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        return cv2.GaussianBlur(img, (k, k), 0)
    k = int(rng.choice([5, 7, 9]))                        # motion blur at a random angle
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1
    m = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), rng.uniform(0, 180), 1)
    kernel = cv2.warpAffine(kernel, m, (k, k))
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def add_noise(img: np.ndarray, rng: Rng) -> np.ndarray:
    img = img + rng.normal(0, rng.uniform(0.03, 0.09), img.shape).astype(np.float32)
    if rng.random() < 0.5:                                # salt & pepper dust
        m = rng.random(img.shape)
        p = rng.uniform(0.005, 0.02)
        img[m < p / 2] = 0
        img[m > 1 - p / 2] = 1
    return img


def add_aging(img: np.ndarray, rng: Rng) -> np.ndarray:
    base = rng.uniform(0.65, 0.85)
    paper = base + 0.20 * (smooth_field(img.shape, 150, rng) - 0.5)
    paper = paper + rng.normal(0, 0.025, img.shape).astype(np.float32)
    return img * paper


def fade_ink(img: np.ndarray, rng: Rng) -> np.ndarray:
    strength = 0.30 + 0.45 * smooth_field(img.shape, 200, rng)
    return 1 - (1 - img) * strength


def add_stains(img: np.ndarray, rng: Rng) -> np.ndarray:
    h, w = img.shape
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(2, 6))):
        c = (int(rng.integers(0, w + 1)), int(rng.integers(0, h + 1)))
        axes = (int(rng.integers(40, 201)), int(rng.integers(40, 201)))
        ang = int(rng.integers(0, 181))
        if rng.random() < 0.5:   # filled blob
            cv2.ellipse(mask, c, axes, ang, 0, 360, float(rng.uniform(0.5, 0.8)), -1)
        else:                    # coffee ring
            cv2.ellipse(mask, c, axes, ang, 0, 360, float(rng.uniform(0.6, 0.9)), int(rng.integers(6, 15)))
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(5, 15))
    mask *= 0.6 + 0.8 * smooth_field(img.shape, 40, rng)
    return img * (1 - np.clip(mask, 0, 0.85))


def add_folds(img: np.ndarray, rng: Rng) -> np.ndarray:
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.5:   # roughly horizontal
            x1, y1, x2, y2 = 0, int(rng.integers(0, h)), w, int(rng.integers(0, h))
        else:                    # roughly vertical
            x1, y1, x2, y2 = int(rng.integers(0, w)), 0, int(rng.integers(0, w)), h
        d = np.abs((y2 - y1) * xx - (x2 - x1) * yy + x2 * y1 - y2 * x1) / np.hypot(x2 - x1, y2 - y1)
        shadow = np.exp(-d ** 2 / (2 * rng.uniform(4, 14) ** 2))
        img = img * (1 - rng.uniform(0.25, 0.5) * shadow)
    return img


def add_tears(img: np.ndarray, rng: Rng) -> np.ndarray:
    h, w = img.shape
    img = img.copy()
    fill = 1.0 if rng.random() < 0.5 else rng.uniform(0.05, 0.25)   # scanner bed or dark table
    for _ in range(int(rng.integers(2, 6))):
        side = rng.choice(["top", "bottom", "left", "right"])
        length = int(rng.integers(100, 301))
        depth, n = int(rng.integers(30, 121)), int(rng.integers(6, 13))
        t = np.linspace(0, length, n)
        d = rng.integers(0, depth, n)
        d[0] = d[-1] = 0
        if side in ("top", "bottom"):
            xs = rng.integers(0, max(1, w - length)) + t
            ys = d if side == "top" else h - 1 - d
        else:
            ys = rng.integers(0, max(1, h - length)) + t
            xs = d if side == "left" else w - 1 - d
        cv2.fillPoly(img, [np.stack([xs, ys], 1).astype(np.int32)], float(fill))
    for _ in range(int(rng.integers(1, 4))):              # thin cracks from a side edge
        x, step = (0, 1) if rng.random() < 0.5 else (w - 1, -1)
        y = int(rng.integers(0, h))
        pts = []
        for _ in range(int(rng.integers(8, 21))):
            pts.append((x, y))
            x += step * int(rng.integers(10, 31))
            y += int(rng.integers(-10, 11))
        cv2.polylines(img, [np.array(pts, np.int32)], False, float(fill), int(rng.integers(2, 5)))
    return img


def add_bleed(img: np.ndarray, rng: Rng, other: np.ndarray) -> np.ndarray:
    back = cv2.GaussianBlur(np.ascontiguousarray(np.fliplr(other)), (0, 0), 1.5)
    return img * (1 - rng.uniform(0.2, 0.4) * (1 - back))


def add_jpeg(img: np.ndarray, rng: Rng) -> np.ndarray:
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    _, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(12, 41))])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


# (name, function, probability) in a realistic order: paper/ink first, capture effects last
DAMAGES: list[tuple[str, Callable, float]] = [
    ("bleed", add_bleed, 0.5),
    ("fade", fade_ink, 0.5),
    ("aging", add_aging, 0.9),
    ("stains", add_stains, 0.7),
    ("folds", add_folds, 0.6),
    ("tears", add_tears, 0.6),
    ("blur", add_blur, 0.6),
    ("noise", add_noise, 0.6),
    ("jpeg", add_jpeg, 0.3),
]
DAMAGE_NAMES = [d[0] for d in DAMAGES]
GLOBAL_DAMAGES = {"fade", "blur", "noise", "jpeg"}
MAX_GLOBAL = 2


def damage(clean: np.ndarray, other: np.ndarray, rng: Rng,
           only: Iterable[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Apply a random combination of damages to a clean uint8 page.

    `other` is a second clean page, used for bleed-through from the back side.
    `only` applies exactly the listed damages (used to test each damage type on its own).
    Returns (damaged uint8 image, names of the applied damages).
    """
    img = clean.astype(np.float32) / 255
    other_f = other.astype(np.float32) / 255
    only = set(only) if only is not None else None
    applied, n_global = [], 0
    for name, fn, p in DAMAGES:
        if only is not None:
            if name not in only:
                continue
        else:
            if name in GLOBAL_DAMAGES and n_global >= MAX_GLOBAL:
                continue
            if rng.random() >= p:
                continue
        img = fn(img, rng, other_f) if name == "bleed" else fn(img, rng)
        applied.append(name)
        n_global += name in GLOBAL_DAMAGES
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), applied
