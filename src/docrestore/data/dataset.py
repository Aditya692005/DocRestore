"""Build the synthetic dataset: clean pages, damaged test pages and training patches.

Layout inside cfg.workdir:
    clean/0000.png, text/0000.txt   clean pages and their ground-truth text
    test_damaged/0450.png           full damaged test pages (never used in training)
    data/test_meta.json             damages applied to each test page
    data/patches.npz                aligned 128x128 (damaged, clean) training/validation patches

Pages are split by page (train / val / test), so no part of a test page is seen in training.
Every step is skipped if its output already exists.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .. import PATCH
from ..config import Config
from .degrade import damage
from .render import list_fonts, load_words, make_page


def load_clean(cfg: Config, idx: int) -> np.ndarray:
    return cv2.imread(str(cfg.data_path("clean", f"{idx:04d}.png")), cv2.IMREAD_GRAYSCALE)


def load_damaged(cfg: Config, idx: int) -> np.ndarray:
    return cv2.imread(str(cfg.data_path("test_damaged", f"{idx:04d}.png")), cv2.IMREAD_GRAYSCALE)


def load_text(cfg: Config, idx: int) -> str:
    return cfg.data_path("text", f"{idx:04d}.txt").read_text(encoding="utf-8")


def to_patches(img: np.ndarray) -> np.ndarray:
    """(H, W) page, both multiples of PATCH -> (N, PATCH, PATCH) non-overlapping patches."""
    h, w = img.shape
    return img.reshape(h // PATCH, PATCH, w // PATCH, PATCH).swapaxes(1, 2).reshape(-1, PATCH, PATCH)


def generate_pages(cfg: Config) -> None:
    d = cfg.data
    done = len(list(cfg.data_path("clean", "x").parent.glob("*.png")))
    if done >= d.num_pages:
        print(f"[skip] {done} clean pages already exist")
        return
    assert d.page_w % PATCH == 0 and d.page_h % PATCH == 0, "page size must be a multiple of 128"
    rng = np.random.default_rng(d.seed)
    words, fonts = load_words(), list_fonts()
    print(f"Rendering {d.num_pages} pages ({len(words):,} words, {len(fonts)} fonts)")
    for idx in range(d.num_pages):
        page, text = make_page(rng, d.page_w, d.page_h, d.font_min, d.font_max, words, fonts)
        cv2.imwrite(str(cfg.data_path("clean", f"{idx:04d}.png")), page)
        cfg.data_path("text", f"{idx:04d}.txt").write_text(text, encoding="utf-8")
        if idx % 100 == 0:
            print(f"  {idx}/{d.num_pages}")


def _build_patches(cfg: Config, page_ids: list[int], rng: np.random.Generator):
    xs, ys = [], []
    for idx in page_ids:
        clean = load_clean(cfg, idx)
        for _ in range(cfg.data.versions):
            dmg, _ = damage(clean, load_clean(cfg, int(rng.choice(page_ids))), rng)
            for xp, yp in zip(to_patches(dmg), to_patches(clean)):
                if (yp < 128).mean() < 0.01 and rng.random() > cfg.data.blank_keep:
                    continue   # drop most patches that contain no text
                xs.append(xp)
                ys.append(yp)
    return np.array(xs, np.uint8), np.array(ys, np.uint8)


def build_dataset(cfg: Config) -> None:
    npz, meta_path = cfg.data_path("data", "patches.npz"), cfg.data_path("data", "test_meta.json")
    if npz.exists() and meta_path.exists():
        print(f"[skip] {npz} and test pages already exist")
        return
    rng = np.random.default_rng(cfg.data.seed + 1)
    x_train, y_train = _build_patches(cfg, cfg.train_ids, rng)
    x_val, y_val = _build_patches(cfg, cfg.val_ids, rng)
    print(f"Patches: train {x_train.shape}, val {x_val.shape}")
    np.savez_compressed(npz, X_train=x_train, Y_train=y_train, X_val=x_val, Y_val=y_val)

    meta = {}
    for idx in cfg.test_ids:
        dmg, names = damage(load_clean(cfg, idx), load_clean(cfg, int(rng.choice(cfg.test_ids))), rng)
        cv2.imwrite(str(cfg.data_path("test_damaged", f"{idx:04d}.png")), dmg)
        meta[idx] = names
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"Saved {len(meta)} damaged test pages")


def load_patches(cfg: Config):
    data = np.load(cfg.data_path("data", "patches.npz"))
    return data["X_train"], data["Y_train"], data["X_val"], data["Y_val"]
