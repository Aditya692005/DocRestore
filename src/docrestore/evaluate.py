"""Evaluation suites. Each writes a CSV of per-image scores and a Markdown summary table.

    synthetic   50 held-out synthetic pages: PSNR, SSIM, OCR char/word accuracy
    isolated    each damage type applied ON ITS OWN to test pages (no confounding)
    dibco       real historical documents (H-DIBCO 2016 + 2018): F-measure, pseudo-F, PSNR, DRD
    kaggle      real noisy scans (Denoising Dirty Documents): RMSE, PSNR, SSIM
    speed       restoration time per page
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import metrics, ocr
from .baselines import BASELINES, otsu
from .config import Config
from .data.dataset import load_clean, load_damaged, load_text
from .data.degrade import DAMAGE_NAMES, damage
from .inference import FunctionRestorer, Restorer


def baseline_restorers() -> list[Restorer]:
    return [FunctionRestorer(fn, name) for name, fn in BASELINES.items()]


def _summary(df: pd.DataFrame, cols: list[str], by: str = "method") -> pd.DataFrame:
    order = list(dict.fromkeys(df[by]))
    return df.groupby(by)[cols].mean().reindex(order)


def _save(df: pd.DataFrame, summary: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    summary.to_csv(out_dir / f"{name}_summary.csv")
    (out_dir / f"{name}_summary.md").write_text(summary.round(3).to_markdown(), encoding="utf-8")
    print(f"\n== {name} ==\n{summary.round(3).to_string()}")


# --------------------------------------------------------------------------- synthetic test pages
def evaluate_synthetic(cfg: Config, restorers: list[Restorer], out_dir: Path, save_images: bool = True) -> pd.DataFrame:
    use_ocr = ocr.available()
    if not use_ocr:
        print("Tesseract not found: OCR columns are skipped")
    rows = []
    for n, idx in enumerate(cfg.test_ids):
        clean, dmg, truth = load_clean(cfg, idx), load_damaged(cfg, idx), load_text(cfg, idx)
        versions = {"Damaged": (dmg, 0.0)}
        for r in restorers:
            t0 = time.perf_counter()
            out = r.restore(dmg)
            versions[r.name] = (out, time.perf_counter() - t0)
            if save_images:
                p = out_dir / "restored" / r.name.replace(" ", "_") / f"{idx:04d}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), out)
        versions["Clean (upper bound)"] = (clean, 0.0)
        for name, (img, secs) in versions.items():
            row = dict(page=idx, method=name, psnr=metrics.psnr(img, clean), ssim=metrics.ssim(img, clean), seconds=secs)
            if use_ocr:
                text = ocr.ocr(img)
                row.update(ocr_char=100 * metrics.char_accuracy(text, truth), ocr_word=100 * metrics.word_accuracy(text, truth))
            rows.append(row)
        print(f"\r{n + 1}/{len(cfg.test_ids)} pages", end="", flush=True)
    df = pd.DataFrame(rows)
    df.loc[df.method == "Clean (upper bound)", ["psnr", "ssim"]] = np.nan
    cols = ["psnr", "ssim"] + (["ocr_char", "ocr_word"] if use_ocr else [])
    _save(df, _summary(df, cols), out_dir, "synthetic")
    return df


# --------------------------------------------------------------------------- one damage at a time
def evaluate_isolated(cfg: Config, restorers: list[Restorer], out_dir: Path, pages: int = 20) -> pd.DataFrame:
    """OCR accuracy when each damage is applied on its own (the original per-damage table mixed damages)."""
    if not ocr.available():
        print("Tesseract not found: skipping the isolated-damage evaluation")
        return pd.DataFrame()
    ids = cfg.test_ids[:pages]
    rows = []
    for dname in DAMAGE_NAMES:
        rng = np.random.default_rng(1000 + DAMAGE_NAMES.index(dname))
        for idx in ids:
            clean, truth = load_clean(cfg, idx), load_text(cfg, idx)
            dmg, _ = damage(clean, load_clean(cfg, ids[(ids.index(idx) + 1) % len(ids)]), rng, only=[dname])
            versions = {"Damaged": dmg, **{r.name: r.restore(dmg) for r in restorers}}
            for name, img in versions.items():
                rows.append(dict(damage=dname, page=idx, method=name, psnr=metrics.psnr(img, clean),
                                 ocr_char=100 * metrics.char_accuracy(ocr.ocr(img), truth)))
        print(f"  {dname} done")
    df = pd.DataFrame(rows)
    table = df.pivot_table(index="damage", columns="method", values="ocr_char", aggfunc="mean")
    table = table.reindex(index=DAMAGE_NAMES, columns=list(dict.fromkeys(df.method)))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "isolated.csv", index=False)
    table.to_csv(out_dir / "isolated_summary.csv")
    (out_dir / "isolated_summary.md").write_text(table.round(1).to_markdown(), encoding="utf-8")
    print(f"\n== OCR char accuracy, one damage at a time ==\n{table.round(1).to_string()}")
    return df


# --------------------------------------------------------------------------- DIBCO (real, binarization)
def evaluate_dibco(root: Path, restorers: list[Restorer], out_dir: Path) -> pd.DataFrame:
    """Binarization benchmark. Neural outputs are grayscale, so they are binarized with Otsu."""
    from .datasets import dibco_pairs

    pairs = dibco_pairs(root)
    if not pairs:
        print(f"No DIBCO images under {root}. Run: docrestore download-dibco")
        return pd.DataFrame()
    methods = [FunctionRestorer(otsu, "Otsu"), FunctionRestorer(BASELINES["Sauvola"], "Sauvola")]
    rows = []
    for year, img_path, gt_path in pairs:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        for m in methods:
            rows.append(dict(image=img_path.stem, dataset=year, method=m.name,
                             **metrics.binarization_scores(m.restore(img), gt)))
        for r in restorers:
            for auto in (False, True):
                restored = r.restore(img, auto_scale=auto)
                name = f"{r.name} + Otsu" + (" (auto-scale)" if auto else "")
                rows.append(dict(image=img_path.stem, dataset=year, method=name,
                                 **metrics.binarization_scores(otsu(restored), gt)))
        print(f"  DIBCO {year} / {img_path.name}")
    df = pd.DataFrame(rows)
    _save(df, _summary(df, ["fm", "pfm", "psnr", "drd"]), out_dir, "dibco")
    return df


# --------------------------------------------------------------------------- Kaggle (real, denoising)
def kaggle_split(dirty_dir: Path, val_frac: float = 0.2, seed: int = 0) -> tuple[list[str], list[str]]:
    names = sorted(p.name for p in Path(dirty_dir).glob("*.png"))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n_test = max(1, int(len(names) * val_frac))
    return sorted(names[n_test:]), sorted(names[:n_test])


def evaluate_kaggle(dirty_dir: Path, clean_dir: Path, names: list[str], restorers: list[Restorer],
                    out_dir: Path) -> pd.DataFrame:
    rows = []
    for n in names:
        d = cv2.imread(str(Path(dirty_dir, n)), cv2.IMREAD_GRAYSCALE)
        c = cv2.imread(str(Path(clean_dir, n)), cv2.IMREAD_GRAYSCALE)
        for name, img in {"Damaged": d, **{r.name: r.restore(d) for r in baseline_restorers() + restorers}}.items():
            rows.append(dict(image=n, method=name, rmse=metrics.rmse(img, c), psnr=metrics.psnr(img, c),
                             ssim=metrics.ssim(img, c)))
    df = pd.DataFrame(rows)
    _save(df, _summary(df, ["rmse", "psnr", "ssim"]), out_dir, "kaggle")
    return df


# --------------------------------------------------------------------------- speed
def benchmark_speed(restorers: list[Restorer], out_dir: Path, sizes=((768, 1024), (1700, 2200)), repeats: int = 3):
    rows = []
    page = np.full((max(s[1] for s in sizes), max(s[0] for s in sizes)), 230, np.uint8)
    for r in restorers:
        r.restore(page[:256, :256])  # warm-up
        for w, h in sizes:
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                r.restore(page[:h, :w])
                ts.append(time.perf_counter() - t0)
            rows.append(dict(method=r.name, size=f"{w}x{h}", seconds=float(np.median(ts))))
    df = pd.DataFrame(rows).pivot(index="method", columns="size", values="seconds")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed.md").write_text(df.round(3).to_markdown(), encoding="utf-8")
    print(f"\n== seconds per page ==\n{df.round(3).to_string()}")
    return df
