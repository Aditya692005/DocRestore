"""Download and arrange the public real-document benchmarks.

    datasets/dibco/<year>/images/<n>.bmp   degraded historical document
    datasets/dibco/<year>/gt/<n>.bmp       binary ground truth (black text on white)
    datasets/kaggle/train/, train_cleaned/ Kaggle 'Denoising Dirty Documents' pairs
"""
from __future__ import annotations

import io
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DIBCO = {
    "2016": ("https://vc.ee.duth.gr/h-dibco2016/benchmark/DIBCO2016_dataset-original.zip",
             "https://vc.ee.duth.gr/h-dibco2016/benchmark/DIBCO2016_dataset-GT.zip"),
    "2018": ("https://vc.ee.duth.gr/h-dibco2018/benchmark/dibco2018_Dataset.zip",
             "https://vc.ee.duth.gr/h-dibco2018/benchmark/dibco2018-GT.zip"),
}


# Other DIBCO years, used only for fine-tuning (never for testing): 40 images.
DIBCO_TRAIN = {
    "2010": ("https://users.iit.demokritos.gr/~bgat/H-DIBCO2010/benchmark/H_DIBCO2010_test_images.rar",
             "https://users.iit.demokritos.gr/~bgat/H-DIBCO2010/benchmark/H_DIBCO2010_GT.rar"),
    "2017": ("https://vc.ee.duth.gr/dibco2017/benchmark/DIBCO2017_Dataset.7z",
             "https://vc.ee.duth.gr/dibco2017/benchmark/DIBCO2017_GT.7z"),
    "2019": ("https://vc.ee.duth.gr/dibco2019/benchmark/dibco2019_dataset_trackA.zip",
             "https://vc.ee.duth.gr/dibco2019/benchmark/dibco2019_GT_trackA.zip"),
}
IMG_EXTS = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def _seven_zip() -> str:
    for c in ("7z", "7za", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if shutil.which(c) or Path(c).exists():
            return shutil.which(c) or c
    raise RuntimeError("7-Zip is needed for .rar/.7z archives (Linux/Colab: apt install p7zip-full p7zip-rar)")


def _extract_any(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        return
    if archive.suffix == ".rar" and shutil.which("unrar"):   # 7-Zip on Linux reads .rar only with p7zip-rar
        subprocess.run(["unrar", "x", "-o+", "-inul", str(archive), f"{dest}/"], check=True)
        return
    subprocess.run([_seven_zip(), "x", "-y", f"-o{dest}", str(archive)], check=True, stdout=subprocess.DEVNULL)


def _image_key(p: Path) -> str:
    """'H01_estGT' -> 'h01', '12_gt' -> '12', '7' -> '7'."""
    s = p.stem.lower()
    for suffix in ("_estgt", "_gt"):
        s = s.removesuffix(suffix)
    return s


def download_dibco_train(root: str | Path = "datasets/dibco_train") -> Path:
    """Download other DIBCO years and write aligned pairs to <root>/dirty and <root>/clean as PNG."""
    import cv2

    root = Path(root)
    dirty_dir, clean_dir = root / "dirty", root / "clean"
    if clean_dir.exists() and len(list(clean_dir.glob("*.png"))) >= 40:
        print(f"[skip] DIBCO training pairs already in {root}")
        return root
    dirty_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    for year, (img_url, gt_url) in DIBCO_TRAIN.items():
        files = {}
        for kind, url in (("img", img_url), ("gt", gt_url)):
            archive = root / "raw" / f"{year}_{kind}{Path(url).suffix}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                print(f"Downloading {url}")
                with urllib.request.urlopen(url, timeout=300) as resp:
                    archive.write_bytes(resp.read())
            out = root / "raw" / f"{year}_{kind}"
            _extract_any(archive, out)
            files[kind] = {_image_key(p): p for p in out.rglob("*")
                           if p.suffix.lower() in IMG_EXTS and "skel" not in p.stem.lower()}
        n = 0
        for key, img_path in files["img"].items():
            gt_path = files["gt"].get(key)
            if gt_path is None:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if img is None or gt is None or img.shape != gt.shape:
                print(f"  skipping {year}/{img_path.name}: unreadable or size mismatch")
                continue
            gt = np.where(gt > 127, 255, 0).astype(np.uint8)   # some GTs are 0/1 or anti-aliased
            cv2.imwrite(str(dirty_dir / f"{year}_{key}.png"), img)
            cv2.imwrite(str(clean_dir / f"{year}_{key}.png"), gt)
            n += 1
        print(f"  DIBCO {year}: {n} pairs")
    return root


def _extract_bmps(data: bytes, dest: Path, strip_gt: bool) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if not name.lower().endswith(".bmp"):
                continue
            if strip_gt:
                name = name.replace("_gt", "")
            (dest / name).write_bytes(z.read(info))
            n += 1
    return n


def download_dibco(root: str | Path = "datasets/dibco") -> Path:
    root = Path(root)
    for year, (img_url, gt_url) in DIBCO.items():
        if (root / year / "gt").exists() and any((root / year / "gt").iterdir()):
            print(f"[skip] DIBCO {year} already in {root / year}")
            continue
        for url, sub, strip in ((img_url, "images", False), (gt_url, "gt", True)):
            print(f"Downloading {url}")
            with urllib.request.urlopen(url, timeout=120) as resp:
                n = _extract_bmps(resp.read(), root / year / sub, strip)
            print(f"  {n} files -> {root / year / sub}")
    return root


def dibco_pairs(root: str | Path = "datasets/dibco") -> list[tuple[str, Path, Path]]:
    """(year, image path, ground-truth path) for every image that has a ground truth."""
    pairs = []
    for year_dir in sorted(Path(root).iterdir() if Path(root).exists() else []):
        for img in sorted((year_dir / "images").glob("*.bmp"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
            gt = year_dir / "gt" / img.name
            if gt.exists():
                pairs.append((year_dir.name, img, gt))
    return pairs


MODEL_FILES = ["unet_ae.onnx", "gan_generator.onnx", "unet_ae_kaggle.onnx", "unet_ae.int8.onnx"]


def download_models(repo: str, dest: str | Path = "models", files: list[str] | None = None) -> None:
    """Fetch ONNX models from a Hugging Face model repository (e.g. 'username/docrestore-models').
    Files the repository does not have are skipped."""
    import urllib.error

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in files or MODEL_FILES:
        target = dest / name
        if target.exists():
            print(f"[skip] {target}")
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        try:
            with urllib.request.urlopen(url, timeout=300) as resp:
                target.write_bytes(resp.read())
            print(f"Downloaded {name} ({target.stat().st_size / 1e6:.1f} MB)")
        except urllib.error.HTTPError as e:
            print(f"  {name}: not in {repo} ({e.code})")


def download_kaggle(root: str | Path = "datasets/kaggle") -> Path:
    """Needs the Kaggle CLI with an API token (~/.kaggle/kaggle.json) and the competition rules accepted at
    https://www.kaggle.com/c/denoising-dirty-documents/rules"""
    root = Path(root)
    if (root / "train_cleaned").exists():
        print(f"[skip] Kaggle data already in {root}")
        return root
    if shutil.which("kaggle") is None:
        raise RuntimeError("Install the Kaggle CLI (pip install kaggle) and add your API token first")
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "competitions", "download", "-c", "denoising-dirty-documents", "-p", str(root)], check=True)
    with zipfile.ZipFile(root / "denoising-dirty-documents.zip") as z:
        z.extractall(root)
    for inner in ("train.zip", "train_cleaned.zip", "test.zip"):
        if (root / inner).exists():
            with zipfile.ZipFile(root / inner) as z:
                z.extractall(root)
    return root
