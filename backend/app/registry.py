"""Which restoration methods the API offers: ONNX models found on disk plus classical baselines."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from docrestore.baselines import BASELINES
from docrestore.inference import FunctionRestorer, OnnxRestorer, Restorer

KNOWN = {
    "unet_ae": ("U-Net Autoencoder", "U-Net trained with L1 loss on 37K synthetic damaged/clean patch pairs."),
    "gan_generator": ("GAN (pix2pix)", "The U-Net fine-tuned adversarially against a PatchGAN discriminator."),
    "unet_ae_kaggle": ("U-Net (real-scan fine-tuned)", "The U-Net fine-tuned on real noisy scans (Kaggle)."),
    "plain_ae": ("Plain Autoencoder", "Ablation: the same network without skip connections."),
}
BASELINE_INFO = {
    "Otsu": "Single global threshold (Otsu, 1979).",
    "Adaptive": "Local Gaussian-weighted threshold.",
    "Sauvola": "Local threshold designed for degraded documents (Sauvola, 2000).",
    "Background division": "Divides out a median-filtered estimate of the paper background.",
}


@dataclass
class Method:
    id: str
    name: str
    kind: str          # "neural" | "classical"
    description: str
    restorer: Restorer

    def info(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind, "description": self.description}


def _slug(s: str) -> str:
    return s.lower().replace(" ", "-")


def load_methods(models_dir: Path, threads: int = 0) -> dict[str, Method]:
    methods: dict[str, Method] = {}
    order = list(KNOWN)
    files = sorted(models_dir.glob("*.onnx"), key=lambda p: (order.index(p.stem) if p.stem in order else 99, p.stem))
    for path in files:
        if path.name.endswith(".int8.onnx"):
            continue
        name, desc = KNOWN.get(path.stem, (path.stem, "Custom model."))
        mid = _slug(path.stem)
        methods[mid] = Method(mid, name, "neural", desc, OnnxRestorer(path, name, threads))
    for name, fn in BASELINES.items():
        mid = _slug(name)
        methods[mid] = Method(mid, name, "classical", BASELINE_INFO[name], FunctionRestorer(fn, name))
    return methods
