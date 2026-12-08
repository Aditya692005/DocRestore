"""Experiment configuration, loaded from a YAML file (see configs/default.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    page_w: int = 768
    page_h: int = 1024
    num_pages: int = 500
    n_train: int = 400
    n_val: int = 50            # the remaining pages are the test set
    versions: int = 2          # damaged copies per training page
    blank_keep: float = 0.1    # fraction of mostly blank patches that are kept
    font_min: int = 18
    font_max: int = 26
    seed: int = 42


@dataclass
class AEConfig:
    base_filters: int = 32
    epochs: int = 30
    batch: int = 32
    lr: float = 1e-3
    mixed_precision: bool = True


@dataclass
class GANConfig:
    epochs: int = 15
    steps_per_epoch: int = 600
    l1_weight: float = 100.0      # weight of the L1 term in the generator loss
    g_lr: float = 1e-4
    d_lr: float = 2e-4
    d_warmup_steps: int = 0       # discriminator-only steps before joint training
    batch: int = 32


@dataclass
class Config:
    workdir: str = "runs/default"   # models, logs and results go here
    data_dir: str | None = None     # dataset location; defaults to workdir (lets experiments share data)
    data: DataConfig = field(default_factory=DataConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    gan: GANConfig = field(default_factory=GANConfig)

    # ---- paths -------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        p = Path(self.workdir, *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def data_path(self, *parts: str) -> Path:
        p = Path(self.data_dir or self.workdir, *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def train_ids(self) -> list[int]:
        return list(range(0, self.data.n_train))

    @property
    def val_ids(self) -> list[int]:
        return list(range(self.data.n_train, self.data.n_train + self.data.n_val))

    @property
    def test_ids(self) -> list[int]:
        return list(range(self.data.n_train + self.data.n_val, self.data.num_pages))

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Load a YAML config. Keys missing from the file keep their defaults."""
    raw: dict = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return Config(
        workdir=raw.get("workdir", Config.workdir),
        data_dir=raw.get("data_dir"),
        data=DataConfig(**raw.get("data", {})),
        ae=AEConfig(**raw.get("ae", {})),
        gan=GANConfig(**raw.get("gan", {})),
    )
