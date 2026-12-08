"""Command-line interface.

    docrestore data          --config configs/default.yaml   render pages, damage them, cut patches
    docrestore train-ae      --config ...                    U-Net autoencoder   (--plain: ablation)
    docrestore train-gan     --config ...                    pix2pix fine-tuning
    docrestore finetune-kaggle --model models/unet_ae.keras  fine-tune on real scans
    docrestore export        models/unet_ae.keras models/unet_ae.onnx [--quantize]
    docrestore evaluate      --suite synthetic|isolated|dibco|kaggle|speed --models models/*.onnx
    docrestore restore       input.png output.png --model models/unet_ae.onnx
    docrestore download-dibco | download-kaggle | download-models <hf-repo>
"""
from __future__ import annotations

import argparse
from pathlib import Path

RESULTS = Path("results")


def _restorers(paths: list[str]):
    from .inference import KerasRestorer, OnnxRestorer

    names = {"unet_ae": "U-Net AE", "gan_generator": "GAN", "plain_ae": "Plain AE",
             "unet_ae_kaggle": "U-Net AE (Kaggle fine-tune)",
             "unet_ae_dibco": "U-Net AE (DIBCO fine-tune)",
             "unet_ae_dibco_realonly": "U-Net AE (DIBCO fine-tune, real only)"}
    out = []
    for p in paths:
        stem = Path(p).stem.replace(".int8", "")
        name = names.get(stem, stem) + (" int8" if ".int8" in Path(p).name else "")
        out.append(OnnxRestorer(p, name) if p.endswith(".onnx") else KerasRestorer.load(p, name))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="docrestore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_config(p):
        p.add_argument("--config", default="configs/default.yaml")
        return p

    with_config(sub.add_parser("data", help="build the synthetic dataset"))
    p = with_config(sub.add_parser("train-ae", help="train the U-Net autoencoder"))
    p.add_argument("--plain", action="store_true", help="no skip connections (ablation)")
    p = with_config(sub.add_parser("train-gan", help="GAN fine-tuning"))
    p.add_argument("--init", help="autoencoder to start from (default: <workdir>/models/unet_ae.keras)")

    p = sub.add_parser("finetune-kaggle", help="fine-tune on Kaggle Denoising Dirty Documents")
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="models/unet_ae_kaggle.keras")
    p.add_argument("--data", default="datasets/kaggle")
    p.add_argument("--epochs", type=int, default=20)

    p = sub.add_parser("finetune-dibco", help="fine-tune on DIBCO 2010/2017 (val: 2019); never the 2016/2018 test years")
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="models/unet_ae_dibco.keras")
    p.add_argument("--data", default="datasets/dibco_train")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--mix", type=float, default=0.5, help="fraction of synthetic crops per epoch (needs --config)")
    p.add_argument("--config", help="config whose synthetic patches are mixed in")

    p = sub.add_parser("export", help="Keras -> ONNX")
    p.add_argument("keras_path")
    p.add_argument("onnx_path")
    p.add_argument("--quantize", action="store_true")

    p = with_config(sub.add_parser("evaluate", help="run an evaluation suite"))
    p.add_argument("--suite", choices=["synthetic", "isolated", "dibco", "kaggle", "speed"], required=True)
    p.add_argument("--models", nargs="+", default=[])
    p.add_argument("--baselines", action="store_true", help="also evaluate the classical baselines")
    p.add_argument("--out", default=str(RESULTS))
    p.add_argument("--dibco", default="datasets/dibco")
    p.add_argument("--kaggle", default="datasets/kaggle")

    p = sub.add_parser("restore", help="restore one image")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", default="models/unet_ae.onnx")
    p.add_argument("--auto-scale", action="store_true")

    sub.add_parser("download-dibco")
    sub.add_parser("download-kaggle")
    p = sub.add_parser("download-models", help="fetch ONNX models from a Hugging Face model repo")
    p.add_argument("repo", help="e.g. your-username/docrestore-models")
    p.add_argument("--dest", default="models")

    a = ap.parse_args(argv)

    if a.cmd in ("data", "train-ae", "train-gan", "evaluate"):
        from .config import load_config

        cfg = load_config(a.config)

    if a.cmd == "data":
        from .data.dataset import build_dataset, generate_pages

        generate_pages(cfg)
        build_dataset(cfg)
    elif a.cmd == "train-ae":
        from .training.ae import train_autoencoder

        train_autoencoder(cfg, skips=not a.plain)
    elif a.cmd == "train-gan":
        from .training.gan import train_gan

        train_gan(cfg, a.init)
    elif a.cmd == "finetune-kaggle":
        from .evaluate import kaggle_split
        from .training.finetune import finetune

        dirty, clean = Path(a.data, "train"), Path(a.data, "train_cleaned")
        train_names, test_names = kaggle_split(dirty)
        val_names = train_names[:len(train_names) // 8]   # small validation split from the training pages
        finetune(a.model, a.out, dirty, clean, train_names[len(val_names):], val_names, epochs=a.epochs)
    elif a.cmd == "finetune-dibco":
        from .datasets import download_dibco_train
        from .training.finetune import finetune

        root = download_dibco_train(a.data)
        names = sorted(p.name for p in (root / "clean").glob("*.png"))
        val_names = [n for n in names if n.startswith("2019_")]
        train_names = [n for n in names if n not in val_names]
        synthetic = None
        if a.config and a.mix > 0:
            from .config import load_config
            from .data.dataset import load_patches

            x_train, y_train, _, _ = load_patches(load_config(a.config))
            synthetic = (x_train, y_train)
        finetune(a.model, a.out, root / "dirty", root / "clean", train_names, val_names,
                 epochs=a.epochs, synthetic=synthetic, mix=a.mix)
    elif a.cmd == "export":
        from .export import export_onnx

        export_onnx(a.keras_path, a.onnx_path, quantize=a.quantize)
    elif a.cmd == "evaluate":
        from . import evaluate as ev

        restorers = _restorers(a.models)
        out = Path(a.out)
        if a.suite == "synthetic":
            ev.evaluate_synthetic(cfg, (ev.baseline_restorers() if a.baselines else []) + restorers, out)
        elif a.suite == "isolated":
            ev.evaluate_isolated(cfg, (ev.baseline_restorers() if a.baselines else []) + restorers, out)
        elif a.suite == "dibco":
            ev.evaluate_dibco(Path(a.dibco), restorers, out)
        elif a.suite == "kaggle":
            dirty = Path(a.kaggle, "train")
            _, test_names = ev.kaggle_split(dirty)
            ev.evaluate_kaggle(dirty, Path(a.kaggle, "train_cleaned"), test_names, restorers, out)
        elif a.suite == "speed":
            ev.benchmark_speed(restorers, out)
    elif a.cmd == "restore":
        import cv2

        r = _restorers([a.model])[0]
        img = cv2.imread(a.input, cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(a.output, r.restore(img, auto_scale=a.auto_scale))
        print("Saved", a.output)
    elif a.cmd == "download-dibco":
        from .datasets import download_dibco

        download_dibco()
    elif a.cmd == "download-kaggle":
        from .datasets import download_kaggle

        download_kaggle()
    elif a.cmd == "download-models":
        from .datasets import download_models

        download_models(a.repo, a.dest)


if __name__ == "__main__":
    main()
