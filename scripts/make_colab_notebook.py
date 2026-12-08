"""Generate notebooks/train_colab.ipynb (kept as code so the notebook stays reviewable in diffs)."""
import json
from pathlib import Path

CELLS = [
    ("md", """# DocRestore: training & evaluation on Colab

This notebook runs the `docrestore` package on a Colab GPU. Everything is saved to Google Drive
(`MyDrive/DocRestore`), and every step **skips itself if its output already exists**, so after a
disconnect you just run all cells again.

If you ran the original course notebook, your data and trained models are already in
`MyDrive/DocRestore` and are **reused**: no retraining is needed for the baseline models.

**Runtime → Change runtime type → T4 GPU**, then run the cells in order.

| Step | What | Time on T4 |
|---|---|---|
| 1 | Setup | 2 min |
| 2 | Data + U-Net + GAN (skipped if already on Drive) | 0 / ~2.5 h |
| 3 | Export to ONNX | 1 min |
| 4 | Evaluation: synthetic, isolated damages, DIBCO, speed | ~25 min |
| 5 | Experiment: balanced GAN | ~1 h |
| 6 | Experiment: fine-tune on real scans (Kaggle) | ~15 min |
| 7 | Experiment: fine-tune on real handwriting (DIBCO) | ~20 min |
| 8 | Download results | 1 min |"""),
    ("md", "## 1. Setup"),
    ("code", """REPO_URL = "https://github.com/Aditya692005/DocRestore.git"

!apt-get -qq install -y tesseract-ocr fonts-dejavu fonts-liberation fonts-freefont-ttf > /dev/null
!apt-get -qq install -y p7zip-full p7zip-rar unrar > /dev/null   # DIBCO 2010/2017 come as .rar/.7z
import os
if not os.path.exists('/content/docrestore'):
    !git clone -q {REPO_URL} /content/docrestore
%cd /content/docrestore
!pip -q install -e ".[train]"

from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/DocRestore'
os.makedirs(BASE, exist_ok=True)"""),
    ("code", """# Configs that keep everything on Drive. Experiments share the dataset of the default run.
import yaml, shutil, glob
def write_cfg(src, dst, **over):
    cfg = yaml.safe_load(open(src)) or {}
    cfg.update(over)
    yaml.safe_dump(cfg, open(dst, 'w'))
    return dst

DEFAULT = write_cfg('configs/default.yaml', '/content/default.yaml', workdir=BASE)
GAN_BAL = write_cfg('configs/gan_balanced.yaml', '/content/gan_balanced.yaml',
                    workdir=f'{BASE}/exp_gan_balanced', data_dir=BASE)

# The original notebook kept training logs in results/; this package keeps them in logs/
os.makedirs(f'{BASE}/logs', exist_ok=True)
for f in glob.glob(f'{BASE}/results/*_history.csv'):
    dst = f'{BASE}/logs/' + os.path.basename(f)
    if not os.path.exists(dst):
        shutil.copy(f, dst); print('migrated', os.path.basename(f))"""),
    ("md", "## 2. Data and training (skipped when already on Drive)"),
    ("code", """!docrestore data --config {DEFAULT}
!docrestore train-ae --config {DEFAULT}
!docrestore train-gan --config {DEFAULT}"""),
    ("code", """# Optional ablation: the same U-Net without skip connections (~20 min)
# !docrestore train-ae --config {DEFAULT} --plain"""),
    ("md", "## 3. Export to ONNX (what the API serves)"),
    ("code", """os.makedirs('models', exist_ok=True)
for name in ['unet_ae', 'gan_generator', 'plain_ae']:
    src = f'{BASE}/models/{name}.keras'
    if os.path.exists(src):
        !docrestore export {src} models/{name}.onnx --quantize
!cp models/*.onnx {BASE}/models/
!ls -lh models"""),
    ("md", """## 4. Evaluation

* **synthetic**: the 50 held-out pages, with classical baselines (Otsu, Sauvola, adaptive, background division)
* **isolated**: each damage type applied on its own, so its effect is not mixed up with the others
* **dibco**: real historical documents (H-DIBCO 2016 + 2018) with the standard metrics
* **speed**: seconds per page on this machine (Colab CPU / GPU)"""),
    ("code", """RES = f'{BASE}/results_v2'
MODELS = ' '.join(f'models/{m}.onnx' for m in ['unet_ae', 'gan_generator', 'plain_ae'] if os.path.exists(f'models/{m}.onnx'))
!docrestore evaluate --config {DEFAULT} --suite synthetic --baselines --models {MODELS} --out {RES}"""),
    ("code", """!docrestore evaluate --config {DEFAULT} --suite isolated --baselines --models {MODELS} --out {RES}"""),
    ("code", """!docrestore download-dibco
!docrestore evaluate --suite dibco --models {MODELS} --out {RES}"""),
    ("code", """!docrestore evaluate --suite speed --models {MODELS} models/unet_ae.int8.onnx --out {RES}"""),
    ("md", """## 5. Experiment: a GAN that actually trains

In the first run the discriminator loss sat at ~0.69 (= ln 2) for all 15 epochs: the discriminator was
at chance level and the adversarial term had no effect next to the 100× L1 term. This run lowers the L1
weight to 20 and gives the discriminator 500 warm-up steps. Watch `D acc real/fake`: it should rise above 0.5."""),
    ("code", """!docrestore train-gan --config {GAN_BAL} --init {BASE}/models/unet_ae.keras
!docrestore export {BASE}/exp_gan_balanced/models/gan_generator.keras models/gan_balanced.onnx
!docrestore evaluate --config {DEFAULT} --suite synthetic --models models/unet_ae.onnx models/gan_generator.onnx models/gan_balanced.onnx --out {RES}/gan_balanced"""),
    ("md", """## 6. Experiment: fine-tune on real scans (Kaggle *Denoising Dirty Documents*)

1. On kaggle.com: **Account → Create New API Token** (downloads `kaggle.json`).
2. Open https://www.kaggle.com/c/denoising-dirty-documents/rules and accept the rules.
3. Run the next cell and upload `kaggle.json` when asked.

The 144 labelled scans are split 80/20 with a fixed seed; the 20% are never used for training."""),
    ("code", """from google.colab import files
os.makedirs('/root/.kaggle', exist_ok=True)
if not os.path.exists('/root/.kaggle/kaggle.json'):
    up = files.upload()
    open('/root/.kaggle/kaggle.json', 'wb').write(up['kaggle.json'])
    os.chmod('/root/.kaggle/kaggle.json', 0o600)
!pip -q install kaggle
!docrestore download-kaggle"""),
    ("code", """!docrestore finetune-kaggle --model {BASE}/models/unet_ae.keras --out {BASE}/models/unet_ae_kaggle.keras --epochs 20
!docrestore export {BASE}/models/unet_ae_kaggle.keras models/unet_ae_kaggle.onnx
!cp models/unet_ae_kaggle.onnx {BASE}/models/
!docrestore evaluate --suite kaggle --models models/unet_ae.onnx models/unet_ae_kaggle.onnx --out {RES}
!docrestore evaluate --suite dibco --models models/unet_ae_kaggle.onnx --out {RES}/dibco_finetuned"""),
    ("md", """## 7. Experiment: fine-tune on real handwriting (DIBCO)

On H-DIBCO 2016 + 2018 the models score F-measure ~30 against Sauvola's 75: they **erase handwriting**
(only ~22% of the true ink survives), because training used printed fonts only.

This fine-tunes the U-Net on real degraded documents from *other* DIBCO years:

* **train**: DIBCO 2010 + 2017 (30 images)  · **validation** (checkpoint choice): DIBCO 2019 (10 images)
* **test**: 2016 + 2018, untouched, so the scores stay comparable with the table above

Two runs, to see what mixing in synthetic data buys:

* `unet_ae_dibco`: 50% of each epoch's crops are synthetic patches, so the model shouldn't forget printed text
* `unet_ae_dibco_realonly`: real crops only

Both are then scored on DIBCO **and** on the synthetic test pages, which shows any forgetting."""),
    ("code", """DIBCO_TRAIN = f'{BASE}/dibco_train'   # downloaded once, kept on Drive
for tag, mix in [('dibco', 0.5), ('dibco_realonly', 0.0)]:
    out = f'{BASE}/models/unet_ae_{tag}.keras'
    if not os.path.exists(out):
        !docrestore finetune-dibco --model {BASE}/models/unet_ae.keras --out {out} --data {DIBCO_TRAIN} --mix {mix} --config {DEFAULT} --epochs 20
    !docrestore export {out} models/unet_ae_{tag}.onnx --quantize
!cp models/unet_ae_dibco*.onnx {BASE}/models/"""),
    ("code", """FT = 'models/unet_ae.onnx models/unet_ae_dibco.onnx models/unet_ae_dibco_realonly.onnx'
!docrestore download-dibco
!docrestore evaluate --suite dibco --models {FT} --out {RES}/dibco_finetuned
!docrestore evaluate --config {DEFAULT} --suite synthetic --models {FT} --out {RES}/dibco_finetuned
!cat {RES}/dibco_finetuned/dibco_summary.md; echo; cat {RES}/dibco_finetuned/synthetic_summary.md"""),
    ("md", "## 8. Download results and models"),
    ("code", """from google.colab import files
!cd {BASE} && zip -qr /content/docrestore_results.zip results_v2 models/*.onnx
files.download('/content/docrestore_results.zip')"""),
]


def cell(kind, src):
    lines = src.split("\n")
    source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


nb = {
    "cells": [cell(k, s) for k, s in CELLS],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "train_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
