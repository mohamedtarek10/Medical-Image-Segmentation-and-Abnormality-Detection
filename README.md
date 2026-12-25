# Medical Image Segmentation and Abnormality Detection (chest X-ray)

Lung and heart segmentation with the Lecture 8 clustering methods and U-Net, then cardiomegaly and effusion detection.
Design, lecture mapping and limits: [docs/methodology.md](docs/methodology.md).

**Status: lecture methods tuned on validation images (`results/metrics/classical_confirm.json`). No network trained and no test-set results yet.** Research code, not a medical device.

## Setup (run from this folder)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m pytest -q
```

## Data
```powershell
python scripts/download_data.py metadata   # 11 MB
python scripts/download_data.py manifest   # choose 9,925 images, split by patient
python scripts/download_data.py images     # about 4 GB, resumes if interrupted
python scripts/download_data.py masks      # 2.2 GB, checked against PhysioNet's SHA-256
python scripts/prepare_data.py             # 512 px cache, masks, data audit
```
If you already have the Kaggle copy, put the PNG files in `data/raw/images/` and skip `images`.

## Experiments
```powershell
python scripts/optimize_classical.py                      # 1. lecture methods, tuned on validation
python scripts/confirm_classical.py                       #    default and tuned, scored on held-back validation images
python -m src.train --exp unet --limit 64 --epochs 1 --out checkpoints/bench   # check memory and speed first
python -m src.train --exp unet                            # 2. baseline U-Net
python -m src.train --exp attention_unet                  # 3. improved U-Net
python -m src.train --exp classifier                      # 5. image-level classifier
```
Each epoch prints loss, score, images per second and GPU memory, and updates `checkpoints/<exp>/log.csv`. Add `--resume` to continue an interrupted run. Settings are in `configs/`.

If memory runs out, lower `batch_size` and raise `accumulate` in `configs/training.yaml`.

## Evaluation
```powershell
python -m src.evaluate traditional
python -m src.evaluate seg --exp unet
python -m src.evaluate seg --exp attention_unet
python -m src.evaluate ctr --exp unet
python -m src.evaluate cls
python -m src.evaluate loc
python -m src.inference data/raw/images/00000001_000.png
```
Results go to `results/metrics/`, and the notebooks turn them into figures.

## Notebooks
Thin notebooks over `src/`. Cells that need missing data or models say what to run instead of failing.
Regenerate them with `python scripts/make_notebooks.py`.

## Data sources
NIH ChestX-ray14 (Wang et al., 2017) from the Hugging Face copy `alkzar90/NIH-Chest-X-ray-dataset`. CheXmask v1.0.0 (Gaggion et al., 2024), CC-BY 4.0.

## Report
```powershell
python scripts/make_report_figures.py
python scripts/build_report.py   # writes report/report.docx; open it in Word and update the contents table
```
