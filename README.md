# Medical Image Segmentation and Abnormality Detection (chest X-ray)

Lung and heart segmentation with the Lecture 8 clustering methods and U-Net, then cardiomegaly and effusion detection.
Design, lecture mapping and limits: [docs/methodology.md](docs/methodology.md).

**Status: lecture methods tuned on validation images (`results/metrics/classical_confirm.json`). No network trained and no test-set results yet.** Research code, not a medical device.

## Structure
The layout follows [FadLane](https://github.com/mohamedtarek10/FadLane), in PyTorch.

| File or folder | Content |
|---|---|
| `Models.py` | `Unet`, `AttentionUnet`, `Densenet`; each has `build_model()` |
| `DataGenerator2D.py` | loads images and masks, augmentation |
| `Evaluation_matrices.py` | Dice, IoU and other metrics, `dice_coef_loss` |
| `DATA ORGANIZER/` | download and prepare the data |
| `ModelWeights_Normal/` | trained weights and training logs |
| `lung heart segmentation_Unet.ipynb`, `lung heart segmentation_AttentionUnet.ipynb`, `abnormality detection_Densenet.ipynb` | one notebook per model |
| `testing.ipynb` | all models on the test set |
| `dataset analysis.ipynb`, `traditional segmentation.ipynb` | data, and the lecture methods |
| `Traditional_segmentation.py`, `Parameter_optimization.py`, `Optimize_traditional.py`, `Confirm_traditional.py` | lecture methods and their tuning |
| `Train.py`, `Evaluate.py`, `Inference.py` | command-line programs |
| `Annotations.py`, `Preprocessing.py`, `Visualization.py`, `Utils.py` | shared helpers |
| `configs/`, `data/`, `results/`, `report/`, `docs/`, `tests/` | settings, data, outputs, report, notes, tests |

```python
from Models import Unet
unet = Unet()
model = unet.build_model()
```

## Setup (run everything from this folder)
Uses the existing conda environment `torch` (Python 3.11, PyTorch with CUDA).
```powershell
conda activate torch
python -m pip install -r requirements.txt
python -m pytest -q
```

## Data
```powershell
python "DATA ORGANIZER/download_data.py" metadata   # 11 MB
python "DATA ORGANIZER/download_data.py" images     # about 4 GB, resumes if interrupted
python "DATA ORGANIZER/download_data.py" masks      # 2.2 GB, checked against PhysioNet's SHA-256
python "DATA ORGANIZER/prepare_data.py"             # 512 px cache, masks, data audit
```
The image list `data/processed/manifest.csv` is in the repository; `download_data.py manifest` rebuilds it.
If you already have the Kaggle copy, put the PNG files in `data/raw/images/` and skip `images`.

## Experiments
```powershell
python Optimize_traditional.py                      # lecture methods, tuned on validation
python Confirm_traditional.py                       # default and tuned, scored on held-back validation images
python Train.py --exp unet --limit 64 --epochs 1 --out ModelWeights_Normal/bench   # check memory and speed first
python Train.py --exp unet                          # baseline U-Net
python Train.py --exp attention_unet                # improved U-Net
python Train.py --exp classifier                    # image-level classifier
```
Each epoch prints loss, score, images per second and GPU memory, and updates `ModelWeights_Normal/<exp>/log.csv`. Add `--resume` to continue an interrupted run. Settings are in `configs/`.

If memory runs out, lower `batch_size` and raise `accumulate` in `configs/training.yaml`.

## Evaluation
```powershell
python Evaluate.py traditional
python Evaluate.py seg --exp unet
python Evaluate.py seg --exp attention_unet
python Evaluate.py ctr --exp unet
python Evaluate.py cls
python Evaluate.py loc
python Inference.py data/raw/images/00000001_000.png
```
Results go to `results/metrics/`, and `testing.ipynb` turns them into figures.

## Notebooks
Use the `torch` kernel. Cells that need missing data or models say what to run instead of failing. Training in a notebook is off until you set `TRAIN = True`.
`python Make_notebooks.py` rebuilds all notebooks and discards edits made in them.

## Run command for every file
Run from this folder with `conda activate torch`. The sections above give the order to use them in.

### Programs
| File | Command | Needs |
|---|---|---|
| `DATA ORGANIZER/download_data.py` | `python "DATA ORGANIZER/download_data.py" metadata` (or `manifest`, `images`, `masks`) | internet |
| `DATA ORGANIZER/prepare_data.py` | `python "DATA ORGANIZER/prepare_data.py"` | downloaded data |
| `Optimize_traditional.py` | `python Optimize_traditional.py` (options: `--methods kmeans otsu`, `--budget 60`, `--n 60`) | prepared data |
| `Confirm_traditional.py` | `python Confirm_traditional.py` | tuning results |
| `Train.py` | `python Train.py --exp unet` (or `attention_unet`, `classifier`; add `--resume` to continue) | prepared data |
| `Evaluate.py` | `python Evaluate.py seg --exp unet` (or `traditional`, `ctr --exp unet`, `cls`, `loc`) | trained model, except `traditional` |
| `Inference.py` | `python Inference.py data/raw/images/00000001_000.png --seg unet` | trained model |
| `Make_notebooks.py` | `python Make_notebooks.py` (replaces all notebooks) | - |
| `report/make_report_figures.py` | `python report/make_report_figures.py` | downloaded data, tuning results |
| `report/build_report.py` | `python report/build_report.py` (replaces `report/report.docx`) | figures, tuning results |

`report/docx_lib.py` is used by `build_report.py` and is not run by itself.

### Modules
The other files import these. Each command below shows the module working on its own.

`Models.py`: size of each network
```powershell
python -c "from Models import Unet, AttentionUnet, Densenet; [print(m.__name__, sum(p.numel() for p in m().build_model().parameters())) for m in (Unet, AttentionUnet)]; print('Densenet', sum(p.numel() for p in Densenet(pretrained=False).build_model().parameters()))"
```
`DataGenerator2D.py`: load one training image and its mask
```powershell
python -c "import pandas as pd; from DataGenerator2D import DataGenerator2D; d = DataGenerator2D(pd.read_csv('data/processed/seg_manifest.csv'), 'data/processed/img512', 'data/processed/masks'); print(len(d), d[0]['image'].shape, d[0]['mask'].unique())"
```
`Evaluation_matrices.py`: Dice, IoU, precision and recall of two small masks
```powershell
python -c "from Evaluation_matrices import seg_scores; print(seg_scores([[1, 1, 0, 0]], [[0, 1, 1, 0]]))"
```
`Traditional_segmentation.py`: every lecture method, default settings, on one X-ray (share of the image marked as lung)
```powershell
python -c "from Preprocessing import read_gray; from Traditional_segmentation import METHODS, segment_lungs; x = read_gray('data/processed/img512/00000001_000.png'); [print(m, round(float(segment_lungs(x, m, {}).mean()), 3)) for m in METHODS]"
```
`Parameter_optimization.py`: search range of every parameter
```powershell
python -c "from Parameter_optimization import SPACES, space; [print(m, space(m)) for m in SPACES]"
```
`Annotations.py`: images in the official train and test lists
```powershell
python -c "from Annotations import load_metadata; print(load_metadata('data/annotations').official.value_counts())"
```
`Preprocessing.py`: contrast enhancement of one X-ray, saved to `results/predictions/clahe.png`
```powershell
python -c "from pathlib import Path; from Preprocessing import clahe, read_gray, window, write_png; Path('results/predictions').mkdir(parents=True, exist_ok=True); write_png('results/predictions/clahe.png', clahe(window(read_gray('data/processed/img512/00000001_000.png'))))"
```
`Visualization.py`: X-ray with its lung and heart mask, saved to `results/predictions/example.png`
```powershell
python -c "import pandas as pd; from Preprocessing import read_gray; import Visualization as V; n = pd.read_csv('data/processed/seg_manifest.csv').image[0]; x = read_gray('data/processed/img512/' + n); print(V.panels([[x, (x, read_gray('data/processed/masks/' + n))]], ['X-ray', 'reference mask'], 'example', root='results/predictions'))"
```
`Utils.py`: print the training settings
```powershell
python -c "from Utils import load_yaml; print(load_yaml('configs/training.yaml'))"
```

### Notebooks
Open them in VS Code with the `torch` kernel, or install Jupyter once with `python -m pip install notebook` and run:
```powershell
python -m notebook "dataset analysis.ipynb"
python -m notebook "traditional segmentation.ipynb"
python -m notebook "lung heart segmentation_Unet.ipynb"
python -m notebook "lung heart segmentation_AttentionUnet.ipynb"
python -m notebook "abnormality detection_Densenet.ipynb"
python -m notebook "testing.ipynb"
```

### Tests
```powershell
python -m pytest -q                              # all
python -m pytest -q tests/test_core.py           # metrics and lecture methods
python -m pytest -q tests/test_models.py         # networks and loss
python -m pytest -q tests/test_optimization.py   # parameter search, needs optuna
python -m pytest -q tests/test_pipeline.py       # training and evaluation on synthetic data
```

## Data sources
NIH ChestX-ray14 (Wang et al., 2017) from the Hugging Face copy `alkzar90/NIH-Chest-X-ray-dataset`. CheXmask v1.0.0 (Gaggion et al., 2024), CC-BY 4.0.

## Report
```powershell
python report/make_report_figures.py
python report/build_report.py   # writes report/report.docx; open it in Word and update the contents table
```
