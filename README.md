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

### Setup commands
| Command | What it does |
|---|---|
| `conda activate torch` | Switches the terminal to the environment that has PyTorch. Do this first in every new terminal. |
| `python -m pip install -r requirements.txt` | Installs any missing packages. Needed once. |

### Data commands
| Command | What it does |
|---|---|
| `python "DATA ORGANIZER/download_data.py" metadata` | Downloads the NIH labels, the radiologists' boxes and the official train/test lists (11 MB) into `data/annotations/`. |
| `python "DATA ORGANIZER/download_data.py" manifest` | Chooses the 9,925 X-rays to use and splits them by patient into train, validation and test. Writes `data/processed/manifest.csv`. Optional, because that file is already in the repository. |
| `python "DATA ORGANIZER/download_data.py" images` | Downloads those X-rays (about 4 GB) into `data/raw/images/`. Skips the ones you already have. |
| `python "DATA ORGANIZER/download_data.py" masks` | Downloads the CheXmask lung and heart masks (2.2 GB) as one CSV file and checks that it is not damaged. |
| `python "DATA ORGANIZER/prepare_data.py"` | Shrinks the X-rays to 512 px, turns the CSV into mask images, picks the segmentation images, and checks for missing, corrupt or duplicate files. |

### Lecture method commands
| Command | What it does |
|---|---|
| `python Optimize_traditional.py` | Searches for the best settings of fixed threshold, Otsu, k-means, mean shift and hierarchical clustering on 60 validation images, then scores them on 60 others. Replaces `classical_best.json` and `classical_search.json` in `results/metrics/`. |
| `python Optimize_traditional.py --methods kmeans otsu` | The same for the named methods only. The saved results will then contain only those methods. |
| `python Confirm_traditional.py` | Compares default and tuned settings on the 60 held-back validation images, with confidence intervals. Writes `classical_confirm.json`. |

Options of `Optimize_traditional.py`: `--budget 60` is the number of settings tried per search, `--n 60` the number of images, `--workers 6` the number of parallel processes.

### Training commands
| Command | What it does |
|---|---|
| `python Train.py --exp unet --limit 64 --epochs 1 --out ModelWeights_Normal/bench` | Quick check: trains on 64 images for one pass to show speed and memory use. Its scores mean nothing. |
| `python Train.py --exp unet` | Trains U-Net to outline the right lung, left lung and heart. |
| `python Train.py --exp attention_unet` | Trains Attention U-Net on the same task, to compare with U-Net. |
| `python Train.py --exp classifier` | Trains DenseNet-121 to say whether an X-ray shows cardiomegaly or effusion. |
| `python Train.py --exp unet --resume` | Continues an interrupted run from its last finished epoch. Works for all three models. |

Each run saves its weights and `log.csv` in `ModelWeights_Normal/<exp>/`, and stops early when the validation score stops improving. Without `--resume`, a new run replaces the earlier one.

### Evaluation commands
These score on the test images and write to `results/metrics/`.

| Command | What it does | Train first |
|---|---|---|
| `python Evaluate.py traditional` | Scores the lecture methods on the lungs (Dice, IoU, precision, recall), with default and tuned settings. | - |
| `python Evaluate.py seg --exp unet` | Scores U-Net's lung and heart masks the same way. | `unet` |
| `python Evaluate.py seg --exp attention_unet` | Scores Attention U-Net's masks. | `attention_unet` |
| `python Evaluate.py ctr --exp unet` | Measures heart width divided by chest width from the masks, and tests how well that detects cardiomegaly. | `unet` |
| `python Evaluate.py cls` | Tests how well the classifier detects cardiomegaly and effusion (AUC, sensitivity, specificity). | `classifier` |
| `python Evaluate.py loc` | Checks whether the classifier's heatmaps point to the area the radiologists boxed. | `classifier` |
| `python Inference.py data/raw/images/00000001_000.png` | Runs one X-ray: saves its mask and a coloured overlay in `results/predictions/`, and prints the heart/chest ratio, plus disease probabilities if the classifier is trained. Add `--seg attention_unet` to use the other network. | `unet` |

### Notebook and report commands
| Command | What it does |
|---|---|
| `python Make_notebooks.py` | Rebuilds all six notebooks and discards any edits made in them. |
| `python report/make_report_figures.py` | Redraws the report's figures in `report/figures/`. |
| `python report/build_report.py` | Writes `report/report.docx` again from the saved results and figures. Replaces any edits made in Word. |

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
Open them in VS Code with the `torch` kernel, or install Jupyter once with `python -m pip install notebook` and use these commands. Each one opens the notebook in your browser.

| Command | What the notebook shows |
|---|---|
| `python -m notebook "dataset analysis.ipynb"` | Label counts, the patient split, radiologists' boxes, preprocessing and augmentation examples |
| `python -m notebook "traditional segmentation.ipynb"` | The lecture methods on real X-rays, and the results of their tuning |
| `python -m notebook "lung heart segmentation_Unet.ipynb"` | U-Net: build, train, training curves, scores and example predictions |
| `python -m notebook "lung heart segmentation_AttentionUnet.ipynb"` | The same for Attention U-Net |
| `python -m notebook "abnormality detection_Densenet.ipynb"` | The classifier: build, train, training curves, example predictions with heatmaps |
| `python -m notebook "testing.ipynb"` | All methods compared on the test set, with good and bad cases |

### Tests
These check that the code works. They do not measure how accurate the models are.

| Command | What it does |
|---|---|
| `python -m pytest -q` | Runs all tests. |
| `python -m pytest -q tests/test_core.py` | Checks the metrics, mask decoding, lecture methods and patient split. |
| `python -m pytest -q tests/test_models.py` | Checks the networks, the loss and augmentation. |
| `python -m pytest -q tests/test_optimization.py` | Checks the four search strategies. Skipped if `optuna` is missing. |
| `python -m pytest -q tests/test_pipeline.py` | Runs training, resuming, evaluation and figures on small made-up images. |

## Data sources
NIH ChestX-ray14 (Wang et al., 2017) from the Hugging Face copy `alkzar90/NIH-Chest-X-ray-dataset`. CheXmask v1.0.0 (Gaggion et al., 2024), CC-BY 4.0.

## Report
```powershell
python report/make_report_figures.py
python report/build_report.py   # writes report/report.docx; open it in Word and update the contents table
```
