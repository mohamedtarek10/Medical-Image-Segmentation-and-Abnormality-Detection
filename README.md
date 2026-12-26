# Medical Image Segmentation and Abnormality Detection in chest X-rays

Segments the lungs and heart with traditional methods and with U-Net. The Lecture 8 clustering methods find the lungs. A graph cut with an average shape, which is not from the lecture, finds the lungs and the heart. U-Net has a switch that turns attention gates on or off, so the two versions can be compared.
Then detects a possibly enlarged heart (cardiomegaly) by measuring heart width / chest width, with every method. No second network is needed.
Design, lecture mapping and limits: [docs/methodology.md](docs/methodology.md).

**Status: lecture methods, the graph cut and the U-Net with attention are scored on the 500 test images (`results/metrics/`). Mean Dice: lungs 0.943, heart 0.911 with U-Net and attention; lungs 0.687 with the best lecture method (Otsu, tuned); lungs 0.794, heart 0.758 with the graph cut. The plain U-Net is not trained yet. Enlarged heart on PA test images: AUC 0.811 with U-Net and attention, 0.693 with the graph cut, 0.649 with Otsu, the lecture method chosen on validation images.** Research code, not a medical device.

## Structure
The layout follows [FadLane](https://github.com/mohamedtarek10/FadLane), in PyTorch.

| File or folder | Content |
|---|---|
| `Models.py` | `Unet`, with `attention=True` or `False`, and `build_model()` |
| `DataGenerator2D.py` | loads images and masks, augmentation |
| `Evaluation_matrices.py` | Dice, IoU and other metrics, `dice_coef_loss` |
| `DATA ORGANIZER/` | download and prepare the data |
| `ModelWeights_Normal/` | trained weights and training logs |
| `lung heart segmentation_Unet.ipynb` | build, train and view U-Net, with live metrics; `ATTENTION` is the switch |
| `testing.ipynb` | all methods on the test set |
| `dataset analysis.ipynb`, `traditional segmentation.ipynb` | data, and the lecture methods |
| `Traditional_segmentation.py`, `Parameter_optimization.py`, `Optimize_traditional.py`, `Confirm_traditional.py` | lecture methods and their tuning |
| `Graph_cut.py` | average shape and graph cut: lungs and heart together, without a neural network |
| `Heart_size.py`, `abnormality detection_Heart size.ipynb` | detection of an enlarged heart, U-Net and traditional |
| `Train.py`, `Evaluate.py`, `Inference.py` | command-line programs |
| `Annotations.py`, `Preprocessing.py`, `Visualization.py`, `Utils.py` | shared helpers |
| `data/unused/` | data that the project does not need; kept on the original computer only, not in Git |
| `configs/`, `data/`, `results/`, `report/`, `docs/`, `tests/` | settings, data, outputs, report, notes, tests |

```python
from Models import Unet
unet = Unet()                  # or Unet(attention=True)
model = unet.build_model()
```

## Setup (run everything from this folder)
Uses the existing conda environment `torch` (Python 3.11, PyTorch with CUDA).
```powershell
conda activate torch
python -m pip install -r requirements.txt
python -m pytest -q
```

## Run the project in notebooks (recommended)
Open this folder in VS Code, open a notebook, choose the `torch` kernel and click **Run All**. Use them in this order:

| Step | Notebook | What it does |
|---|---|---|
| 1 | `dataset analysis.ipynb` | Checks the data. Set `PREPARE = True` once to download and prepare it. |
| 2 | `traditional segmentation.ipynb` | Lecture methods and their tuned results, then the graph cut. Set `TUNE = True` or `TUNE_GRAPH = True` only to repeat the tuning. |
| 3 | `lung heart segmentation_Unet.ipynb` | Trains U-Net with a live progress line and training and validation metrics. The curves appear when training finishes or is paused. Run it with `ATTENTION = False`, then change it to `True` and run it again. |
| 4 | `testing.ipynb` | Scores every finished method on the test images and compares them. |
| 5 | `abnormality detection_Heart size.ipynb` | Detects an enlarged heart from its size, with U-Net, the graph cut and the lecture methods, and compares them. |

- **Training starts when you run notebook 3.** To pause, press the stop button. Run the cell again to continue from the last finished epoch.
- Keep the notebook open and the computer awake while it trains, and train one version at a time.
- To start a version again from zero, first move its folder out of `ModelWeights_Normal/`.
- `python Make_notebooks.py` rebuilds all notebooks and discards edits and outputs in them. Add a name, such as `"testing"`, to rebuild only that one.

The sections below do the same work from a terminal.

## Data
```powershell
python "DATA ORGANIZER/download_data.py" images     # 2,800 X-rays, about 1.1 GB, resumes if interrupted
python "DATA ORGANIZER/download_data.py" masks      # 2.2 GB, checked against PhysioNet's SHA-256
python "DATA ORGANIZER/prepare_data.py"             # 512 px images, masks, data audit
```
The images and their split (2,000 train, 300 validation, 500 test, one image per patient) are listed in `data/processed/manifest.csv`, with the NIH cardiomegaly label of each.
If you already have the Kaggle copy, put the PNG files in `data/raw/images/` and skip `images`.

## Experiments
```powershell
python Optimize_traditional.py                      # lecture methods, tuned on validation
python Confirm_traditional.py                       # default and tuned, scored on held-back validation images
python Graph_cut.py                                 # graph cut, settings chosen on validation
python Train.py --limit 64 --epochs 1 --out ModelWeights_Normal/bench   # check memory and speed first
python Train.py                                     # plain U-Net
python Train.py --attention                         # U-Net with attention gates
```
Each epoch prints training and validation loss and Dice, images per second and GPU memory, and updates `log.csv` in `ModelWeights_Normal/unet/` or `ModelWeights_Normal/unet_attention/`. Add `--resume` to continue an interrupted run. Settings are in `configs/`.

If memory runs out, lower `batch_size` and raise `accumulate` in `configs/training.yaml`.

## Evaluation
```powershell
python Evaluate.py traditional
python Evaluate.py graph_cut
python Evaluate.py unet
python Evaluate.py unet --attention
python Heart_size.py unet --attention               # enlarged heart, from the U-Net masks
python Heart_size.py traditional                    # enlarged heart, from the lecture methods
python Heart_size.py graph_cut                      # enlarged heart, from the graph cut masks
python Inference.py data/raw/images/00000001_000.png
```
Results go to `results/metrics/`, and `testing.ipynb` turns them into figures. That notebook can also run the scoring itself.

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
| `python "DATA ORGANIZER/download_data.py" images` | Downloads the 2,800 X-rays listed in the manifest (about 1.1 GB) into `data/raw/images/`. Skips the ones you already have. |
| `python "DATA ORGANIZER/download_data.py" masks` | Downloads the CheXmask lung and heart masks (2.2 GB) as one CSV file and checks that it is not damaged. |
| `python "DATA ORGANIZER/prepare_data.py"` | Shrinks the X-rays to 512 px, turns the CSV into mask images, and checks for missing, corrupt or duplicate files. |

### Lecture method commands
| Command | What it does |
|---|---|
| `python Optimize_traditional.py` | Searches for the best settings of fixed threshold, Otsu, k-means, mean shift and hierarchical clustering on 60 validation images, then scores them on 60 others. Replaces `classical_best.json` and `classical_search.json` in `results/metrics/`. |
| `python Optimize_traditional.py --methods kmeans otsu` | The same for the named methods only. The saved results will then contain only those methods. |
| `python Confirm_traditional.py` | Compares default and tuned settings on the 60 held-back validation images, with confidence intervals. Writes `classical_confirm.json`. |

Options of `Optimize_traditional.py`: `--budget 60` is the number of settings tried per search, `--n 60` the number of images, `--workers 6` the number of parallel processes.

### Graph cut commands
| Command | What it does |
|---|---|
| `python Graph_cut.py` | Tries 48 settings on 60 validation images, checks the best one on the other 240 and writes `graph_cut_best.json`. Takes about 5 minutes. The average shape is built from the training masks the first time and kept in `data/processed/average_shape.npz`. |
| `python Graph_cut.py data/raw/images/00000001_000.png` | Segments the lungs and heart of one X-ray, saves a coloured overlay in `results/predictions/` and prints the heart ratio. |

### Training commands
| Command | What it does |
|---|---|
| `python Train.py --limit 64 --epochs 1 --out ModelWeights_Normal/bench` | Quick check: trains on 64 images for one pass to show speed and memory use. Its scores mean nothing. |
| `python Train.py` | Trains the plain U-Net to outline the right lung, left lung and heart. Saves in `ModelWeights_Normal/unet/`. |
| `python Train.py --attention` | Trains the same U-Net with attention gates on. Saves in `ModelWeights_Normal/unet_attention/`. |
| `python Train.py --resume` | Continues an interrupted run from its last finished epoch. Add `--attention` for that version. |

Each run saves its weights and `log.csv`, and stops early when the validation score stops improving. Without `--resume`, a new run replaces the earlier one.

### Evaluation commands
These score on the test images and write to `results/metrics/`.

| Command | What it does | Train first |
|---|---|---|
| `python Evaluate.py traditional` | Scores the lecture methods on the lungs (Dice, IoU, precision, recall), with default and tuned settings. | - |
| `python Evaluate.py graph_cut` | Scores the graph cut on the lungs and heart, and the average shape alone for comparison. Takes a minute or two. | - |
| `python Evaluate.py unet` | Scores the plain U-Net's lung and heart masks the same way. | `python Train.py` |
| `python Evaluate.py unet --attention` | Scores the U-Net with attention gates. | `python Train.py --attention` |
| `python Heart_size.py unet --attention` | Measures heart width / chest width on the U-Net masks, chooses the cut-off on validation images and scores the detection of enlarged hearts on the test images. Leave out `--attention` for the plain U-Net. | `python Train.py --attention` |
| `python Heart_size.py traditional` | The same with the five lecture methods. The heart width is estimated from the gap between the lungs. Takes about a minute. | - |
| `python Heart_size.py graph_cut` | The same with the graph cut. The heart width is measured on its heart mask. Takes a few minutes. | - |
| `python Inference.py data/raw/images/00000001_000.png` | Segments one X-ray, saves its mask and a coloured overlay in `results/predictions/`, and prints how much of the image each organ covers and the heart ratio. Add `--attention` to use that version. | `python Train.py` |

### Notebook and report commands
| Command | What it does |
|---|---|
| `python Make_notebooks.py` | Rebuilds all five notebooks and discards any edits made in them. |
| `python report/make_report_figures.py` | Redraws the report's figures in `report/figures/`. |
| `python report/build_report.py` | Writes `report/report.docx` again from the saved results and figures. Replaces any edits made in Word. |

`report/docx_lib.py` is used by `build_report.py` and is not run by itself.

### Modules
The other files import these. Each command below shows the module working on its own.

`Models.py`: number of parameters with the attention switch off and on
```powershell
python -c "from Models import Unet; [print('attention', a, sum(p.numel() for p in Unet(attention=a).build_model().parameters())) for a in (False, True)]"
```
`DataGenerator2D.py`: load one training image and its mask
```powershell
python -c "import pandas as pd; from DataGenerator2D import DataGenerator2D; d = DataGenerator2D(pd.read_csv('data/processed/manifest.csv'), 'data/processed/img512', 'data/processed/masks'); print(len(d), d[0]['image'].shape, d[0]['mask'].unique())"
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
`Annotations.py`: decode a small run-length mask
```powershell
python -c "from Annotations import rle_decode; print(rle_decode('1 2 5 1', (2, 4)))"
```
`Preprocessing.py`: contrast enhancement of one X-ray, saved to `results/predictions/clahe.png`
```powershell
python -c "from pathlib import Path; from Preprocessing import clahe, read_gray, window, write_png; Path('results/predictions').mkdir(parents=True, exist_ok=True); write_png('results/predictions/clahe.png', clahe(window(read_gray('data/processed/img512/00000001_000.png'))))"
```
`Visualization.py`: X-ray with its lung and heart mask, saved to `results/predictions/example.png`
```powershell
python -c "import pandas as pd; from Preprocessing import read_gray; import Visualization as V; n = pd.read_csv('data/processed/manifest.csv').image[0]; x = read_gray('data/processed/img512/' + n); print(V.panels([[x, (x, read_gray('data/processed/masks/' + n))]], ['X-ray', 'reference mask'], 'example', root='results/predictions'))"
```
`Utils.py`: print the training settings
```powershell
python -c "from Utils import load_yaml; print(load_yaml('configs/training.yaml'))"
```

### Notebooks
Open them in VS Code with the `torch` kernel, or install Jupyter once with `python -m pip install notebook` and use these commands. Each one opens the notebook in your browser.

| Command | What the notebook shows |
|---|---|
| `python -m notebook "dataset analysis.ipynb"` | The patient split, file checks, organ sizes, preprocessing and augmentation examples |
| `python -m notebook "traditional segmentation.ipynb"` | The lecture methods on real X-rays, the results of their tuning, and the graph cut |
| `python -m notebook "lung heart segmentation_Unet.ipynb"` | U-Net: build, train, training curves, scores and example predictions. Set `ATTENTION` to choose the version. |
| `python -m notebook "testing.ipynb"` | All methods compared on the test set, with good and bad cases |
| `python -m notebook "abnormality detection_Heart size.ipynb"` | Enlarged-heart detection: scores, comparison and examples with the measured widths drawn |

### Tests
These check that the code works. They do not measure how accurate the models are.

| Command | What it does |
|---|---|
| `python -m pytest -q` | Runs all tests. |
| `python -m pytest -q tests/test_core.py` | Checks the metrics, mask decoding, lecture methods and patient split. |
| `python -m pytest -q tests/test_models.py` | Checks U-Net with the switch off and on, the loss and augmentation. |
| `python -m pytest -q tests/test_optimization.py` | Checks the four search strategies. Skipped if `optuna` is missing. |
| `python -m pytest -q tests/test_heart_size.py` | Checks the heart ratio, the gap between the lungs and the choice of cut-off on made-up masks. |
| `python -m pytest -q tests/test_graph_cut.py` | Checks that the graph cut finds the cheapest labelling on tiny images, and lungs and heart in a made-up chest. |
| `python -m pytest -q tests/test_pipeline.py` | Runs training, resuming, evaluation and figures on small made-up images. |

## Data sources
NIH ChestX-ray14 (Wang et al., 2017) from the Hugging Face copy `alkzar90/NIH-Chest-X-ray-dataset`. CheXmask v1.0.0 (Gaggion et al., 2024), CC-BY 4.0.

## Report
```powershell
python report/make_report_figures.py
python report/build_report.py   # writes report/report.docx; open it in Word and update the contents table
```
