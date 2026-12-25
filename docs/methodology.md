# Methodology and design decision

## 1. What Lecture 8 covers (CIT643, Prof. Walid Al-Atabany, 96 slides)

| Lecture method | Slides | Core idea | Parameters | In this project |
|---|---|---|---|---|
| Greylevel thresholding | 10-19 | object if `I(p) <= T` | `T` | `fixed_threshold` |
| Minimum within-group variance (the Otsu criterion) | 20-29 | `T* = argmin po(T) so²(T) + pb(T) sb²(T)` | none (256 candidates) | `otsu`, plus an `offset` we add for tuning |
| k-means | 30-62 | minimise `SSE = sum_i sum_{x in Ci} (x - ci)²` | `k`, initial centres, distance | `kmeans` |
| Mean shift | 63-89 | `m(x) = sum xi g(‖(x-xi)/h‖²) / sum g(·) - x` | bandwidth `h` | `meanshift` |
| Hierarchical clustering | 90-96 | bottom-up merging, cut the dendrogram | number of clusters or cut distance | `hierarchical` |

**Parameter selection in the lecture.** Minimise within-group variance for `T`; look at SSE against `k` and stop when it flattens (slides 48-50); use several random starts and keep the lowest SSE (slide 51); *try different numbers of clusters in a validation set and look at performance* (slide 60). For mean shift it only says that bandwidth selection "is not trivial" (slide 88).

**Not in the lecture.** Evaluation metrics (Dice, IoU), filtering, morphology, connected components, region growing, active contours, deep learning, and project requirements. Where used here, these are our additions.

| Added by the project | Why |
|---|---|
| Percentile windowing, CLAHE, Gaussian smoothing | clustering on intensity is sensitive to exposure and noise |
| Removing near-black air connected to the border before clustering | otherwise the darkest cluster is the air around the patient, not the lungs |
| Border clearing, opening/closing, two largest components, hole filling | clusters "don't have to be spatially coherent" (slide 59); air outside the body is as dark as lung |
| Grid / random / Bayesian (TPE) / evolutionary search | extends slide 60 from one parameter to 6-7 interacting ones |

Left out as unsuitable or unnecessary: colour features (X-rays have one channel), active contours and region growing (not in the lecture, and they need per-image initialisation).

## 2. What the dataset supports (measured from the NIH files)

112,120 images, 30,805 patients. The official train/val and test lists share no patients.

| Finding | Images | Patients | Only finding | Boxes |
|---|---|---|---|---|
| **Cardiomegaly** | 2,776 | 1,566 | 1,093 | 146 |
| **Effusion** | 13,317 | 4,275 | 3,955 | 153 |
| Pneumothorax | 5,302 | 1,487 | 2,194 | 98 |
| Pneumonia | 1,431 | 1,008 | 322 | 120 |
| No Finding | 60,361 | 24,907 | - | - |

- **There are no pixel masks.** Labels are image-level and text-mined from reports, so they contain errors.
- 984 boxes exist on 880 images, **all in the official test set**. They can test localisation but cannot train or tune it.
- A box is not a mask: it includes normal tissue around the finding.

**Second finding: effusion.** It has 9 times more images than pneumonia, more boxes, and a definable sign (blunted costophrenic angle). Pneumonia is a clinical diagnosis that often cannot be told from atelectasis or oedema on one film.

## 3. Decision: Option C (hybrid)

| Task | Type | Labels used | Method |
|---|---|---|---|
| Lungs and heart | supervised **anatomical segmentation** | CheXmask masks | lecture methods (lungs), U-Net, Attention U-Net |
| Cardiomegaly | **detection by measurement** | image label, for evaluation | cardiothoracic ratio (CTR) from the masks |
| Cardiomegaly, effusion | **image-level classification** | image labels | DenseNet-121 |
| Same two findings | **weakly supervised localisation** | none in training; boxes in testing | class activation maps |

A three-class "background / cardiomegaly / pneumonia" U-Net is rejected: no such masks exist, and filling boxes would teach the network rectangles. Cardiomegaly is also not a lesion. It is a heart that is too large relative to the chest, so segmenting the heart and measuring it is the direct approach: `CTR = max heart width / max thoracic width`, with more than 0.50 abnormal on an adult PA film.

### Limits to state in the report
1. **CheXmask masks were produced by a model (HybridGNet), not drawn by experts.** Test Dice measures agreement with that model. The independent check is heart-box IoU against the radiologist cardiomegaly boxes (137 of the 146 remain after the adults-only filter; 148 of 153 for effusion).
2. The CTR rule applies to PA films. AP films magnify the heart, so results are reported separately by view.
3. Thoracic width is approximated by the outer lung-field edges. Effusion can hide the lung base and bias it.
4. The subset is enriched with disease, so precision here does not transfer to a real clinic. AUC, sensitivity and specificity are less affected.
5. Lecture methods are evaluated on **lungs only**. The heart has the same grey level as the mediastinum, diaphragm and spine. `heart_intensity_ceiling` measures the best Dice any single intensity band could reach, even when chosen with the answer known.

## 4. Reusing FadLane

| Component | Verdict | Reason |
|---|---|---|
| `Unet` layout (5 levels, 2 convs, transposed-conv up, skips) | **reused**, ported to PyTorch | sound for organ-scale targets |
| Width 16-256, no BatchNorm, 3-channel 256x256 input | adapted | base 32, BatchNorm, 1 channel, any size divisible by 16 |
| One sigmoid output | replaced | 4 exclusive classes: softmax, given as logits |
| `Resunet`, `Resunetpp` | not used | one justified variant (Attention U-Net) is enough |
| Dice loss | adapted | per-class Dice + cross-entropy, computed in FP32 |
| `iou`, `dice_coef`, `f1` | **replaced** | the saved training log shows IoU up to 1.03 and Dice 1.0002, impossible values, so the inputs or shapes were wrong |
| `DataGenerator2D` | replaced | it shuffles `self.indexes` but reads `self.id`, so its shuffle has no effect and each batch always holds the same images; masks are resized with interpolation, which blurs labels |
| Notebook protocol | replaced | the validation generator points at the test-data path, which leaks test data into model selection |
| Trained weights | not used | road scenes, different framework and input |

## 5. Protocol

- Test = official NIH test list. Validation = 15% of the remaining patients. No patient is in two splits (asserted in code and tests).
- Normal images are matched to the PA/AP mix of the diseased ones, so a model cannot use the view as a shortcut.
- Segmentation uses one image per patient: 2,000 train / 300 validation / 500 test (upper limits, subject to mask quality RCA >= 0.7).
- Classical tuning uses 60 validation images, then checks 60 others. All thresholds come from validation. The test set is used once, at the end.
- Scores are computed per image, then averaged, with 95% confidence intervals from resampling patients.
- No horizontal flips: they would put the heart on the wrong side.

### Search methods

| Method | Good when | Weakness |
|---|---|---|
| Grid | 1-2 parameters | cost grows exponentially; 60 trials over 7 parameters cannot cover even 2 values each (128 combinations) |
| Random | few parameters matter | ignores what it has learnt |
| **Bayesian (TPE), recommended** | each trial is costly and parameters interact | can settle early on a local optimum |
| Evolutionary | large budgets, rough objectives | needs many trials |

The recommendation is a prior expectation. `scripts/optimize_classical.py` compares all four at the same maximum budget on k-means, and the report should follow what that shows.

## References
- N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. SMC*, 1979.
- D. Comaniciu, P. Meer, "Mean shift: a robust approach toward feature space analysis," *IEEE TPAMI*, 2002.
- O. Ronneberger, P. Fischer, T. Brox, "U-Net," *MICCAI*, 2015.
- O. Oktay et al., "Attention U-Net," arXiv:1804.03999, 2018.
- X. Wang et al., "ChestX-ray8," *CVPR*, 2017.
- N. Gaggion et al., "CheXmask," *Scientific Data* 11:511, 2024, doi:10.1038/s41597-024-03358-1.
- G. Huang et al., "Densely connected convolutional networks," *CVPR*, 2017.
- B. Zhou et al., "Learning deep features for discriminative localization," *CVPR*, 2016.
- J. Bergstra, Y. Bengio, "Random search for hyper-parameter optimization," *JMLR*, 2012.
- T. Akiba et al., "Optuna," *KDD*, 2019.
