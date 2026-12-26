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

Left out as unsuitable or unnecessary: colour features (X-rays have one channel), active contours and region growing (not in the lecture, and they need per-image initialisation). A graph cut was added although it is not in the lecture, because no lecture method can find the heart (section 3).

## 2. Data

2,800 frontal chest X-rays from NIH ChestX-ray14, one per patient: 2,000 train / 300 validation / 500 test. Adults only. The list is `data/processed/manifest.csv`.

- NIH provides **no pixel masks**. The reference masks of the right lung, left lung and heart come from CheXmask.
- Test images come from the official NIH test list.
- The images are **not a random sample**. They were drawn from a larger group in which X-rays with a reported finding are over-represented: 44% are labelled "No Finding", against 54% of the whole dataset.

## 3. Decision

| Target | Methods | Reference |
|---|---|---|
| Lungs | five lecture methods, U-Net | CheXmask |
| Right lung, left lung, heart | graph cut with an average shape; U-Net with the attention switch off or on | CheXmask |
| Enlarged heart (cardiomegaly) | heart width / chest width, from every method | NIH label |

U-Net is one model with a switch. `Unet(attention=True)` adds attention gates to the skip connections and changes nothing else, so the comparison isolates the gates.

### Limits to state in the report
1. **CheXmask masks were produced by a model (HybridGNet), not drawn by experts.** Test Dice measures agreement with that model, and there is no independent human check.
2. AP films magnify the heart, so results are also reported by view.
3. Lecture methods are evaluated on **lungs only**. The heart has the same grey level as the mediastinum, diaphragm and spine. `heart_intensity_ceiling` measures the best Dice any single intensity band could reach, even when chosen with the answer known (0.43 on 60 validation images). U-Net can outline the heart (test Dice 0.911) because it also learns shape and position from the reference masks. The graph cut below can too, for the same reason.

### Graph cut with an average shape

Traditional, but **not from Lecture 8**. Labels right lung, left lung, heart and background together by minimising

`sum_p [-log P_p(f_p) - w log H_p(f_p)] + s * sum_{p,q} v_pq [f_p != f_q]`

- `P`: average of the 2,000 training masks. `H`: grey levels of each organ in this X-ray. `v`: strong link between similar neighbours, weak across an edge.
- Solved by alpha-expansion (exact for two labels, approximate for four). The shape is then moved part of the way to the lungs that were found, and the cut is repeated.
- Settings: 48 combinations on the 60 tuning images, best mean of lung and heart Dice (`w` 2, `s` 50, move 0.3). On the other 240 validation images: lungs 0.843, heart 0.806.
- Test: lungs 0.794, heart 0.758. The average shape alone gives 0.730 and 0.712, so much of the score comes from hearts being in a similar place in most people.
- It pulls hearts towards the average size, which limits it for detection: PA AUC 0.693 (0.617-0.764), not clearly better than Otsu (difference 0.044, 95% CI -0.061 to 0.151).

### Abnormality detection: enlarged heart

Cardiothoracic ratio = heart width / widest chest width. It is usually called enlarged above about 0.5 on a PA (standing) X-ray. No second network is trained.

| | Heart width | Chest width |
|---|---|---|
| U-Net, graph cut | widest extent of the heart mask | outer edges of the two lungs |
| Lecture methods | **widest gap between the two lungs** in a band of rows, because they cannot outline the heart | the same |

- **Band of rows** (traditional only): chosen on 300 training images by rank correlation with the ratio of the reference masks. Disease labels are not used.
- **Cut-off**: highest sensitivity + specificity on validation images, separately for PA and AP. The usual 0.5 is reported too.
- An X-ray that cannot be measured counts as "not detected".
- PA is the main result. AP films magnify the heart.

Test results, attention U-Net against Otsu (the lecture method with the best PA validation AUC):

| View | Method | AUC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|---|
| PA (50 of 233 enlarged) | U-Net | 0.811 (0.751-0.871) | 0.92 | 0.52 |
| | Otsu | 0.649 (0.561-0.728) | 0.62 | 0.52 |
| AP (60 of 267 enlarged) | U-Net | 0.736 (0.666-0.802) | 0.62 | 0.70 |
| | Otsu | 0.543 (0.458-0.630) | 0.33 | 0.77 |

The PA difference in AUC is 0.16 (95% CI 0.08-0.25, same patients resampled for both).

- **Better masks would not help much**: the reference masks give an AUC of 0.797 on PA, about the same as U-Net. The limit is the ratio itself and the labels, which NIH extracted automatically from reports.
- **The gap measurement is sound, the lecture masks are not**: on reference lung masks it correlates 0.76 with the true ratio, on lecture-method masks 0.13-0.34 (training images).
- **Many false alarms**: 88 of the 183 PA images without the label were flagged by U-Net.
- Enlarged hearts are more common here (22% of the test images) than in the full dataset, so precision would be lower in practice.

## 4. Reusing FadLane

| Component | Verdict | Reason |
|---|---|---|
| `Unet` layout (5 levels, 2 convs, transposed-conv up, skips) | **reused**, ported to PyTorch | sound for organ-scale targets |
| Width 16-256, no BatchNorm, 3-channel 256x256 input | adapted | base 32, BatchNorm, 1 channel, any size divisible by 16 |
| One sigmoid output | replaced | 4 exclusive classes: softmax, given as logits |
| `Resunet`, `Resunetpp` | not used | one justified change (the attention switch) is enough |
| Dice loss | adapted | per-class Dice + cross-entropy, computed in FP32 |
| `iou`, `dice_coef`, `f1` | **replaced** | the saved training log shows IoU up to 1.03 and Dice 1.0002, impossible values, so the inputs or shapes were wrong |
| `DataGenerator2D` | replaced | it shuffles `self.indexes` but reads `self.id`, so its shuffle has no effect and each batch always holds the same images; masks are resized with interpolation, which blurs labels |
| Notebook protocol | replaced | the validation generator points at the test-data path, which leaks test data into model selection |
| Trained weights | not used | road scenes, different framework and input |

## 5. Protocol

- Test = official NIH test list. Validation images come from other patients. No patient is in two splits (asserted in code and tests).
- One image per patient, with mask quality RCA >= 0.7.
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

The recommendation is a prior expectation. `Optimize_traditional.py` compares all four at the same maximum budget on k-means, and the report should follow what that shows.

## References
- N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. SMC*, 1979.
- D. Comaniciu, P. Meer, "Mean shift: a robust approach toward feature space analysis," *IEEE TPAMI*, 2002.
- O. Ronneberger, P. Fischer, T. Brox, "U-Net," *MICCAI*, 2015.
- O. Oktay et al., "Attention U-Net," arXiv:1804.03999, 2018.
- X. Wang et al., "ChestX-ray8," *CVPR*, 2017.
- N. Gaggion et al., "CheXmask," *Scientific Data* 11:511, 2024, doi:10.1038/s41597-024-03358-1.
- J. Bergstra, Y. Bengio, "Random search for hyper-parameter optimization," *JMLR*, 2012.
- Y. Boykov, O. Veksler, R. Zabih, "Fast approximate energy minimization via graph cuts," *IEEE TPAMI*, 2001.
- T. Akiba et al., "Optuna," *KDD*, 2019.
