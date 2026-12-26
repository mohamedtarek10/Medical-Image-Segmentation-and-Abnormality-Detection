"""Build report/report.docx.  python report/make_report_figures.py && python report/build_report.py"""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import pandas as pd
from Evaluation_matrices import patient_bootstrap
from Heart_size import auc
from docx_lib import Doc, cat, fn, frac, par, sub, subsup, summ, sup, t

D = Doc(); p, h, eq, ul, tb = D.p, D.h, D.eq, D.bullets, D.table
fig = lambda n, c, w=6.2: D.fig(f"report/figures/{n}.png", c, w)
CB, CS, CC = (json.loads(Path(f"results/metrics/classical_{n}.json").read_text(encoding="utf-8")) for n in ("best", "search", "confirm"))   # every tuning number below is read from these
NAME = {"fixed_threshold": "Fixed threshold", "otsu": "Otsu", "kmeans": "K-means", "meanshift": "Mean shift", "hierarchical": "Hierarchical"}
# test-set results: segmentation (ST, SU) and enlarged heart (HT, HU). BEST is the lecture method with the best PA validation AUC.
_j = lambda n: json.loads(Path(f"results/metrics/{n}.json").read_text(encoding="utf-8"))
ST, SU, HT, HU = _j("seg_traditional"), _j("seg_unet_attention"), _j("heart_size_traditional"), _j("heart_size_unet_attention")
SG, HG, GB = _j("seg_graph_cut"), _j("heart_size_graph_cut"), _j("graph_cut_best")          # graph cut: segmentation, enlarged heart, chosen settings
BEST = max(HT, key=lambda m: HT[m]["PA"]["validation"]["auc"]); ci = lambda v, c: f"{v:.3f} ({c[0]:.3f} to {c[1]:.3f})"; dice = lambda r: ci(r["dice"]["mean"], r["dice"]["ci95"])
TOP = max(NAME, key=lambda m: ST["overall"][m + "/tuned"]["dice"]["mean"]); LOG = pd.read_csv("ModelWeights_Normal/unet_attention/log.csv"); LB = LOG.loc[LOG.score.idxmax()]
_u = pd.read_csv("results/metrics/seg_unet_attention.csv"); _t = pd.read_csv("results/metrics/seg_traditional.csv"); _t = _t[_t.variant == "tuned"]
LU = _u[_u.region == "lungs"].set_index("image").dice; HD = _u[_u.region == "heart"].dice; LT = {m: g.set_index("image").dice.reindex(LU.index) for m, g in _t.groupby("method")}
_g = pd.read_csv("results/metrics/seg_graph_cut.csv"); GD = {(m, r): g.set_index("image").dice.reindex(LU.index) for (m, r), g in _g.groupby(["method", "region"])}; HD = _u[_u.region == "heart"].set_index("image").dice
def paired(a, b): d = (a - b).to_numpy(); return ci(d.mean(), patient_bootstrap(lambda i: d[i].mean(), a.index))
def _ratios(n):
    r = pd.read_csv(f"results/metrics/heart_size_{'traditional' if n == BEST else n}.csv"); return r[r.method == BEST] if n == BEST else r
def auc_gain(view, first="unet_attention", second=BEST):
    a, b = _ratios(first), _ratios(second)
    a = a[(a["split"] == "test") & (a["view"] == view)].merge(b[["image", "ratio"]], on="image", suffixes=("", "_t")); y, u, w = a.cardiomegaly.to_numpy(), a.ratio.fillna(0).to_numpy(), a.ratio_t.fillna(0).to_numpy()
    return ci(auc(y, u) - auc(y, w), patient_bootstrap(lambda i: auc(y[i], u[i]) - auc(y[i], w[i]), a.patient))
MAN = pd.read_csv("data/processed/manifest.csv")
PG = HG["PA"]["test"]; PU, PT = HU["PA"]["test"], HT[BEST]["PA"]["test"]; QU, QT = PU["chosen_cutoff"], PT["chosen_cutoff"]
TITLE = "Medical Image Segmentation and Abnormality Detection in Chest X-rays Using Traditional Image Processing and Deep Learning"

# ------------------------------------------------------------------ front matter
p(TITLE, "Title"); p("Project report: methods, implementation and results"); p("CIT643 Image Processing, Nile University"); p("Course instructor: Prof. Walid Al-Atabany"); p("Prepared by: [student names and IDs]"); p("December 2026")
D.br()
p("Abstract", "Front")
p("This project segments the lungs and heart in chest X-rays, then uses the result to detect one abnormality: an enlarged heart. It compares the clustering methods taught in Lecture 8 (thresholding, k-means, mean shift and hierarchical clustering) with a neural network, U-Net with attention gates, and adds one traditional method from outside the lecture, a graph cut with an average shape.")
p("The X-rays come from the NIH ChestX-ray14 dataset, which has no pixel-level masks of its own. We use the public CheXmask masks of the lungs and heart as the reference. The lecture methods find the lungs only: they group pixels by brightness, and the heart is about as bright as the tissue around it. The graph cut and U-Net find the heart too, because they also use shape and position.")
p("**Segmentation results.** On 500 test X-rays, U-Net reaches a mean Dice of {:.3f} on the lungs and {:.3f} on the heart. The best lecture method, {}, reaches {:.3f} on the lungs. The graph cut reaches {:.3f} on the lungs and {:.3f} on the heart.".format(SU["overall"]["lungs"]["dice"]["mean"], SU["overall"]["heart"]["dice"]["mean"], NAME[TOP], ST["overall"][TOP + "/tuned"]["dice"]["mean"], SG["overall"]["lungs"]["dice"]["mean"], SG["overall"]["heart"]["dice"]["mean"]))
p("**Detection results.** We divide the heart width by the chest width. On standing (PA) test X-rays, the area under the ROC curve (AUC) is {:.3f} with the U-Net masks, {:.3f} with the graph cut and {:.3f} with {}. U-Net finds {} of {} enlarged hearts but also raises {} false alarms among {} other X-rays, so this is a warning sign and not a diagnosis.".format(PU["auc"], PG["auc"], PT["auc"], NAME[BEST], QU["tp"], PU["enlarged"], QU["fp"], QU["fp"] + QU["tn"]))
p("**Not done yet.** U-Net without attention has not been trained, so we cannot say whether the attention gates help. Section 13 lists what was checked and what is missing.")
D.br(); p("Contents", "Front"); D.toc(); D.br()

# ------------------------------------------------------------------ 1
h(1, "1. Introduction")
h(2, "1.1 Problem")
p("A chest X-ray is a two-dimensional shadow of a three-dimensional body. Air absorbs few X-rays, so healthy lungs look dark. Bone, muscle, blood and fluid absorb more and look bright. Structures overlap, contrast varies between machines, and patients are positioned differently, so finding the exact edge of an organ is hard for simple rules.")
p("**Segmentation** means giving every pixel a class, for example lung or heart. Once organs are segmented, their size and shape can be measured.")
p("**Abnormality detection** here means finding an enlarged heart (**cardiomegaly**). It is defined by size, so it follows directly from the segmentation: the heart is too wide compared with the chest.")
h(2, "1.2 Objectives")
ul(["Study and implement the segmentation methods of Lecture 8.", "Select their parameters in a principled way on validation data.", "Add one traditional method that can also find the heart: a graph cut.", "Train a U-Net, reusing our earlier FadLane work where it is sound, and test one justified improvement: attention gates.", "Detect an enlarged heart from the measured size, with every method.", "Compare classical and deep methods on the same task, images and metrics.", "State clearly what the data and results can and cannot show."])
# ------------------------------------------------------------------ 2
h(1, "2. Background and related work")
p("**Classical segmentation.** Otsu [1] chose a grey-level threshold by minimising the variance inside the two resulting groups. K-means [2] extends the idea to several groups. Comaniciu and Meer [3] used mean shift, which finds peaks of the data density without fixing the number of groups. Ward [4] described hierarchical merging that increases variance as little as possible.")
p("**Deep segmentation.** U-Net [5] combines a contracting path, which captures context, with an expanding path, which restores detail. Attention U-Net [6] adds gates that learn which parts of the detail to pass on.")
p("**Chest X-ray data.** Wang et al. [7] released ChestX-ray8, later extended to ChestX-ray14, the source of our images. Gaggion et al. [8] released CheXmask, which provides lung and heart masks for several public X-ray collections, including this one.")
p("**Heart size.** The cardiothoracic ratio, heart width divided by chest width, goes back to Danzer [18]. A ratio above about 0.5 on a PA X-ray is the usual sign of an enlarged heart.")

# ------------------------------------------------------------------ 3
h(1, "3. Methods from Lecture 8")
p("Lecture 8, \u201cClustering and Segmentation\u201d, has 96 slides and treats segmentation as **clustering**: grouping similar pixels. It covers four families of method. It does not cover filtering, morphology, evaluation metrics or deep learning, so everything of that kind in this report is our addition and is marked as such.")
h(2, "3.1 Grey-level thresholding (slides 10-19)")
p("The histogram _{h(i)}_ counts the pixels at each grey level _{i}_. If an object and its background have different brightness, the histogram has two peaks, and a threshold _{T}_ in the valley separates them. The lecture calls a pixel \u201cobject\u201d when its grey level is at most _{T}_. This suits lungs, which are darker than the tissue around them.")
p("The lecture measures how separable the two groups are with a signal-to-noise ratio, where \u03bc is the mean grey level of each group and \u03c3 is the noise standard deviation:")
eq(frac("S", "N"), t(" = "), frac(cat(t("|"), sub("μ", "b"), t(" − "), sub("μ", "o"), t("|")), "σ"))
p("A high ratio gives two clear peaks. At a low ratio the peaks merge and no threshold works well.")
h(2, "3.2 Choosing T by minimum within-group variance (slides 20-29)")
p("This is the criterion known as **Otsu\u2019s method** [1]. A good threshold makes each group as uniform as possible. With _{P(i) = h(i)/N}_ the share of pixels at level _{i}_, the size of each group is:")
eq(sub("p", "o"), t("(T) = "), summ("i=0", "T", "P(i)"), t(" ,    "), sub("p", "b"), t("(T) = "), summ("i=T+1", "255", "P(i)"))
p("The mean and variance of the object group are as follows, and the background group is the same with its own sum:")
eq(sub("μ", "o"), t("(T) = "), frac(summ("i=0", "T", "i P(i)"), cat(sub("p", "o"), t("(T)"))), t(" ,    "), subsup("σ", "o", "2"), t("(T) = "), frac(summ("i=0", "T", cat(sup(par(cat(t("i − "), sub("μ", "o"), t("(T)")), "[", "]"), "2"), t(" P(i)"))), cat(sub("p", "o"), t("(T)"))))
p("The within-group variance is the weighted average of the two, and the best threshold is where it is smallest:")
eq(subsup("σ", "W", "2"), t("(T) = "), subsup("σ", "o", "2"), t("(T) "), sub("p", "o"), t("(T) + "), subsup("σ", "b", "2"), t("(T) "), sub("p", "b"), t("(T) ,    "), sup("T", "*"), t(" = "), fn("arg min", "T"), t(" "), subsup("σ", "W", "2"), t("(T)"))
p("Only 256 values need checking for an 8-bit image, so the search is exact and fast. Our code computes all 256 values at once from running sums. Figure 1 shows the result on a real X-ray.")
fig("otsu", "Otsu\u2019s criterion on one training X-ray. Left: grey levels inside the body. Right: the within-group variance, with its minimum marked.", 5.9)
h(2, "3.3 K-means (slides 30-62)")
p("K-means finds _{k}_ centres that minimise the total squared distance from each point _{x}_ to the centre _{c}_ of its cluster _{C}_. The lecture calls this SSD or SSE:")
eq(t("SSE = "), summ("i=1", "k", summ(cat(t("x ∈ "), sub("C", "i")), "", sup(par(cat(t("x − "), sub("c", "i"))), "2"))))
p("The algorithm repeats two steps: assign every point to its nearest centre, then move each centre to the mean of its points. It stops when the centres no longer move. It always converges, but possibly to a poor local solution, so the lecture advises several random starts and keeping the lowest SSE. We use three.")
p("**An efficient, exact shortcut.** We cluster on grey level only, so all pixels with the same grey level are identical points. Clustering 256 grey levels weighted by their counts is the same problem as clustering 65,536 pixels, and much faster. A test confirms that both give the same centres.")
h(2, "3.4 Mean shift (slides 63-89)")
p("Mean shift needs no number of clusters. It places a window on each point, moves it to the weighted mean of the data inside, and repeats until it stops at a peak (a **mode**) of the density. Points that reach the same peak form one cluster. The shift from position _{x}_ is:")
eq(t("m(x) = "), frac(summ("i=1", "n", cat(sub("x", "i"), t(" g"), par(sup(cat(t("‖"), frac(cat(t("x − "), sub("x", "i")), "h"), t("‖")), "2")))), summ("i=1", "n", cat(t("g"), par(sup(cat(t("‖"), frac(cat(t("x − "), sub("x", "i")), "h"), t("‖")), "2"))))), t(" − x"))
p("We use the Gaussian kernel _{g(u) = exp(\u2212u)}_. The only main parameter is the bandwidth _{h}_. A small _{h}_ finds many modes, and a large _{h}_ merges everything into one. We join modes closer than _{h}_/2.")
h(2, "3.5 Hierarchical clustering (slides 90-96)")
p("Bottom-up clustering starts with every point alone and repeatedly merges the two closest clusters. The merges form a tree, the **dendrogram**, which is cut at the wanted number of clusters. It gives the same answer every time. We use Ward\u2019s rule [4], which merges the pair that increases the total variance least:")
eq(t("Δ(A, B) = "), frac(cat(sub("n", "A"), t(" "), sub("n", "B")), cat(sub("n", "A"), t(" + "), sub("n", "B"))), t(" "), sup(cat(t("‖"), sub("c", "A"), t(" − "), sub("c", "B"), t("‖")), "2"))
p("The lecture does not name a merge rule, so Ward is our choice. Memory grows with the square of the number of points, so we cluster a 48 \u00d7 48 grid of average brightness and then give each pixel the cluster with the nearest mean.")
h(2, "3.6 Comparison, and what the lecture says about parameters")
tb("Lecture methods compared", ["Method", "Main parameter", "Strength", "Weakness on X-rays"], [
 ["Fixed threshold", "T", "Simplest", "Fails when exposure changes"], ["Otsu", "None", "Adapts to each image", "Assumes two groups; X-rays have several"], ["K-means", "k", "Handles several tissue levels", "k must be chosen; depends on starting points"],
 ["Mean shift", "h", "Finds the number of groups", "Very sensitive to h"], ["Hierarchical", "Number of clusters", "Repeatable", "Memory limits resolution"]], [1.5, 1.6, 2.4, 3])
p("All five use brightness alone and ignore position. The lecture notes that clusters \u201cdon\u2019t have to be spatially coherent\u201d (slide 59). The lecture gives these rules for choosing parameters, and we implement all of them:")
ul(["Minimise within-group variance to get T.", "Plot SSE against k and stop where the curve flattens, the **elbow** (slides 48-50).", "Run k-means from several starts and keep the lowest SSE (slide 51).", "Try different numbers of clusters on a **validation set** and compare performance (slide 60)."])

# ------------------------------------------------------------------ 4
h(1, "4. Dataset and annotations")
h(2, "4.1 NIH ChestX-ray14")
p("The dataset has 112,120 frontal X-rays of 30,805 patients, stored as 1024 \u00d7 1024 images. We counted every figure below from the official files.")
ul(["**Pixel masks.** The dataset has none, so the reference masks come from CheXmask.", "**Disease labels.** Each X-ray has labels extracted automatically from its written report, so some are wrong. We use only the cardiomegaly label.", "**Views.** PA images are taken standing, with the beam entering from the back. AP images are often taken in bed and make the heart look larger."])
h(2, "4.2 CheXmask reference masks")
p("CheXmask [8] provides a right lung, left lung and heart mask for the NIH images. **These masks were drawn by a neural network, HybridGNet, not by experts.** Each has a quality estimate called reverse classification accuracy (RCA), which estimates the Dice score without a human reference. We follow the authors\u2019 advice and keep masks with a mean RCA of at least 0.7.")
p("The masks are stored with **run-length encoding**: pairs of start position and length instead of every pixel. We decode them and, where heart and lung overlap, keep the heart. The file came from a faster mirror than the original PhysioNet server. The download script compares its SHA-256 checksum with the one PhysioNet publishes and rejects the file if they differ.")
h(2, "4.3 Selected subset and split")
p("We use 2,800 images, one per patient. All were downloaded without errors, and every reference mask contains both lungs and the heart.")
tb("Images in each split", ["Split", "Images", "Patients", "PA view", "Female", "Median age", "Cardiomegaly"], [[n, f"{len(g):,}", f"{g.patient.nunique():,}", f"{(g['view'] == 'PA').mean():.0%}", f"{(g.sex == 'F').mean():.0%}", f"{g.age.median():.0f}", f"{g.cardiomegaly.sum()} ({g.cardiomegaly.mean():.0%})"] for n, k in (("Train", "train"), ("Validation", "val"), ("Test", "test")) for g in [MAN[MAN["split"] == k]]], [1.5, 1.1, 1.2, 1.1, 1.1, 1.4, 1.7], range(1, 7))
ul(["**No patient appears in two splits.** Otherwise a network could recognise a person instead of learning anatomy. The test images come from the official NIH test list, and the validation images from patients in the official training list.", "**Adults only.** Every patient is at least 18.", "**Not a random sample of the dataset.** The images were drawn from a larger group in which X-rays with a reported finding are over-represented: 44% of our images are labelled \u201cNo Finding\u201d, against 54% of the whole dataset. Diseased chests are harder to segment, so scores may differ on a random sample. Cardiomegaly is labelled in 22% of our test images but in only 2.5% of the whole dataset."])

# ------------------------------------------------------------------ 5
h(1, "5. Design decision")
p("The task follows the labels that exist. Reference masks are available for the lungs and heart, so these are what we segment. The image-level cardiomegaly label then tests whether the measured heart size is useful. No second network is trained for detection. The lecture methods, the graph cut and the network are scored on the same test images with the same metrics.")
p("The deep model is **one network with a switch**. With the switch off it is a plain U-Net. With it on, attention gates are added to the skip connections and everything else stays the same, so any difference between the two comes from the gates or from chance in training.")
fig("pipeline", "Project pipeline.", 5.8)

# ------------------------------------------------------------------ 6
h(1, "6. Preprocessing")
tb("Preprocessing steps", ["Step", "What it does", "Why"], [["Grayscale loading", "Forces one 8-bit channel", "Some files have extra colour channels"], ["Resizing", "1024 to 512 pixels (256 for classical methods)", "Saves memory; organs are large"], ["Percentile windowing", "Stretches the 1st-99th percentile to 0-255", "Evens out exposure; ignores bright markers"], ["CLAHE [9]", "Raises contrast in small tiles, with a limit", "Shows faint edges without boosting noise too much"], ["Gaussian smoothing", "Weighted average of neighbours", "Reduces noise and rib texture"], ["Z-score scaling", "Subtracts the mean, divides by the standard deviation", "Gives networks a stable input range"]], [1.8, 3.2, 3.3])
p("The first two steps apply everywhere. Windowing, CLAHE and smoothing are used for the classical methods, and z-score scaling for the networks. Images are averaged when shrunk, but masks use the nearest pixel, because averaging class numbers would invent classes.")
p("The Gaussian kernel and the z-score are:")
eq(t("G(x, y) = "), frac("1", cat(t("2π"), sup("σ", "2"))), t(" exp"), par(cat(t("− "), frac(cat(sup("x", "2"), t(" + "), sup("y", "2")), cat(t("2"), sup("σ", "2"))))), t(" ,     z = "), frac("x − μ", "σ"))
fig("preprocessing", "Preprocessing steps on three training images, and their reference masks.", 5.6)
h(2, "6.1 Data augmentation")
p("Augmentation shows the network slightly changed copies of the training images, so it learns the anatomy and not the exact pixels. We rotate by up to 10\u00b0, scale by up to 10%, shift by up to 5%, and vary brightness and contrast. The mask gets the same geometric change. **We never flip images left to right**: that would put the heart on the wrong side and swap the lung labels.")
fig("augmentation", "Augmented copies of one training image. The mask moves with the image.", 5.6)

# ------------------------------------------------------------------ 7
h(1, "7. Classical segmentation pipeline")
h(2, "7.1 Steps")
p("A clustering method only returns groups of similar brightness. We add steps that turn \u201cdark pixels\u201d into \u201clungs\u201d:")
ul(["Window the image, apply CLAHE and smooth it.", "**Remove outside air.** Near-black regions connected to the image border are excluded before clustering.", "**Run the lecture method** and keep the darkest cluster or clusters.", "**Opening**: erosion then dilation. It removes specks and thin bridges.", "**Connected components**: label each separate region. Drop regions smaller than 2% of the image or lying along the border, and keep the two largest.", "**Closing**: dilation then erosion. It fills small gaps left by ribs and vessels. Remaining holes are filled."], num=True)
p("Opening and closing of a region _{A}_ with a disc _{B}_ are:")
eq(t("A ∘ B = (A ⊖ B) ⊕ B ,     A • B = (A ⊕ B) ⊖ B"))
h(2, "7.2 A problem found and fixed")
p("Our first version did not remove outside air. On real images the black background was often the darkest cluster, so the methods found air instead of lung and returned an empty mask. Table 4 shows the average Dice before and after the fix on 12 X-rays with untuned settings.")
tb("Effect of removing outside air, 12 images, untuned settings (development check, not a result)", ["Method", "Dice before", "Dice after"], [["Fixed threshold", "0.294", "0.628"], ["Otsu", "0.507", "0.438"], ["K-means", "0.400", "0.733"], ["Mean shift", "0.000", "0.555"], ["Hierarchical", "0.414", "0.584"]], [3, 1.5, 1.5], (1, 2))
p("Four methods improved and Otsu got worse, so the air cut-off is a tuned parameter that can be set to zero. The 12 images were outside the sample our images were drawn from, so this check did not touch the test set. Twelve images are far too few to rank the methods.")
fig("classical", "Lecture methods with untuned settings on four training images. Blue marks the region found. Typical failures are missing lungs, shoulders included, and parts of a lung cut off.", 6.2)
h(2, "7.3 Why the lecture methods cannot find the heart")
p("The lecture methods segment the lungs but not the heart. The reasons are:")
ul(["**The heart does not stand out.** Lungs are full of air and look dark. The heart, spine, diaphragm and large vessels are all soft tissue or bone and look bright, with nearly the same grey level.", "**The heart touches these structures.** Where two bright areas meet there is little or no visible edge, so they join into one region. The clean-up steps cannot tell where the heart ends.", "**The methods use brightness only.** They do not know that the heart lies between the lungs, slightly to one side, or what shape it has."])
p("The code tests this. For each image it finds the best Dice that any single brightness band could reach for the heart if the answer were already known. On 60 validation images this limit averages only **{:.2f}**, before any shape clean-up. Better parameters cannot solve the problem, because the information needed is not in the brightness.".format(CS["heart_intensity_ceiling"]))
p("This applies to methods based on brightness, not to every traditional method. A traditional method that also uses shape and position can outline a heart. Section 7.6 adds one, which is not part of Lecture 8.")
h(2, "7.4 Parameter optimization")
p("The lecture\u2019s validation sweep handles one parameter. Our pipeline has six or seven that affect each other, so we extend the idea to a joint search that maximises mean Dice on validation images:")
eq(sup("θ", "*"), t(" = "), fn("arg max", "θ"), t(" "), frac("1", "n"), summ("j=1", "n", cat(t("Dice"), par(cat(sub("f", "θ"), par(sub("I", "j")), t(" , "), sub("G", "j"))))))
p("Here _{\u03b8}_ is the set of parameters, _{f}_ the method, _{I}_ an image and _{G}_ its reference mask.")
tb("Search ranges", ["Parameter", "Range", "Effect when increased"], [["Threshold T (fixed)", "40-200", "More pixels count as lung"], ["Offset added to Otsu\u2019s T", "\u221240 to 40", "More pixels count as lung"], ["Clusters k", "2-8", "Finer brightness groups"], ["Dark clusters kept", "1-4 (mean shift 1-3)", "Larger region"], ["Bandwidth h", "6-50", "Fewer modes"], ["Outside-air cut-off", "0-40", "More background removed; 0 switches it off"], ["Smoothing \u03c3", "0-4", "Less noise, softer edges"], ["CLAHE limit", "0-4", "Stronger local contrast"], ["Opening radius", "0-8", "Removes larger specks, may erase thin lung"], ["Closing radius", "0-12", "Fills larger gaps, may join structures"]], [2.4, 2, 4])
tb("Search strategies", ["Strategy", "How it works", "Main limit"], [["Grid", "Tries every combination of fixed values", "Two values for each of 7 parameters already needs 128 trials"], ["Random [10]", "Tries random combinations", "Does not learn from earlier trials"], ["Bayesian (TPE) [11]", "Models which values gave good and bad scores, then tries promising ones", "Can settle early on a local best"], ["Evolutionary [12]", "Keeps, mixes and mutates the best sets", "Needs many trials"]], [1.7, 3.7, 3.2])
p("We expect TPE to suit this problem, because the parameters interact and there are few trials. The code tests that by giving all four strategies the same limit of 60 trials on k-means. It uses the Optuna library [13].")
p("**Avoiding overfitting.** The search sees 60 validation images. The chosen settings are then scored on 60 other validation images. A large drop would mean the settings fit the first group by chance. The test set is never used for tuning.")

h(2, "7.5 Tuning results on validation images")
p("The search ran 60 trials per method on 60 validation images. Table 7 scores the default and tuned settings on 60 other validation images that the search never saw. Each image is from a different patient.")
tb("Mean lung Dice on 60 held-back validation images (95% bootstrap interval)", ["Method", "Default", "Tuned", "Tuned Dice below 0.5", "Empty masks"], [[NAME[m], f"{c['default']['dice']:.3f}", f"{c['tuned']['dice']:.3f} ({c['tuned']['ci'][0]:.3f} to {c['tuned']['ci'][1]:.3f})", f"{c['tuned']['below_half']} of 60", f"{c['tuned']['empty']} of 60"] for m, c in CC.items()], [2, 1.2, 2.8, 1.9, 1.5], (1, 2, 3, 4))
ul(["**Tuning helped every method.** The defaults were our starting guesses, so the gain also shows how poor those guesses were.", "**The settings carried over to new patients.** Scores on the held-back images differ from the scores on the tuning images by at most {:.2f}.".format(max(abs(b["tune_dice"] - b["confirm_dice"]) for b in CB.values())),
    "**Four methods cannot be ranked.** K-means has the highest mean, but its paired difference from fixed threshold, Otsu and hierarchical clustering has an interval that includes zero.", "**Mean shift is clearly worse.** At its tuned bandwidth it finds between {} and {} brightness groups, depending on the image. We keep a fixed number of the darkest groups, and no single number suits every image.".format(min(CC["meanshift"]["modes_per_image"]), max(CC["meanshift"]["modes_per_image"])),
    "**Failures remain.** Every method scores below 0.5 on some images, so an average hides complete misses."])
fig("classical_tuned", "The training images of Figure 5 with tuned settings. Blue marks the region found.", 6.2)
par_ = lambda q, k: "-" if k not in q else f"{q[k]:.1f}" if isinstance(q[k], float) else str(q[k])
own = {"fixed_threshold": "T = {T}", "otsu": "offset = {offset}", "kmeans": "k = {k}, keep {n_dark}", "meanshift": "h = {h:.1f}, keep {n_dark}", "hierarchical": "k = {k}, keep {n_dark}"}
tb("Tuned settings", ["Method", "Own parameters", "Air cut-off", "\u03c3", "CLAHE", "Opening", "Closing"], [[NAME[m], own[m].format(**b["params"])] + [par_(b["params"], k) for k in ("air", "sigma", "clahe", "open_r", "close_r")] for m, b in CB.items()], [1.9, 2.1, 1.2, .8, 1, 1.1, 1.1], (2, 3, 4, 5, 6))
p("Some values sit at the end of their range: the air cut-off of 40 for Otsu and hierarchical clustering, the largest closing radius for fixed threshold and k-means, the largest opening radius for fixed threshold, and no closing for Otsu. A wider range might do slightly better.")
tb("Search strategies on k-means, 60 trials each, tuning images", ["Strategy", "Best mean Dice"], [[n, f"{CS['search']['kmeans/' + k]['best']:.3f}"] for k, n in (("tpe", "Bayesian (TPE)"), ("evolutionary", "Evolutionary"), ("random", "Random"), ("grid", "Grid (60 of 128 combinations)"))], [4, 2], (1,))
p("TPE came first, as expected. The gaps are small and each strategy ran once with one random seed, so this does not prove that TPE is better in general.")
fig("ksweep", "The lecture\u2019s two rules for choosing k, on the 60 tuning images. Left: the SSE elbow. Right: Dice with the other k-means settings fixed at their tuned values, keeping the best number of dark clusters for each k.", 6)
_sw = {int(k): v for k, v in CS["k_sweep"].items()}; _k = max(_sw, key=_sw.get)
p("The two rules disagree. SSE flattens after about three or four clusters, but Dice is highest at k = {} ({:.3f}), above the {:.3f} that the search found at k = {}. SSE measures how tight the brightness groups are, not whether they match lungs. The sweep could also keep more than four dark clusters, which the search could not, and 60 trials do not guarantee the best setting. We kept the settings from the planned search and did not change them after seeing the held-back scores.".format(_k, _sw[_k], CB["kmeans"]["tune_dice"], CB["kmeans"]["params"]["k"]))

h(2, "7.6 Graph cut: a traditional method that finds the heart")
p("This method is **our addition and is not in Lecture 8**. It uses no neural network, but it does learn from the reference masks of the 2,000 training images. It labels the right lung, left lung, heart and background at the same time.")
p("**Average shape.** We average the training masks. The result gives, for every pixel, the share _{P}_ of training patients in whom that pixel belongs to each organ. This tells the method where a heart usually lies and what shape it has.")
p("**Cost of a labelling.** The method looks for the labels _{f}_ with the lowest total cost:")
eq(t("E(f) = "), summ("p", "", par(cat(t("− log "), sub("P", "p"), par(sub("f", "p")), t(" − w log "), sub("H", "p"), par(sub("f", "p"))))), t(" + s "), summ("p,q", "", cat(sub("v", "pq"), t(" [ "), sub("f", "p"), t(" ≠ "), sub("f", "q"), t(" ]"))))
ul(["**First sum:** for every pixel _{p}_, cheap if the label is usual at that place (_{P}_) and if the grey level fits that organ in this X-ray (_{H}_).", "**Second sum:** for neighbours _{p}_ and _{q}_, a price for every border between two labels. The link _{v}_ is strong between similar pixels and weak across an edge, so borders prefer to follow edges.", "**Weights:** _{w}_ and _{s}_ set how much the grey levels and the borders count."])
p("**Finding the lowest cost.** With two labels, the pixels form a network of links, and the cheapest way to cut it in two gives the exact answer (minimum cut). With four labels we use alpha-expansion [19, 20]: for one label at a time, a cut decides which pixels should change to it, until nothing improves. The result is close to the best possible one, but not always exactly the best.")
p("**Two rounds.** The first cut finds the lungs. The average shape is then moved and stretched part of the way towards them, and the cut is repeated. The largest connected part of each organ is kept.")
fig("graph_cut", "Graph cut on two training images. The labels that are cheapest pixel by pixel are ragged. The cut makes them smooth and moves the borders towards edges.", 6.4)
_gp = GB["params"]
p("**Settings.** We tried {} combinations on the same {} validation images as before and kept the one with the highest mean Dice: _{{w}}_ = {:g}, _{{s}}_ = {:g}, and a shape that moves {:.0%} of the way. On the other {} validation images it reaches {:.3f} on the lungs and {:.3f} on the heart. The average shape alone reaches {:.3f} and {:.3f}, so the cut itself adds to the result.".format(GB["settings_tried"], GB["tuning_images"], _gp["weight"], _gp["smooth"], _gp["move"], GB["check_images"], GB["check_dice"]["lungs"], GB["check_dice"]["heart"], GB["check_dice_average_shape"]["lungs"], GB["check_dice_average_shape"]["heart"]))
tb("Graph cut: strengths and weaknesses", ["Strength", "Weakness"], [["Finds both lungs and the heart together", "Needs training masks for the average shape"], ["Every step can be explained", "Pulls unusual hearts towards the average shape"], ["Follows clear edges, such as heart against lung", "Has no edge to follow where the heart meets the diaphragm"], ["Needs no graphics card", "Fails when the chest is far from its usual place or the lungs look bright"]], [4.2, 4.4])

# ------------------------------------------------------------------ 8
h(1, "8. Deep learning models")
h(2, "8.1 U-Net")
p("U-Net [5] is an encoder followed by a decoder. The encoder shrinks the image step by step and learns what is present. The decoder enlarges it again and works out exactly where. Its main parts are:")
ul(["**Convolution.** Small learned filters slide over the image and respond to patterns such as edges. Ours are 3 \u00d7 3.", "**Batch normalisation [14]** rescales the values inside the network, which makes training more stable.", "**ReLU**, max(0, x), lets the network learn non-linear patterns.", "**Max-pooling** halves the image size, so deeper layers see a wider area.", "**Transposed convolution** doubles the size again on the way up.", "**Skip connections** copy fine detail from the encoder to the decoder. Without them, organ edges would be blurred."])
fig("unet", "U-Net with the attention switch off. With it on, a gate is added to each dashed skip connection. Each box shows the number of channels and the image size in pixels.", 5.8)
p("The last layer gives four scores per pixel: background, right lung, left lung and heart. A pixel belongs to exactly one class, so **softmax** turns the scores _{s}_ into probabilities that add up to 1:")
eq(sub("p", "c"), t(" = "), frac(cat(t("exp"), par(sub("s", "c"))), summ("k=0", "3", cat(t("exp"), par(sub("s", "k"))))))
h(2, "8.2 Why U-Net can find the heart")
p("U-Net does what the lecture methods cannot (Section 7.3): it outlines the heart, with a mean test Dice of **{:.3f}**. It sees the same grey image, but uses more of the information in it:".format(SU["overall"]["heart"]["dice"]["mean"]))
tb("Why U-Net finds the heart and the lecture methods do not", ["Problem", "Lecture methods", "U-Net"], [["The heart is as bright as its neighbours", "Put them in the same group", "Judges each pixel from a wide area around it, not from its brightness alone"], ["Edges are weak where the heart meets the diaphragm", "The regions join", "Can learn from the training masks where the edge usually runs"], ["Position and shape matter", "Not used", "Can learn that the heart lies between the lungs and what shape it has"], ["What a heart is", "Never shown", "Learned from about 2,000 reference masks"]], [2.6, 2.3, 3.8])
p("The deep layers see a large part of the chest and help decide which organ a pixel belongs to. The skip connections bring back the fine detail needed to draw the edge. This ability has a price: U-Net needs reference masks and a graphics card for training, and it is harder to explain.")
p("The graph cut (Section 7.6) also uses position and shape, but only one average shape for everybody. U-Net learns how hearts differ from patient to patient, which fits its higher score ({:.3f} against {:.3f}).".format(SU["overall"]["heart"]["dice"]["mean"], SG["overall"]["heart"]["dice"]["mean"]))
h(2, "8.3 The attention switch")
p("Skip connections copy everything, including irrelevant ribs and shoulders. An attention gate [6] gives each position of the skip feature _{x}_ a weight \u03b1 between 0 and 1, using the deeper signal _{g}_:")
eq(t("α = σ"), par(cat(t("ψ ReLU"), par(cat(sub("W", "x"), t(" x + "), sub("W", "g"), t(" g"))))), t(" ,     "), sub("x", "out"), t(" = α x"))
p("Here \u03c3 is the sigmoid function, and _{W}_ and \u03c8 are learned. We chose this as the single improvement because it targets a specific weakness and adds little: 7,850,808 parameters against 7,762,564, or 1.1% more. Any gain is then unlikely to come from model size alone.")
h(2, "8.4 What was reused from FadLane")
tb("Review of the FadLane lane-segmentation code", ["Part", "Decision", "Reason"], [["U-Net layout", "Reused, rewritten in PyTorch", "Suitable for large organs"], ["16 base channels, 256 \u00d7 256 colour input", "Changed", "Now 32 channels, one grey channel, configurable size"], ["Single sigmoid output", "Replaced", "Four exclusive classes need softmax"], ["Dice loss", "Extended", "Per class, combined with cross-entropy"], ["IoU and Dice metrics", "Replaced", "Its saved log shows IoU up to 1.03 and Dice of 1.0002. Neither can exceed 1"], ["Data loader", "Replaced", "Its shuffle has no effect; mask resizing blurs labels"], ["Validation set-up", "Replaced", "It pointed at the test data"], ["Trained weights", "Not used", "Road scenes, different framework and input"]], [2.6, 2.1, 4])
h(2, "8.5 Loss function")
p("The loss is the number that training tries to reduce. We add two losses with equal weight. **Cross-entropy** judges every pixel and gives smooth learning. For _{N}_ pixels with true class _{y}_:")
eq(sub("L", "CE"), t(" = − "), frac("1", "N"), summ("j=1", "N", cat(t("log "), sub("p", cat(t("j,"), sub("y", "j"))))))
p("Background covers much of the image, so cross-entropy alone can favour it. **Dice loss** [15] scores the overlap of each organ whatever its size. Here _{p}_ is the predicted probability, _{g}_ is 1 for the true class and 0 otherwise, and the 1s avoid division by zero:")
eq(sub("L", "Dice"), t(" = 1 − "), frac("1", "3"), summ("c=1", "3", frac(cat(t("2 "), summ("j", "", cat(sub("p", "jc"), t(" "), sub("g", "jc"))), t(" + 1")), cat(summ("j", "", par(cat(sub("p", "jc"), t(" + "), sub("g", "jc")))), t(" + 1")))), t(" ,    L = "), sub("L", "CE"), t(" + "), sub("L", "Dice"))
p("Focal loss and class weights are available in the configuration but are off. They are worth adding only if the baseline shows a class-imbalance problem.")
h(2, "8.6 Training procedure")
tb("Training settings (starting values, not tuned)", ["Setting", "Value"], [["Input size", "512 \u00d7 512"], ["Batch size", "4"], ["Optimizer", "AdamW, weight decay 0.0001"], ["Learning rate", "0.0001"], ["Maximum epochs", "50"], ["Early stopping", "After 8 epochs without improvement"], ["Model selection", "Best mean validation Dice"]], [2.6, 4.2])
ul(["**AdamW** [16] adapts the step size of each weight and shrinks weights slightly, which limits overfitting.", "**Learning-rate schedule.** The rate is halved when the validation score stops improving.", "**Early stopping** ends training when validation no longer improves, and the best model is kept.", "**Mixed precision** [17] stores many values in 16 bits instead of 32 to save memory and time. The loss is computed in 32 bits, because large sums overflow in 16.", "**Gradient clipping** limits very large updates. **Gradient accumulation** can imitate a larger batch if memory is short.", "**Reproducibility.** Random seeds are fixed, settings are in files, and training can resume from the last checkpoint."])
p("The target computer has an RTX 3060 with 12 GB, a Ryzen 5 5600X and 32 GB of RAM. Training U-Net with attention took {:.0f} minutes for {} epochs and used {:.1f} GB of graphics memory.".format(LOG.epoch_s.sum() / 60, len(LOG), LOG.gpu_gb.max()))

# ------------------------------------------------------------------ 10
h(1, "9. Detecting an enlarged heart")
h(2, "9.1 The measurement")
p("The cardiothoracic ratio (CTR) compares two horizontal widths, so the image scale cancels out:")
eq(t("CTR = "), frac("heart width", "widest chest width"))
p("The chest width runs from the outer edge of one lung to the outer edge of the other. This is our stand-in for the inner width of the rib cage, which doctors measure.")
h(2, "9.2 How the heart width is measured")
ul(["**U-Net and graph cut:** the widest extent of the heart mask, after keeping the largest connected region of each organ.", "**Lecture methods:** they find lungs only (Section 7.3), so we estimate the heart width as the **widest gap between the two lungs**, inside a band of rows where the heart lies."])
p("The band was chosen on {} training images, by how well the estimated ratio follows the ratio of the reference masks (rank correlation). Disease labels were not used for this. To check the idea itself, we also applied it to the reference lung masks of training images: the correlation was 0.76. With the lecture methods\u2019 own lung masks it was only {:.2f} to {:.2f}. The gap is therefore a fair substitute for the heart, but only when the lungs are found correctly.".format(300, min(r["band_correlation_train"] for r in HT.values()), max(r["band_correlation_train"] for r in HT.values())))
h(2, "9.3 Choosing the cut-off")
p("An X-ray is flagged when its ratio reaches a cut-off. We chose the cut-off with the highest sensitivity plus specificity on the validation images, separately for PA and AP, before looking at the test images. The usual value of 0.5 is reported as well. An X-ray that cannot be measured, because two separate lungs were not found, counts as not flagged. PA is the main result, because the ratio is not reliable on AP images.")

# ------------------------------------------------------------------ 10
h(1, "10. Evaluation metrics")
h(2, "10.1 The four counts")
p("Every metric starts from comparing a prediction with the reference. For the heart, a **true positive (TP)** is a heart pixel marked as heart. A **false positive (FP)** is marked as heart but is not. A **false negative (FN)** is a missed heart pixel. A **true negative (TN)** is correctly left out.")
fig("overlap", "Left: the four counts for two overlapping regions. Right: Dice and IoU for the same overlap.", 5.4)
h(2, "10.2 Segmentation metrics")
eq(t("Dice = "), frac("2 TP", "2 TP + FP + FN"), t(" ,     IoU = "), frac("TP", "TP + FP + FN"), t(" ,     Dice = "), frac("2 IoU", "1 + IoU"))
eq(t("Precision = "), frac("TP", "TP + FP"), t(" ,     Recall = "), frac("TP", "TP + FN"), t(" ,     Specificity = "), frac("TN", "TN + FP"))
tb("What each segmentation metric tells us", ["Metric", "Question it answers", "Note"], [["Dice", "How well do the regions overlap?", "Main metric. Identical to the pixel-level F1 score"], ["IoU", "Same, but stricter", "Always ranks one image the same way as Dice"], ["Precision", "How much of the marked area is right?", "Low when the region spills over"], ["Recall", "How much of the organ was found?", "Low when parts are missing"], ["Specificity", "How much of the rest was left alone?", "High even for poor masks, because background is large"]], [1.4, 3.2, 3.9])
p("**Worked example.** In a 16-pixel image, let TP = 1, FP = 1, FN = 1 and TN = 13. Dice is 2/4 = 0.50 and IoU is 1/3 = 0.33. Yet specificity is 13/14 = 0.93, and plain accuracy is 14/16 = 0.88. Half the object was missed and accuracy still looks good. That is why we do not report pixel accuracy.")
p("Scores are computed for each image and then averaged, so every patient counts equally. If the reference and the prediction are both empty, the score is 1. If only one is empty, Dice is 0. The code refuses masks of different shapes, an error that can silently produce scores above 1.")
h(2, "10.3 Detection metrics")
p("For detection, the same four counts apply to whole X-rays instead of pixels. **Sensitivity** is the share of enlarged hearts that are flagged (the same formula as recall), and **specificity** is the share of other X-rays that are not flagged. Both depend on the cut-off. The **AUC** does not: it is the chance that an X-ray with an enlarged heart gets a higher ratio than one without. A value of 0.5 is guessing and 1 is perfect.")
h(2, "10.4 Uncertainty")
p("A single average hides how much it depends on the patients who happened to be tested. We use the **bootstrap**: draw patients at random with replacement, recompute the metric, and repeat 1,000 times. The middle 95% of the values is the confidence interval. Each patient has one image here, so patients and images are the same unit.")

# ------------------------------------------------------------------ 11
h(1, "11. Experiments")
tb("Experiments", ["No.", "Experiment", "Question", "Status"], [["1", "Lecture methods, default and tuned", "How far can brightness clustering go on lungs?", "Done"], ["2", "Graph cut with an average shape", "Can a traditional method find the heart?", "Done"], ["3", "U-Net, attention on", "How well can lungs and heart be learned?", "Done"], ["4", "Classical against deep", "Same images and metrics", "Done"], ["5", "Enlarged heart from its size", "Is the measured size useful, and which masks are better for it?", "Done"], ["6", "U-Net, attention off", "Do attention gates help?", "Not trained yet"]], [.6, 2.7, 3.7, 1.8])
p("Experiment 4 compares the lecture methods on the lungs only, because they do not produce a heart mask. Hearts are compared between the graph cut and U-Net. All settings and cut-offs were fixed on training and validation images before the test images were scored.")

# ------------------------------------------------------------------ 12
h(1, "12. Results on the test images")
h(2, "12.1 Training of U-Net")
p("Training stopped by itself after {} epochs. The best validation Dice, {:.3f}, came at epoch {}, and those weights are used below. At that point the training Dice was {:.3f}. The small gap means little overfitting. The run was paused once, after epoch 2, and continued.".format(len(LOG), LB.score, int(LB.epoch) + 1, LB.train_score))
fig("training", "Training of U-Net with attention. Training Dice was not recorded in the first two epochs.", 6.4)
h(2, "12.2 Lung segmentation: classical against deep")
tb("Lungs, 500 test images (Dice with 95% bootstrap interval)", ["Method", "Dice", "IoU", "Precision", "Recall", "Dice below 0.5"], [["U-Net with attention", dice(SU["overall"]["lungs"])] + [f"{SU['overall']['lungs'][k]['mean']:.3f}" for k in ("iou", "precision", "recall")] + [str(int((LU < .5).sum()))]] + [["Graph cut", dice(SG["overall"]["lungs"])] + [f"{SG['overall']['lungs'][k]['mean']:.3f}" for k in ("iou", "precision", "recall")] + [str(int((GD["graph_cut", "lungs"] < .5).sum()))]] + [[NAME[m] + ", tuned", dice(ST["overall"][m + "/tuned"])] + [f"{ST['overall'][m + '/tuned'][k]['mean']:.3f}" for k in ("iou", "precision", "recall")] + [str(int((LT[m] < .5).sum()))] for m in sorted(NAME, key=lambda m: -ST["overall"][m + "/tuned"]["dice"]["mean"])], [2.2, 2.6, .9, 1.1, .9, 1.3], (1, 2, 3, 4, 5))
ul(["**U-Net is clearly better.** Its mean Dice is higher than that of {} by {}, and it was better on {} of the 500 images.".format(NAME[TOP], paired(LU, LT[TOP]), int((LU > LT[TOP]).sum())),
    "**The graph cut comes second.** It is above {} by {} and below U-Net by {}.".format(NAME[TOP], paired(GD["graph_cut", "lungs"], LT[TOP]), paired(LU, GD["graph_cut", "lungs"])),
    "**The four leading lecture methods are tied.** The difference between Otsu and k-means is {}, an interval that includes zero. The same holds for Otsu against fixed threshold and hierarchical clustering.".format(paired(LT["otsu"], LT["kmeans"])),
    "**The lecture methods find too little.** Their precision is high and their recall is low: what they mark is mostly lung, but they miss large parts of it.",
    "**Tuning helped every method,** as on the validation images. {}, for example, rose from {:.3f} to {:.3f}.".format(NAME[TOP], ST["overall"][TOP + "/default"]["dice"]["mean"], ST["overall"][TOP + "/tuned"]["dice"]["mean"]),
    "**All five lecture methods score lower than on validation images** (Table 7). One likely reason is that the test set has more AP images, which are harder for them, as the next table shows."])
h(2, "12.3 Heart segmentation, and results by view")
p("The lecture methods have no score here, because they cannot separate the heart from its neighbours (Section 7.3). The graph cut and U-Net can, because they also use position and shape (Sections 7.6 and 8.2).")
_h = lambda n, r, d: [n, dice(r)] + [f"{r[k]['mean']:.3f}" for k in ("iou", "precision", "recall")] + [str(int((d < .5).sum()))]
tb("Heart, 500 test images (Dice with 95% bootstrap interval)", ["Method", "Dice", "IoU", "Precision", "Recall", "Dice below 0.5"], [_h("U-Net with attention", SU["overall"]["heart"], HD), _h("Graph cut", SG["overall"]["heart"], GD["graph_cut", "heart"]), _h("Average shape alone", SG["average_shape"]["heart"], GD["average_shape", "heart"])], [2.2, 2.6, .9, 1.1, .9, 1.3], (1, 2, 3, 4, 5))
ul(["**A traditional method can find the heart, but U-Net does it better.** U-Net is higher by {}, and it was better on {} of the 500 images.".format(paired(HD.reindex(LU.index), GD["graph_cut", "heart"]), int((HD.reindex(LU.index) > GD["graph_cut", "heart"]).sum())),
    "**The cut adds to the average shape.** It is above the average shape alone by {}, and was better on {} of the 500 images. Much of its score still comes from hearts being in a similar place in most people.".format(paired(GD["graph_cut", "heart"], GD["average_shape", "heart"]), int((GD["graph_cut", "heart"] > GD["average_shape", "heart"]).sum())),
    "**The graph cut fails more often.** Its heart Dice is below 0.5 on {} images, against {} for U-Net and {} for the average shape alone. When the first cut goes wrong, the result can be worse than the plain average.".format(int((GD["graph_cut", "heart"] < .5).sum()), int((HD < .5).sum()), int((GD["average_shape", "heart"] < .5).sum()))])
tb("Mean Dice by view (95% bootstrap interval)", ["Region and method", "PA (233 images)", "AP (267 images)"], [["Lungs, U-Net", dice(SU["by_view"]["lungs/PA"]), dice(SU["by_view"]["lungs/AP"])], ["Heart, U-Net", dice(SU["by_view"]["heart/PA"]), dice(SU["by_view"]["heart/AP"])]] + [[r.capitalize() + ", graph cut", dice(SG["by_view"][r + "/PA"]), dice(SG["by_view"][r + "/AP"])] for r in ("lungs", "heart")] + [["Lungs, " + NAME[m], dice(ST["by_view"][m + "/PA"]), dice(ST["by_view"][m + "/AP"])] for m in NAME], [2.6, 2.8, 2.8], (1, 2))
p("Every method is worse on AP images, but U-Net loses little. AP images are often taken of patients in bed, with weaker contrast, tubes and shallow breathing.")
fig("cases", "Test images with the worst, median and best heart Dice of U-Net, chosen by rank. The last two columns show tuned Otsu, which finds lungs only, and the graph cut.", 6.4)
h(2, "12.4 Detection of an enlarged heart")
_tb = max(HT, key=lambda m: HT[m]["PA"]["test"]["auc"])
_row = lambda n, x: [n, ci(x["auc"], x["auc_ci95"])] + [f"{x['chosen_cutoff'][k]:.2f}" for k in ("cutoff", "sensitivity", "specificity", "precision")]
for _v, _s in (("PA", "main result"), ("AP", "less reliable")):
    _n = HU[_v]["test"]; tb("Enlarged heart, {} test images ({} of {} enlarged), {}".format(_v, _n["enlarged"], _n["images"], _s), ["Method", "AUC (95% interval)", "Cut-off", "Sensitivity", "Specificity", "Precision"], [_row("U-Net with attention", _n), _row("Graph cut", HG[_v]["test"])] + [_row(NAME[m], HT[m][_v]["test"]) for m in NAME], [2.1, 2.5, 1, 1.2, 1.2, 1.1], (1, 2, 3, 4, 5))
ul(["**The measured heart size carries real information.** With U-Net masks, the PA AUC is {:.3f}. It finds {} of {} enlarged hearts.".format(PU["auc"], QU["tp"], PU["enlarged"]),
    "**There are many false alarms.** {} of the {} PA X-rays without the label are flagged too. The usual cut-off of 0.5 gives nearly the same result ({} found, {} false alarms).".format(QU["fp"], QU["fp"] + QU["tn"], PU["clinical_0.5"]["tp"], PU["clinical_0.5"]["fp"]),
    "**U-Net is better than the lecture methods.** {} had the best PA validation AUC of the five, so we compare against it. The AUC difference is {} on PA and {} on AP. On the test images {} did best among the lecture methods for PA ({:.3f}), still well below U-Net.".format(NAME[BEST], auc_gain("PA"), auc_gain("AP"), NAME[_tb], HT[_tb]["PA"]["test"]["auc"]),
    "**The graph cut outlines the heart but does not clearly detect better.** Its PA AUC is {:.3f}. That is below U-Net by {}. Its difference from {} is {}, an interval that includes zero.".format(PG["auc"], auc_gain("PA", second="graph_cut"), NAME[BEST], auc_gain("PA", first="graph_cut")),
    "**Better masks than those of U-Net would not help much.** The reference masks themselves give a PA AUC of {:.3f}, about the same as U-Net. The limit is the simple ratio and the automatic labels, not the segmentation.".format(PU["auc_reference_masks"]),
    "**The lecture methods fail at the lung bases.** They often miss the lower lungs, where the heart is widest. {} could not measure {} of the 500 test images.".format(NAME[BEST], HT[BEST]["unmeasurable"]["test"])])
fig("heart_ratio", "Heart ratio of PA test images with and without the cardiomegaly label. The groups overlap, so no cut-off separates them fully.", 6.2)
fig("heart_examples", "PA test images from each group of the U-Net result, the one with the middle ratio in each. White lines show the measured heart and chest widths. Top: U-Net. Middle: graph cut. Bottom: " + NAME[BEST] + ".", 6.4)


# ------------------------------------------------------------------ 12
h(1, "13. Verification and status")
h(2, "13.1 What has been checked")
p("All 47 automated tests pass. They show that the code does what it should. They say nothing about how accurate the methods are.")
tb("Main checks", ["Area", "What was confirmed"], [["Lecture examples", "K-means reproduces the lecture\u2019s first centre update. The Otsu threshold matches the lecture\u2019s 124 within 3 grey levels, and OpenCV\u2019s within 1"], ["Clustering", "Every method finds lung shapes in a synthetic image with Dice above 0.93"], ["Graph cut", "On tiny images it finds the lowest possible cost with two labels, and comes within 10% of it with four"], ["Metrics", "Hand-calculated values match; masks of different shapes are rejected"], ["Data split", "No patient is in two splits, and no image is repeated"], ["Networks", "Output shapes are correct, gradients reach every weight, and a tiny network can learn one synthetic batch"], ["Training code", "A stopped run resumes at the right epoch; a saved model loads with the right attention setting"], ["Evaluation code", "Perfect masks score 1"], ["Heart size", "Known widths on synthetic masks give the right ratio, a missing organ is not measured, and the cut-off uses validation images only"], ["Optimizers", "All four strategies run within their budget"], ["Mask alignment", "Decoded masks fit the organs on the real X-rays we viewed, with left and right correct"]], [1.8, 6.8])
p("All notebooks were also run from start to end on real X-rays.")
h(2, "13.2 An error found on the way")
p("Outside air was mistaken for lung (Section 7.2). Removing it before clustering fixed this.")
h(2, "13.3 What has not been done")
ul(["**U-Net without attention has not been trained.** We therefore cannot say whether the gates help.", "The training settings of U-Net were not tuned.", "Each result comes from one training run with one random seed."])


# ------------------------------------------------------------------ 13
h(1, "14. Discussion")
h(2, "14.1 Classical and deep methods")
tb("Differences that follow from the methods themselves", ["Aspect", "Lecture methods", "U-Net"], [["Training data", "A few images for tuning", "About 2,000 masks"], ["Information used", "Brightness, plus simple shape rules", "Brightness, shape, position and context"], ["Explaining a result", "Easy: every step is visible", "Hard"], ["Heart segmentation", "Not possible: the heart is as bright as its neighbours", "Works, using shape and position: Dice {:.2f}".format(SU["overall"]["heart"]["dice"]["mean"])], ["Hardware", "Ordinary processor", "Graphics card for training"]], [2, 3.2, 3.4])
p("The graph cut lies between the two. Like U-Net it needs the training masks and uses position and shape. Like the lecture methods it needs no graphics card and every step can be explained.")
p("The results fit these differences. The lecture methods separate dark from bright, so they lose the parts of the lung that look bright: the bases, areas behind the heart, and diseased tissue. U-Net has learned where lungs normally are and what shape they have. The price is about 2,000 training masks, a graphics card, and a decision process that is hard to explain. Mean shift is the weakest because no fixed number of dark groups suits every image.")
p("For detection, a better outline is not always enough. The graph cut outlines the heart, yet it does not detect clearly better than the lecture methods. A likely reason is that it pulls every heart towards the average shape, while the size of the heart is exactly what we want to measure. The masks of U-Net do give a clearly better measurement. After that the ratio itself becomes the limit: one width cannot describe the whole heart.")
h(2, "14.2 Limitations")
ul(["**The reference masks come from a model.** A high Dice means agreement with HybridGNet, not proof of correct anatomy. U-Net may also have an advantage, because it can learn that model\u2019s habits.", "**There is no human check.** We have no expert-drawn masks of these images.", "**The images are not a random sample** and come from one hospital. Performance elsewhere may be lower.", "**The disease labels were extracted automatically**, so some false alarms may be real findings that the report did not mention, and some misses may be wrong labels.", "**Enlarged hearts are about nine times more common here** than in the whole dataset. In normal use the same method would have a lower precision.", "**The validation images were used more than once**: to choose the U-Net weights, the settings of the other methods and the cut-offs. The test images were used for none of these.", "**Only an enlarged heart is detected**, no other disease."])
h(2, "14.3 Ethical considerations")
ul(["The images are public and de-identified. We make no attempt to identify patients.", "This is a student project, not a medical device. It must not be used for diagnosis.", "Performance may differ by sex, age or image type. The metadata allows this to be checked, and it should be before any wider claim."])

# ------------------------------------------------------------------ 14
h(1, "15. Conclusion and future work")
p("We built a complete, tested pipeline that segments the lungs and heart in chest X-rays and uses the result to look for an enlarged heart. On 500 test X-rays, U-Net with attention segments the lungs with a mean Dice of {:.3f}, against {:.3f} for the best lecture method, and also segments the heart ({:.3f}), which the lecture methods cannot do because they use brightness only. A graph cut with an average shape shows that a traditional method can find the heart ({:.3f}), but less accurately. Heart size measured on the U-Net masks detects enlarged hearts better (PA AUC {:.3f}) than on the masks of {} ({:.3f}), but with many false alarms.".format(SU["overall"]["lungs"]["dice"]["mean"], ST["overall"][TOP + "/tuned"]["dice"]["mean"], SU["overall"]["heart"]["dice"]["mean"], SG["overall"]["heart"]["dice"]["mean"], PU["auc"], NAME[BEST], PT["auc"]))
p("The next step is to train U-Net without attention and compare the two versions.")
p("Later work could add expert-drawn masks for a stronger test, repeat training with several seeds, test on another hospital\u2019s images, and add texture features, which the lecture mentions, to the clustering methods.")

# ------------------------------------------------------------------ refs
h(1, "References")
for i, r in enumerate(["N. Otsu, \u201cA threshold selection method from gray-level histograms,\u201d IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62-66, 1979.", "S. P. Lloyd, \u201cLeast squares quantization in PCM,\u201d IEEE Transactions on Information Theory, vol. 28, no. 2, pp. 129-137, 1982.",
 "D. Comaniciu and P. Meer, \u201cMean shift: a robust approach toward feature space analysis,\u201d IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, no. 5, pp. 603-619, 2002.", "J. H. Ward, \u201cHierarchical grouping to optimize an objective function,\u201d Journal of the American Statistical Association, vol. 58, no. 301, pp. 236-244, 1963.",
 "O. Ronneberger, P. Fischer and T. Brox, \u201cU-Net: convolutional networks for biomedical image segmentation,\u201d MICCAI, 2015.", "O. Oktay et al., \u201cAttention U-Net: learning where to look for the pancreas,\u201d arXiv:1804.03999, 2018.", "X. Wang et al., \u201cChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases,\u201d CVPR, 2017.",
 "N. Gaggion et al., \u201cCheXmask: a large-scale dataset of anatomical segmentation masks for multi-center chest x-ray images,\u201d Scientific Data, vol. 11, art. 511, 2024. doi:10.1038/s41597-024-03358-1.",
 "K. Zuiderveld, \u201cContrast limited adaptive histogram equalization,\u201d in Graphics Gems IV, Academic Press, 1994.", "J. Bergstra and Y. Bengio, \u201cRandom search for hyper-parameter optimization,\u201d Journal of Machine Learning Research, vol. 13, pp. 281-305, 2012.",
 "J. Bergstra, R. Bardenet, Y. Bengio and B. K\u00e9gl, \u201cAlgorithms for hyper-parameter optimization,\u201d NeurIPS, 2011.", "K. Deb et al., \u201cA fast and elitist multiobjective genetic algorithm: NSGA-II,\u201d IEEE Transactions on Evolutionary Computation, vol. 6, no. 2, pp. 182-197, 2002.", "T. Akiba et al., \u201cOptuna: a next-generation hyperparameter optimization framework,\u201d KDD, 2019.",
 "S. Ioffe and C. Szegedy, \u201cBatch normalization: accelerating deep network training by reducing internal covariate shift,\u201d ICML, 2015.", "F. Milletari, N. Navab and S.-A. Ahmadi, \u201cV-Net: fully convolutional neural networks for volumetric medical image segmentation,\u201d 3DV, 2016.", "I. Loshchilov and F. Hutter, \u201cDecoupled weight decay regularization,\u201d ICLR, 2019.", "P. Micikevicius et al., \u201cMixed precision training,\u201d ICLR, 2018.", "C. S. Danzer, \u201cThe cardiothoracic ratio: an index of cardiac enlargement,\u201d American Journal of the Medical Sciences, vol. 157, no. 4, pp. 513-554, 1919.", "Y. Boykov, O. Veksler and R. Zabih, \u201cFast approximate energy minimization via graph cuts,\u201d IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 23, no. 11, pp. 1222-1239, 2001.", "Y. Boykov and V. Kolmogorov, \u201cAn experimental comparison of min-cut/max-flow algorithms for energy minimization in vision,\u201d IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 26, no. 9, pp. 1124-1137, 2004."], 1):
    p(f"[{i}] {r}", None, '<w:spacing w:after="70"/><w:ind w:left="480" w:hanging="480"/>')
p("Lecture source: W. Al-Atabany, \u201cClustering and Segmentation,\u201d Lecture 8, CIT643 Image Processing, Nile University.")

# ------------------------------------------------------------------ appendix
h(1, "Appendix A. Code guide")
tb("Main files", ["File", "Purpose"], [["`Models.py`", "U-Net, with the attention switch"], ["`DataGenerator2D.py`", "Image loading and augmentation"], ["`Evaluation_matrices.py`", "Metrics and the training loss"], ["`Annotations.py`", "Mask decoding and the patient split check"], ["`Preprocessing.py`", "Loading, resizing, contrast, scaling"], ["`Traditional_segmentation.py`", "The lecture methods and the lung clean-up steps"], ["`Graph_cut.py`", "Average shape, graph cut and its settings"], ["`Parameter_optimization.py`", "Search ranges and the four strategies"], ["`Optimize_traditional.py`, `Confirm_traditional.py`", "Tuning, and the check on held-back images"], ["`Train.py`", "Training, checkpoints, resuming, logging"], ["`Evaluate.py`", "Test-set evaluation of the segmentation"], ["`Heart_size.py`", "Detection of an enlarged heart"], ["`Inference.py`", "Prediction for one X-ray"], ["`Visualization.py`", "Figures"], ["`DATA ORGANIZER/`", "Download and preparation of the data"], ["`ModelWeights_Normal/`", "Trained weights and training logs"], ["`*.ipynb`", "Notebooks for the data, the lecture methods, U-Net, testing and heart size"], ["`report/`", "This report and the scripts that build it"], ["`configs/`", "All settings"], ["`tests/`", "The 47 tests"]], [3.4, 5.2])
h(1, "Appendix B. How to run the project")
D.code(["python \"DATA ORGANIZER/download_data.py\" images", "python \"DATA ORGANIZER/download_data.py\" masks", "python \"DATA ORGANIZER/prepare_data.py\"", "python Optimize_traditional.py", "python Confirm_traditional.py", "python Graph_cut.py", "python Train.py", "python Train.py --attention", "python Evaluate.py traditional", "python Evaluate.py graph_cut", "python Evaluate.py unet", "python Evaluate.py unet --attention", "python Heart_size.py unet --attention", "python Heart_size.py traditional", "python Heart_size.py graph_cut"])
h(1, "Appendix C. Glossary")
tb("Terms used in this report", ["Term", "Meaning"], [["Attention gate", "Learned weight between 0 and 1 for each position of a skip connection"], ["AP / PA", "Direction of the X-ray beam: front to back, or back to front"], ["AUC", "Chance that a case with the abnormality scores higher than one without"], ["Bootstrap", "Repeated resampling to estimate uncertainty"], ["Cardiomegaly", "Enlarged heart"], ["CTR", "Cardiothoracic ratio: heart width divided by chest width"], ["Checkpoint", "Saved state of a network"], ["Epoch", "One pass through the training images"], ["Graph cut", "Splitting a network of linked pixels where the links are weakest"], ["Ground truth / reference", "The labels a prediction is compared with"], ["Mediastinum", "The central part of the chest between the lungs"], ["Overfitting", "Learning the training examples instead of the general pattern"], ["Validation set", "Data for making choices; separate from the final test"]], [2.4, 6.2])

if __name__ == "__main__":
    D.save("report/report.docx", TITLE); print("figures", D.nf, "tables", D.nt, "equations", D.ne)
