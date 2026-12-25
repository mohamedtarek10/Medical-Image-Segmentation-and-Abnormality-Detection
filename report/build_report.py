"""Build report/report.docx.  python report/make_report_figures.py && python report/build_report.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_lib import Doc, cat, fn, frac, par, sub, subsup, summ, sup, t

D = Doc(); p, h, eq, ul, tb = D.p, D.h, D.eq, D.bullets, D.table
fig = lambda n, c, w=6.2: D.fig(f"report/figures/{n}.png", c, w)
CB, CS, CC = (json.loads(Path(f"results/metrics/classical_{n}.json").read_text(encoding="utf-8")) for n in ("best", "search", "confirm"))   # every tuning number below is read from these
NAME = {"fixed_threshold": "Fixed threshold", "otsu": "Otsu", "kmeans": "K-means", "meanshift": "Mean shift", "hierarchical": "Hierarchical"}
TITLE = "Medical Image Segmentation and Abnormality Detection Using Traditional Image Processing and Deep Learning"

# ------------------------------------------------------------------ front matter
p(TITLE, "Title"); p("Project report: methods, implementation and evaluation design"); p("CIT643 Image Processing, Nile University"); p("Course instructor: Prof. Walid Al-Atabany"); p("Prepared by: [student names and IDs]"); p("December 2026")
D.br()
p("Abstract", "Front")
p("This project segments the lungs and heart in chest X-rays and uses the result to help detect two abnormalities: cardiomegaly (an enlarged heart) and pleural effusion (fluid around the lungs). It compares the clustering methods taught in Lecture 8 (thresholding, k-means, mean shift and hierarchical clustering) with two neural networks, U-Net and Attention U-Net.")
p("The NIH ChestX-ray14 dataset has no pixel-level masks, so a network cannot be trained to outline disease from it directly. We therefore segment anatomy, using the public CheXmask masks, and measure cardiomegaly as the ratio of heart width to chest width. A separate DenseNet-121 classifier predicts both findings from image-level labels, and its activation maps are checked against radiologist boxes.")
p("**Status.** The data selection, all methods, the training pipeline and the evaluation code are written and pass 37 automated tests. No project model has been trained yet, so there are no deep learning results and no test-set results. The lecture methods have been tuned on validation images, and Section 7.5 gives those scores. Section 12 lists exactly what has been checked and what is still to be measured.")
p("Contents", "Front"); D.toc(); D.br()

# ------------------------------------------------------------------ 1
h(1, "1. Introduction")
h(2, "1.1 Problem")
p("A chest X-ray is a two-dimensional shadow of a three-dimensional body. Air absorbs few X-rays, so healthy lungs look dark. Bone, muscle, blood and fluid absorb more and look bright. Structures overlap, contrast varies between machines, and patients are positioned differently, so finding the exact edge of an organ is hard for simple rules.")
p("**Segmentation** means giving every pixel a class, for example lung or heart. Once organs are segmented they can be measured. This matters here because cardiomegaly is defined by size: the heart is too wide compared with the chest.")
h(2, "1.2 Objectives")
ul(["Study and implement the segmentation methods of Lecture 8.", "Select their parameters in a principled way on validation data.", "Train a U-Net and one justified improvement, reusing our earlier FadLane work where it is sound.", "Compare classical and deep methods on the same task, images and metrics.", "Detect cardiomegaly and one more abnormality using methods that the annotations support.", "State clearly what the data and results can and cannot show."])
h(2, "1.3 Five tasks that must not be confused")
tb("The five kinds of task in this project", ["Task", "Output", "Label it needs", "Used here for"], [
 ["Supervised segmentation", "A class for every pixel", "Pixel masks", "Lungs and heart"], ["Image-level classification", "One probability per finding", "Image labels", "Cardiomegaly, effusion"],
 ["Detection by measurement", "A number and a cut-off", "Masks, plus image labels for testing", "Cardiomegaly"], ["Bounding-box localisation", "A rectangle", "Boxes", "Testing only"],
 ["Weakly supervised localisation", "A rough heat map", "Image labels only", "Where the classifier looked"]], [2.4, 2.3, 2.4, 2.2])
p("A classifier does not segment, and a heat map is not a mask. We never use a disease label as if it were a segmentation mask.")

# ------------------------------------------------------------------ 2
h(1, "2. Background and related work")
p("**Classical segmentation.** Otsu [1] chose a grey-level threshold by minimising the variance inside the two resulting groups. K-means [2] extends the idea to several groups. Comaniciu and Meer [3] used mean shift, which finds peaks of the data density without fixing the number of groups. Ward [4] described hierarchical merging that increases variance as little as possible.")
p("**Deep segmentation.** U-Net [5] combines a contracting path, which captures context, with an expanding path, which restores detail. Attention U-Net [6] adds gates that learn which parts of the detail to pass on.")
p("**Chest X-ray data.** Wang et al. [7] released ChestX-ray8, later extended to ChestX-ray14, with labels extracted automatically from radiology reports. Gaggion et al. [8] released CheXmask, which provides lung and heart masks for several public X-ray collections, including this one.")
p("**Detection and explanation.** DenseNet [9] is a widely used image classifier. Class activation mapping [10] shows which image regions raised a class score. The cardiothoracic ratio was described by Danzer in 1919 [11] and is still used as a simple measure of heart size.")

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
fig("labels", "Number of images carrying each finding. One image can carry several. A further 60,361 images are labelled \u201cNo Finding\u201d.", 3.7)
ul(["**Image labels** were extracted from written reports by software, not by a radiologist looking at the image. Some are wrong.", "**Boxes.** 984 boxes exist on 880 images. All 880 are in the official test set, so boxes can test a method but cannot train or tune it.", "**Pixel masks.** There are none.", "**Views.** PA images are taken standing, with the beam entering from the back. AP images are often taken in bed and make the heart look larger."])
h(2, "4.2 Choosing the second abnormality")
tb("Candidates for the two abnormalities", ["Finding", "Images", "Patients", "Only finding", "Boxes"], [["**Cardiomegaly** (required)", "2,776", "1,566", "1,093", "146"], ["**Effusion** (chosen)", "13,317", "4,275", "3,955", "153"], ["Pneumothorax", "5,302", "1,487", "2,194", "98"], ["Pneumonia", "1,431", "1,008", "322", "120"]], [3, 1.3, 1.3, 1.5, 1], (1, 2, 3, 4))
p("Effusion has nine times as many images as pneumonia and a defined visual sign: fluid blunts the sharp angle at the base of the lung. Pneumonia is harder to label from one film, because it can look like collapsed lung or fluid.")
fig("boxes", "Radiologist boxes for the two findings. A box also contains normal tissue, so it is not a mask.", 5.6)
h(2, "4.3 CheXmask reference masks")
p("CheXmask [8] provides a right lung, left lung and heart mask for the NIH images. **These masks were drawn by a neural network, HybridGNet, not by experts.** Each has a quality estimate called reverse classification accuracy (RCA), which estimates the Dice score without a human reference. We follow the authors\u2019 advice and keep masks with a mean RCA of at least 0.7.")
p("The masks are stored with **run-length encoding**: pairs of start position and length instead of every pixel. We decode them and, where heart and lung overlap, keep the heart. The file came from a faster mirror than the original PhysioNet server. The download script compares its SHA-256 checksum with the one PhysioNet publishes and rejects the file if they differ.")
h(2, "4.4 Selected subset and split")
p("We selected 9,925 images: every adult cardiomegaly image, a sample of effusion images, and normal images. All were downloaded without errors.")
tb("Images in each split", ["Split", "Images", "Patients", "Cardiomegaly", "Effusion", "Both", "Normal", "PA view"], [["Train", "5,589", "3,775", "1,383", "2,488", "493", "2,211", "61%"], ["Validation", "1,043", "666", "249", "495", "90", "389", "61%"], ["Test", "3,293", "1,015", "993", "1,524", "424", "1,200", "41%"]], [1.5, 1.1, 1.2, 1.6, 1.2, .9, 1.1, 1.2], range(1, 8))
ul(["**No patient appears in two splits.** Otherwise a network could recognise a person instead of a disease. The test set is the official NIH list, and validation is 15% of the remaining patients.", "**Normal images match the diseased ones in PA/AP mix.** Otherwise a network could learn \u201ctaken in bed\u201d instead of \u201cill\u201d. This is called shortcut learning.", "**Adults only**, because the cut-off for heart size applies to adults. This leaves 137 cardiomegaly boxes and 148 effusion boxes for testing.", "**Segmentation uses one image per patient**: up to 2,000 for training, 300 for validation and 500 for testing."])

# ------------------------------------------------------------------ 5
h(1, "5. Design decision")
p("We considered three designs and chose the hybrid one.")
tb("Design options", ["Option", "Verdict", "Reason"], [["A. Anatomy only", "Included", "Masks exist, but anatomy alone detects no disease"], ["B. Segment the disease directly", "Rejected", "No disease masks exist. Filling the boxes would teach rectangles"], ["**C. Hybrid**", "**Chosen**", "Each task uses only the labels that support it"]], [2.4, 1.2, 4.6])
p("Direct segmentation is also the wrong idea for cardiomegaly. It is not a patch of abnormal tissue; it is a whole heart that is too large. Segmenting the heart and measuring it follows the medical definition.")
fig("pipeline", "Project pipeline. Each branch uses different labels and is evaluated separately.", 5.8)

# ------------------------------------------------------------------ 6
h(1, "6. Preprocessing")
tb("Preprocessing steps", ["Step", "What it does", "Why"], [["Grayscale loading", "Forces one 8-bit channel", "Some files have extra colour channels"], ["Resizing", "1024 to 512 pixels (256 for classical methods)", "Saves memory; organs are large"], ["Percentile windowing", "Stretches the 1st-99th percentile to 0-255", "Evens out exposure; ignores bright markers"], ["CLAHE [12]", "Raises contrast in small tiles, with a limit", "Shows faint edges without boosting noise too much"], ["Gaussian smoothing", "Weighted average of neighbours", "Reduces noise and rib texture"], ["Z-score scaling", "Subtracts the mean, divides by the standard deviation", "Gives networks a stable input range"]], [1.8, 3.2, 3.3])
p("The first two steps apply everywhere. Windowing, CLAHE and smoothing are used for the classical methods, and z-score scaling for the networks. Images are averaged when shrunk, but masks use the nearest pixel, because averaging class numbers would invent classes. Box coordinates are scaled by the same factor as the image.")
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
p("Our first version did not remove outside air. On real images the black background was often the darkest cluster, so the methods found air instead of lung and returned an empty mask. Table 7 shows the average Dice before and after the fix on 12 X-rays with untuned settings.")
tb("Effect of removing outside air, 12 images, untuned settings (development check, not a result)", ["Method", "Dice before", "Dice after"], [["Fixed threshold", "0.294", "0.628"], ["Otsu", "0.507", "0.438"], ["K-means", "0.400", "0.733"], ["Mean shift", "0.000", "0.555"], ["Hierarchical", "0.414", "0.584"]], [3, 1.5, 1.5], (1, 2))
p("Four methods improved and Otsu got worse, so the air cut-off is a tuned parameter that can be set to zero. The 12 images are outside our selected subset, so this check did not touch the test set. Twelve images are far too few to rank the methods.")
fig("classical", "Lecture methods with untuned settings on four training images. Blue marks the region found. Typical failures are missing lungs, shoulders included, and lower lungs cut off.", 6.2)
h(2, "7.3 Why the heart is not segmented this way")
p("The heart has nearly the same brightness as the spine, diaphragm and vessels it touches. No brightness rule can separate them. The code tests this claim by finding, for each image, the best Dice that any single brightness band could reach if the answer were already known. On 60 validation images this upper limit averages **{:.2f}**, even though it uses the answer. No realistic brightness method could do better, so tuning cannot solve the problem.".format(CS["heart_intensity_ceiling"]))
h(2, "7.4 Parameter optimization")
p("The lecture\u2019s validation sweep handles one parameter. Our pipeline has six or seven that affect each other, so we extend the idea to a joint search that maximises mean Dice on validation images:")
eq(sup("θ", "*"), t(" = "), fn("arg max", "θ"), t(" "), frac("1", "n"), summ("j=1", "n", cat(t("Dice"), par(cat(sub("f", "θ"), par(sub("I", "j")), t(" , "), sub("G", "j"))))))
p("Here _{\u03b8}_ is the set of parameters, _{f}_ the method, _{I}_ an image and _{G}_ its reference mask.")
tb("Search ranges", ["Parameter", "Range", "Effect when increased"], [["Threshold T (fixed)", "40-200", "More pixels count as lung"], ["Offset added to Otsu\u2019s T", "\u221240 to 40", "More pixels count as lung"], ["Clusters k", "2-8", "Finer brightness groups"], ["Dark clusters kept", "1-4 (mean shift 1-3)", "Larger region"], ["Bandwidth h", "6-50", "Fewer modes"], ["Outside-air cut-off", "0-40", "More background removed; 0 switches it off"], ["Smoothing \u03c3", "0-4", "Less noise, softer edges"], ["CLAHE limit", "0-4", "Stronger local contrast"], ["Opening radius", "0-8", "Removes larger specks, may erase thin lung"], ["Closing radius", "0-12", "Fills larger gaps, may join structures"]], [2.4, 2, 4])
tb("Search strategies", ["Strategy", "How it works", "Main limit"], [["Grid", "Tries every combination of fixed values", "Two values for each of 7 parameters already needs 128 trials"], ["Random [13]", "Tries random combinations", "Does not learn from earlier trials"], ["Bayesian (TPE) [14]", "Models which values gave good and bad scores, then tries promising ones", "Can settle early on a local best"], ["Evolutionary [15]", "Keeps, mixes and mutates the best sets", "Needs many trials"]], [1.7, 3.7, 3.2])
p("We expect TPE to suit this problem, because the parameters interact and there are few trials. The code tests that by giving all four strategies the same limit of 60 trials on k-means. It uses the Optuna library [16].")
p("**Avoiding overfitting.** The search sees 60 validation images. The chosen settings are then scored on 60 other validation images. A large drop would mean the settings fit the first group by chance. The test set is never used for tuning.")

h(2, "7.5 Tuning results on validation images")
p("The search ran 60 trials per method on 60 validation images. Table 10 scores the default and tuned settings on 60 other validation images that the search never saw. Each image is from a different patient.")
tb("Mean lung Dice on 60 held-back validation images (95% bootstrap interval)", ["Method", "Default", "Tuned", "Tuned Dice below 0.5", "Empty masks"], [[NAME[m], f"{c['default']['dice']:.3f}", f"{c['tuned']['dice']:.3f} ({c['tuned']['ci'][0]:.3f} to {c['tuned']['ci'][1]:.3f})", f"{c['tuned']['below_half']} of 60", f"{c['tuned']['empty']} of 60"] for m, c in CC.items()], [2, 1.2, 2.8, 1.9, 1.5], (1, 2, 3, 4))
ul(["**Tuning helped every method.** The defaults were our starting guesses, so the gain also shows how poor those guesses were.", "**The settings carried over to new patients.** Scores on the held-back images differ from the scores on the tuning images by at most {:.2f}.".format(max(abs(b["tune_dice"] - b["confirm_dice"]) for b in CB.values())),
    "**Four methods cannot be ranked.** K-means has the highest mean, but its paired difference from fixed threshold, Otsu and hierarchical clustering has an interval that includes zero.", "**Mean shift is clearly worse.** At its tuned bandwidth it finds between {} and {} brightness groups, depending on the image. We keep a fixed number of the darkest groups, and no single number suits every image.".format(min(CC["meanshift"]["modes_per_image"]), max(CC["meanshift"]["modes_per_image"])),
    "**Failures remain.** Every method scores below 0.5 on some images, so an average hides complete misses."])
fig("classical_tuned", "The training images of Figure 7 with tuned settings. Blue marks the region found.", 6.2)
par_ = lambda q, k: "-" if k not in q else f"{q[k]:.1f}" if isinstance(q[k], float) else str(q[k])
own = {"fixed_threshold": "T = {T}", "otsu": "offset = {offset}", "kmeans": "k = {k}, keep {n_dark}", "meanshift": "h = {h:.1f}, keep {n_dark}", "hierarchical": "k = {k}, keep {n_dark}"}
tb("Tuned settings", ["Method", "Own parameters", "Air cut-off", "\u03c3", "CLAHE", "Opening", "Closing"], [[NAME[m], own[m].format(**b["params"])] + [par_(b["params"], k) for k in ("air", "sigma", "clahe", "open_r", "close_r")] for m, b in CB.items()], [1.9, 2.1, 1.2, .8, 1, 1.1, 1.1], (2, 3, 4, 5, 6))
p("Some values sit at the end of their range: the air cut-off of 40 for Otsu and hierarchical clustering, the largest closing radius for fixed threshold and k-means, the largest opening radius for fixed threshold, and no closing for Otsu. A wider range might do slightly better.")
tb("Search strategies on k-means, 60 trials each, tuning images", ["Strategy", "Best mean Dice"], [[n, f"{CS['search']['kmeans/' + k]['best']:.3f}"] for k, n in (("tpe", "Bayesian (TPE)"), ("evolutionary", "Evolutionary"), ("random", "Random"), ("grid", "Grid (60 of 128 combinations)"))], [4, 2], (1,))
p("TPE came first, as expected. The gaps are small and each strategy ran once with one random seed, so this does not prove that TPE is better in general.")
fig("ksweep", "The lecture\u2019s two rules for choosing k, on the 60 tuning images. Left: the SSE elbow. Right: Dice with the other k-means settings fixed at their tuned values, keeping the best number of dark clusters for each k.", 6)
_sw = {int(k): v for k, v in CS["k_sweep"].items()}; _k = max(_sw, key=_sw.get)
p("The two rules disagree. SSE flattens after about three or four clusters, but Dice is highest at k = {} ({:.3f}), above the {:.3f} that the search found at k = {}. SSE measures how tight the brightness groups are, not whether they match lungs. The sweep could also keep more than four dark clusters, which the search could not, and 60 trials do not guarantee the best setting. We kept the settings from the planned search and did not change them after seeing the held-back scores.".format(_k, _sw[_k], CB["kmeans"]["tune_dice"], CB["kmeans"]["params"]["k"]))

# ------------------------------------------------------------------ 8
h(1, "8. Deep learning models")
h(2, "8.1 U-Net")
p("U-Net [5] is an encoder followed by a decoder. The encoder shrinks the image step by step and learns what is present. The decoder enlarges it again and works out exactly where. Its main parts are:")
ul(["**Convolution.** Small learned filters slide over the image and respond to patterns such as edges. Ours are 3 \u00d7 3.", "**Batch normalisation [17]** rescales the values inside the network, which makes training more stable.", "**ReLU**, max(0, x), lets the network learn non-linear patterns.", "**Max-pooling** halves the image size, so deeper layers see a wider area.", "**Transposed convolution** doubles the size again on the way up.", "**Skip connections** copy fine detail from the encoder to the decoder. Without them, organ edges would be blurred."])
fig("unet", "Baseline U-Net. Each box shows the number of channels and the image size in pixels.", 5.8)
p("The last layer gives four scores per pixel: background, right lung, left lung and heart. A pixel belongs to exactly one class, so **softmax** turns the scores _{s}_ into probabilities that add up to 1:")
eq(sub("p", "c"), t(" = "), frac(cat(t("exp"), par(sub("s", "c"))), summ("k=0", "3", cat(t("exp"), par(sub("s", "k"))))))
h(2, "8.2 Attention U-Net")
p("Skip connections copy everything, including irrelevant ribs and shoulders. An attention gate [6] gives each position of the skip feature _{x}_ a weight \u03b1 between 0 and 1, using the deeper signal _{g}_:")
eq(t("α = σ"), par(cat(t("ψ ReLU"), par(cat(sub("W", "x"), t(" x + "), sub("W", "g"), t(" g"))))), t(" ,     "), sub("x", "out"), t(" = α x"))
p("Here \u03c3 is the sigmoid function, and _{W}_ and \u03c8 are learned. We chose this as the single improvement because it targets a specific weakness and adds little: 7,850,808 parameters against 7,762,564, or 1.1% more. Any gain is then unlikely to come from model size alone.")
h(2, "8.3 What was reused from FadLane")
tb("Review of the FadLane lane-segmentation code", ["Part", "Decision", "Reason"], [["U-Net layout", "Reused, rewritten in PyTorch", "Suitable for large organs"], ["16 base channels, 256 \u00d7 256 colour input", "Changed", "Now 32 channels, one grey channel, configurable size"], ["Single sigmoid output", "Replaced", "Four exclusive classes need softmax"], ["Dice loss", "Extended", "Per class, combined with cross-entropy"], ["IoU and Dice metrics", "Replaced", "Its saved log shows IoU up to 1.03 and Dice of 1.0002. Neither can exceed 1"], ["Data loader", "Replaced", "Its shuffle has no effect; mask resizing blurs labels"], ["Validation set-up", "Replaced", "It pointed at the test data"], ["Trained weights", "Not used", "Road scenes, different framework and input"]], [2.6, 2.1, 4])
h(2, "8.4 Loss function")
p("The loss is the number that training tries to reduce. We add two losses with equal weight. **Cross-entropy** judges every pixel and gives smooth learning. For _{N}_ pixels with true class _{y}_:")
eq(sub("L", "CE"), t(" = − "), frac("1", "N"), summ("j=1", "N", cat(t("log "), sub("p", cat(t("j,"), sub("y", "j"))))))
p("Background covers much of the image, so cross-entropy alone can favour it. **Dice loss** [18] scores the overlap of each organ whatever its size. Here _{p}_ is the predicted probability, _{g}_ is 1 for the true class and 0 otherwise, and the 1s avoid division by zero:")
eq(sub("L", "Dice"), t(" = 1 − "), frac("1", "3"), summ("c=1", "3", frac(cat(t("2 "), summ("j", "", cat(sub("p", "jc"), t(" "), sub("g", "jc"))), t(" + 1")), cat(summ("j", "", par(cat(sub("p", "jc"), t(" + "), sub("g", "jc")))), t(" + 1")))), t(" ,    L = "), sub("L", "CE"), t(" + "), sub("L", "Dice"))
p("Focal loss and class weights are available in the configuration but are off. They are worth adding only if the baseline shows a class-imbalance problem.")
h(2, "8.5 Training procedure")
tb("Training settings (starting values, not yet tuned)", ["Setting", "Segmentation", "Classification"], [["Input size", "512 \u00d7 512", "384 \u00d7 384"], ["Batch size", "4", "16"], ["Optimizer", "AdamW, weight decay 0.0001", "Same"], ["Learning rate", "0.0001", "0.0001"], ["Maximum epochs", "50", "15"], ["Early stopping", "After 8 epochs without improvement", "After 4"], ["Model selection", "Best mean validation Dice", "Best mean validation ROC-AUC"]], [2.2, 3.6, 2.6])
ul(["**AdamW** [19] adapts the step size of each weight and shrinks weights slightly, which limits overfitting.", "**Learning-rate schedule.** The rate is halved when the validation score stops improving.", "**Early stopping** ends training when validation no longer improves, and the best model is kept.", "**Mixed precision** [20] stores many values in 16 bits instead of 32 to save memory and time. The loss is computed in 32 bits, because large sums overflow in 16.", "**Gradient clipping** limits very large updates. **Gradient accumulation** can imitate a larger batch if memory is short.", "**Reproducibility.** Random seeds are fixed, settings are in files, and training can resume from the last checkpoint."])
p("The target computer has an RTX 3060 with 12 GB, a Ryzen 5 5600X and 32 GB of RAM. Memory use and speed have not been measured yet, so we give no training time.")

# ------------------------------------------------------------------ 9
h(1, "9. Abnormality detection")
h(2, "9.1 Cardiomegaly from the cardiothoracic ratio")
eq(t("CTR = "), frac("greatest heart width", "greatest chest width"))
p("On an adult PA film, a ratio above 0.50 is commonly read as an enlarged heart. We take both widths from the predicted masks, after keeping only the largest region of each organ so that one stray pixel cannot change a width. Chest width is approximated by the outer edges of the lungs. Both widths are horizontal, so stretching the image sideways does not change the ratio.")
fig("ctr", "CTR measured on the reference masks of two training images. They illustrate the idea and do not show accuracy.", 4.7)
p("We report two cut-offs: the clinical 0.50, and one chosen on validation data. AP films enlarge the heart, so PA and AP are also reported separately. Effusion can hide the lung edge and distort the ratio.")
h(2, "9.2 Image-level classification")
p("DenseNet-121 [9] connects each layer to all earlier layers in its block, which helps features and gradients flow. We start from weights learned on ImageNet photographs (**transfer learning**), because general features such as edges carry over. A patient can have both findings, so the two outputs are independent. Each uses a sigmoid and binary cross-entropy:")
eq(t("p = "), frac("1", cat(t("1 + "), sup("e", "−s"))), t(" ,    "), sub("L", "BCE"), t(" = −"), par("y log p + (1 − y) log(1 − p)", "[", "]"))
h(2, "9.3 Weakly supervised localisation")
p("The final layer gives each feature map _{F}_ a weight _{w}_ for each finding _{c}_. The weighted sum shows where the evidence was, and is called a **class activation map** [10]:")
eq(sub("M", "c"), t("(x, y) = ReLU"), par(summ("k", "", cat(sub("w", "ck"), t(" "), sub("F", "k"), t("(x, y)")))))
p("For this network design it gives the same map as Grad-CAM up to a constant factor. We keep the region around the peak that is at least half as strong as the peak and draw a box around it. The value of one half was fixed in advance, because all boxes are in the test set and none is available for tuning. The map is coarse and shows what influenced the network, not the outline of disease.")

# ------------------------------------------------------------------ 10
h(1, "10. Evaluation metrics")
h(2, "10.1 The four counts")
p("Every metric starts from comparing a prediction with the reference. For the heart, a **true positive (TP)** is a heart pixel marked as heart. A **false positive (FP)** is marked as heart but is not. A **false negative (FN)** is a missed heart pixel. A **true negative (TN)** is correctly left out. For classification, the same counts apply to images instead of pixels.")
fig("overlap", "Left: the four counts for two overlapping regions. Right: Dice and IoU for the same overlap.", 5.4)
h(2, "10.2 Segmentation metrics")
eq(t("Dice = "), frac("2 TP", "2 TP + FP + FN"), t(" ,     IoU = "), frac("TP", "TP + FP + FN"), t(" ,     Dice = "), frac("2 IoU", "1 + IoU"))
eq(t("Precision = "), frac("TP", "TP + FP"), t(" ,     Recall = "), frac("TP", "TP + FN"), t(" ,     Specificity = "), frac("TN", "TN + FP"))
tb("What each segmentation metric tells us", ["Metric", "Question it answers", "Note"], [["Dice", "How well do the regions overlap?", "Main metric. Identical to the pixel-level F1 score"], ["IoU", "Same, but stricter", "Always ranks one image the same way as Dice"], ["Precision", "How much of the marked area is right?", "Low when the region spills over"], ["Recall", "How much of the organ was found?", "Low when parts are missing"], ["Specificity", "How much of the rest was left alone?", "High even for poor masks, because background is large"]], [1.4, 3.2, 3.9])
p("**Worked example.** In a 16-pixel image, let TP = 1, FP = 1, FN = 1 and TN = 13. Dice is 2/4 = 0.50 and IoU is 1/3 = 0.33. Yet specificity is 13/14 = 0.93, and plain accuracy is 14/16 = 0.88. Half the object was missed and accuracy still looks good. That is why we do not report pixel accuracy.")
p("Scores are computed for each image and then averaged, so every patient counts equally. If the reference and the prediction are both empty, the score is 1. If only one is empty, Dice is 0. The code refuses masks of different shapes, an error that can silently produce scores above 1.")
h(2, "10.3 Classification metrics")
tb("Classification metrics", ["Metric", "Meaning"], [["Sensitivity (recall)", "Share of ill patients\u2019 images that are detected: TP / (TP + FN)"], ["Specificity", "Share of images without the finding that are cleared: TN / (TN + FP)"], ["Precision", "Share of positive calls that are right: TP / (TP + FP)"], ["F1 score", "Balance of precision and recall"], ["Confusion matrix", "The four counts in one table"], ["ROC-AUC", "Chance that a random positive image scores above a random negative one. 0.5 is guessing and 1.0 is perfect"], ["Average precision", "Summary of precision over all recall levels"], ["Macro AUC", "Mean of the two findings\u2019 AUCs"]], [2.2, 6.4])
p("ROC-AUC uses no cut-off. The other metrics do, so we choose the cut-off on validation data by maximising **Youden\u2019s index** [21]:")
eq(t("J = sensitivity + specificity − 1"))
p("Our subset contains far more disease than a normal clinic. Precision and F1 depend on how common a disease is, so their values here will not carry over to a hospital.")
h(2, "10.4 Localisation metrics")
ul(["**Box IoU**: shared area of the two boxes divided by their combined area.", "**Localisation accuracy**: share of boxes with IoU of at least 0.10, 0.25 or 0.50. Low limits are included because activation maps are coarse.", "**Pointing game**: share of images where the hottest point lies inside the radiologist\u2019s box.", "**Heart box check**: IoU between a box around the predicted heart and the radiologist\u2019s cardiomegaly box. This is our only check against human annotation of the heart."])
p("We test only boxes that match a known finding, so we do not report detection precision. That would need boxes for every finding on every image.")
h(2, "10.5 Uncertainty")
p("A single average hides how much it depends on the patients who happened to be tested. We use the **bootstrap**: draw patients at random with replacement, recompute the metric, and repeat 1,000 times. The middle 95% of the values is the confidence interval. We draw patients, not images, because images of one patient are related.")

# ------------------------------------------------------------------ 11
h(1, "11. Experiments")
tb("Planned experiments", ["No.", "Experiment", "Question", "Status"], [["1", "Lecture methods, default and tuned", "How far can brightness clustering go on lungs?", "Tuned on validation; test set pending"], ["2", "Baseline U-Net", "How well can lungs and heart be learned?", "Code ready, not trained"], ["3", "Attention U-Net", "Do attention gates help?", "Code ready, not trained"], ["4", "Classical against deep", "Lungs only: same images and metrics", "Waits for 1-3"], ["5", "CTR, classifier and localisation", "Can the two findings be detected?", "Code ready, not trained"]], [.6, 2.7, 3.5, 2])
p("Experiment 4 compares lungs only, because the lecture methods do not produce a heart mask. Results will also be split by PA/AP view and by whether effusion or cardiomegaly is present, since disease changes how the lungs look. Failure cases will be picked by rank (worst, median and best Dice) and not by eye.")

# ------------------------------------------------------------------ 12
h(1, "12. Current status and verification")
h(2, "12.1 What has been checked")
p("All 37 automated tests pass. They show that the code does what it should. They say nothing about how accurate a trained model will be.")
tb("Main checks", ["Area", "What was confirmed"], [["Lecture examples", "K-means reproduces the lecture\u2019s first centre update. The Otsu threshold matches the lecture\u2019s 124 within 3 grey levels, and OpenCV\u2019s within 1"], ["Clustering", "Every method finds lung shapes in a synthetic image with Dice above 0.93"], ["Metrics", "Hand-calculated values match; masks of different shapes are rejected"], ["Data split", "No patient is in two splits, and no image is repeated"], ["Networks", "Output shapes are correct, gradients reach every weight, and a tiny network can learn one synthetic batch"], ["Training code", "A stopped run resumes at the right epoch (synthetic data, CPU)"], ["Evaluation code", "Perfect masks score 1; enlarged synthetic hearts are separated by CTR"], ["Optimizers", "All four strategies run within their budget"], ["Mask alignment", "Decoded masks fit the organs on the real X-rays we viewed, with left and right correct"]], [1.8, 6.8])
p("The whole chain, from preparation to notebooks, also ran on 12 real X-rays with untrained networks. The scores from that run have no meaning and are not reported.")
h(2, "12.2 Errors found on the way")
ul(["Outside air was mistaken for lung (Section 7.2). Fixed by removing it before clustering.", "In the CTR evaluation, a label column and a box coordinate had the same name, which stopped the radiologist-box check. Fixed, and now tested.", "A figure failed when the two findings had different numbers of images. Fixed, and now tested."])
h(2, "12.3 What has not been done")
ul(["No project model has been trained.", "Training on the graphics card has not been tested. All tests ran on the processor.", "There are no test-set results, so we draw no conclusion about classical against deep methods."])
tb("Results to be added after the experiments", ["Result", "Command", "Output file"], [["Lung Dice, classical", "`Evaluate.py traditional`", "`seg_traditional.json`"], ["Lung and heart Dice, networks", "`Evaluate.py seg --exp unet`", "`seg_unet.json`"], ["Cardiomegaly from CTR", "`Evaluate.py ctr --exp unet`", "`ctr_unet.json`"], ["Classification", "`Evaluate.py cls`", "`cls.json`"], ["Localisation", "`Evaluate.py loc`", "`loc.json`"]], [2.6, 3.4, 2.5])

# ------------------------------------------------------------------ 13
h(1, "13. Discussion")
h(2, "13.1 Classical and deep methods: differences known in advance")
tb("Differences that follow from the methods themselves", ["Aspect", "Lecture methods", "U-Net"], [["Training data", "A few images for tuning", "About 2,000 masks"], ["Information used", "Brightness, plus simple shape rules", "Brightness, shape, position and context"], ["Explaining a result", "Easy: every step is visible", "Hard"], ["Heart segmentation", "Not possible from brightness alone", "Possible in principle"], ["Hardware", "Ordinary processor", "Graphics card for training"]], [2, 3.2, 3.4])
p("Which method is more accurate, and by how much, is a question for the experiments.")
h(2, "13.2 Limitations")
ul(["**The reference masks come from a model.** A high Dice will mean agreement with HybridGNet, not proof of correct anatomy. U-Net may also have an advantage, because it can learn that model\u2019s habits.", "**Disease labels contain errors**, so even a perfect classifier would not score perfectly against them.", "**The heart box check covers cardiomegaly cases only** and uses 137 boxes.", "**The subset is enriched with disease** and comes from one hospital. Performance elsewhere may be lower.", "**CTR is a simple measure.** Posture, breathing and AP projection change it.", "**One random seed** is planned for each network, so small differences between U-Net and Attention U-Net should not be over-read."])
h(2, "13.3 Ethical considerations")
ul(["The images are public and de-identified. We make no attempt to identify patients.", "This is a student project, not a medical device. It must not be used for diagnosis.", "A missed finding and a false alarm have different costs, so a cut-off for real use would need doctors to decide.", "Performance may differ by sex, age or image type. The metadata allows this to be checked, and it should be before any wider claim."])

# ------------------------------------------------------------------ 14
h(1, "14. Conclusion and future work")
p("We designed and built a complete, tested pipeline that links the clustering methods of Lecture 8 to modern segmentation networks. The main decision was to follow the annotations: segment anatomy where masks exist, measure the heart to detect cardiomegaly, and keep image-level classification separate. After tuning, the best lecture methods reach a mean lung Dice of about {:.2f} on held-back validation images, with some complete failures. The networks are still to be trained and compared with them.".format(CC["kmeans"]["tuned"]["dice"]))
p("Next steps, in order:")
ul(["Measure memory use and speed on the graphics card.", "Train the two segmentation networks and the classifier.", "Run the test set once, then complete the results, discussion and slides."], num=True)
p("Later work could add expert-drawn masks for a stronger test, repeat training with several seeds, test on another hospital\u2019s images, and add texture features, which the lecture mentions, to the clustering methods.")

# ------------------------------------------------------------------ refs
h(1, "References")
for i, r in enumerate(["N. Otsu, \u201cA threshold selection method from gray-level histograms,\u201d IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62-66, 1979.", "S. P. Lloyd, \u201cLeast squares quantization in PCM,\u201d IEEE Transactions on Information Theory, vol. 28, no. 2, pp. 129-137, 1982.",
 "D. Comaniciu and P. Meer, \u201cMean shift: a robust approach toward feature space analysis,\u201d IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, no. 5, pp. 603-619, 2002.", "J. H. Ward, \u201cHierarchical grouping to optimize an objective function,\u201d Journal of the American Statistical Association, vol. 58, no. 301, pp. 236-244, 1963.",
 "O. Ronneberger, P. Fischer and T. Brox, \u201cU-Net: convolutional networks for biomedical image segmentation,\u201d MICCAI, 2015.", "O. Oktay et al., \u201cAttention U-Net: learning where to look for the pancreas,\u201d arXiv:1804.03999, 2018.", "X. Wang et al., \u201cChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases,\u201d CVPR, 2017.",
 "N. Gaggion et al., \u201cCheXmask: a large-scale dataset of anatomical segmentation masks for multi-center chest x-ray images,\u201d Scientific Data, vol. 11, art. 511, 2024. doi:10.1038/s41597-024-03358-1.", "G. Huang, Z. Liu, L. van der Maaten and K. Q. Weinberger, \u201cDensely connected convolutional networks,\u201d CVPR, 2017.", "B. Zhou et al., \u201cLearning deep features for discriminative localization,\u201d CVPR, 2016.",
 "C. S. Danzer, \u201cThe cardiothoracic ratio: an index of cardiac enlargement,\u201d American Journal of the Medical Sciences, vol. 157, no. 4, pp. 513-554, 1919.", "K. Zuiderveld, \u201cContrast limited adaptive histogram equalization,\u201d in Graphics Gems IV, Academic Press, 1994.", "J. Bergstra and Y. Bengio, \u201cRandom search for hyper-parameter optimization,\u201d Journal of Machine Learning Research, vol. 13, pp. 281-305, 2012.",
 "J. Bergstra, R. Bardenet, Y. Bengio and B. K\u00e9gl, \u201cAlgorithms for hyper-parameter optimization,\u201d NeurIPS, 2011.", "K. Deb et al., \u201cA fast and elitist multiobjective genetic algorithm: NSGA-II,\u201d IEEE Transactions on Evolutionary Computation, vol. 6, no. 2, pp. 182-197, 2002.", "T. Akiba et al., \u201cOptuna: a next-generation hyperparameter optimization framework,\u201d KDD, 2019.",
 "S. Ioffe and C. Szegedy, \u201cBatch normalization: accelerating deep network training by reducing internal covariate shift,\u201d ICML, 2015.", "F. Milletari, N. Navab and S.-A. Ahmadi, \u201cV-Net: fully convolutional neural networks for volumetric medical image segmentation,\u201d 3DV, 2016.", "I. Loshchilov and F. Hutter, \u201cDecoupled weight decay regularization,\u201d ICLR, 2019.", "P. Micikevicius et al., \u201cMixed precision training,\u201d ICLR, 2018.", "W. J. Youden, \u201cIndex for rating diagnostic tests,\u201d Cancer, vol. 3, no. 1, pp. 32-35, 1950."], 1):
    p(f"[{i}] {r}", None, '<w:spacing w:after="70"/><w:ind w:left="480" w:hanging="480"/>')
p("Lecture source: W. Al-Atabany, \u201cClustering and Segmentation,\u201d Lecture 8, CIT643 Image Processing, Nile University.")

# ------------------------------------------------------------------ appendix
h(1, "Appendix A. Code guide")
tb("Main files", ["File", "Purpose"], [["`Models.py`", "U-Net, Attention U-Net, DenseNet classifier"], ["`DataGenerator2D.py`", "Image loading and augmentation"], ["`Evaluation_matrices.py`", "Metrics and the training loss"], ["`Annotations.py`", "Labels, boxes, mask decoding, subset selection, split check"], ["`Preprocessing.py`", "Loading, resizing, contrast, scaling"], ["`Traditional_segmentation.py`", "The lecture methods and the lung clean-up steps"], ["`Parameter_optimization.py`", "Search ranges and the four strategies"], ["`Optimize_traditional.py`, `Confirm_traditional.py`", "Tuning, and the check on held-back images"], ["`Train.py`", "Training, checkpoints, resuming, logging"], ["`Evaluate.py`", "Test-set evaluation"], ["`Inference.py`", "Prediction for one X-ray"], ["`Visualization.py`", "Figures"], ["`DATA ORGANIZER/`", "Download and preparation of the data"], ["`ModelWeights_Normal/`", "Trained weights and training logs"], ["`*.ipynb`", "One notebook per model, plus data, lecture methods and testing"], ["`report/`", "This report and the scripts that build it"], ["`configs/`", "All settings"], ["`tests/`", "The 37 tests"]], [3.4, 5.2])
h(1, "Appendix B. How to run the project")
D.code(["python \"DATA ORGANIZER/download_data.py\" metadata", "python \"DATA ORGANIZER/download_data.py\" manifest", "python \"DATA ORGANIZER/download_data.py\" images", "python \"DATA ORGANIZER/download_data.py\" masks", "python \"DATA ORGANIZER/prepare_data.py\"", "python Optimize_traditional.py", "python Confirm_traditional.py", "python Train.py --exp unet", "python Train.py --exp attention_unet", "python Train.py --exp classifier", "python Evaluate.py traditional", "python Evaluate.py seg --exp unet", "python Evaluate.py seg --exp attention_unet", "python Evaluate.py ctr --exp unet", "python Evaluate.py cls", "python Evaluate.py loc"])
h(1, "Appendix C. Glossary")
tb("Terms used in this report", ["Term", "Meaning"], [["Activation map", "Heat map of the regions that raised a class score"], ["AP / PA", "Direction of the X-ray beam: front to back, or back to front"], ["Bootstrap", "Repeated resampling to estimate uncertainty"], ["Cardiomegaly", "Enlarged heart"], ["Checkpoint", "Saved state of a network"], ["CTR", "Cardiothoracic ratio: heart width divided by chest width"], ["Effusion", "Fluid between the lung and the chest wall"], ["Epoch", "One pass through the training images"], ["Ground truth / reference", "The labels a prediction is compared with"], ["Mediastinum", "The central part of the chest between the lungs"], ["Overfitting", "Learning the training examples instead of the general pattern"], ["Validation set", "Data for making choices; separate from the final test"]], [2.4, 6.2])

if __name__ == "__main__":
    D.save("report/report.docx", TITLE); print("figures", D.nf, "tables", D.nt, "equations", D.ne)
