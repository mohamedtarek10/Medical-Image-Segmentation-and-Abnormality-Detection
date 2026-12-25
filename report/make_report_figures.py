"""Figures for the report that need no trained model. Usage: python report/make_report_figures.py
Example images come from the TRAIN split. Needs prepared data."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import Parameter_optimization as O; import Traditional_segmentation as T; import Visualization as V
from DataGenerator2D import augment
from Preprocessing import clahe, read_gray, resize, window
from Utils import load_json, load_yaml

OUT = "report/figures"; cfg = load_yaml("configs/dataset.yaml"); IMG, MSK = Path(cfg["cache_dir"]), Path(cfg["masks_dir"])
BLUE, ORANGE, AQUA, YEL = V.SERIES


def box(a, x, y, w, h, t, c="#ffffff", ec=V.AXIS, fs=8.5, ink=V.INK):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=c, ec=ec, lw=1.1)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=ink)


def arrow(a, p, q, c=V.INK2, **k): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, shrinkA=0, shrinkB=0, **k))


def blank(w, h, x, y):
    f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, x); a.set_ylim(0, y); a.axis("off"); return f, a


def pipeline():
    f, a = blank(7.2, 4.3, 12, 7.2); L = "#cce3fd"
    box(a, .1, 5.7, 3.4, 1.2, "NIH ChestX-ray14\n2,800 patients"); box(a, 4.3, 5.7, 3.4, 1.2, "Preprocessing\n512 px, contrast, scaling"); box(a, 8.5, 5.7, 3.4, 1.2, "Patient-level split\ntrain / validation / test")
    arrow(a, (3.5, 6.3), (4.3, 6.3)); arrow(a, (7.7, 6.3), (8.5, 6.3)); a.plot([2.9, 10.2], [5.2, 5.2], color=V.INK2, lw=1.2); a.plot([10.2, 10.2], [5.7, 5.2], color=V.INK2, lw=1.2)
    for x, m, o in ((1, "Lecture 8 clustering\n5 methods", "Lung mask"), (7, "U-Net\nattention gates off or on", "Right lung, left lung\nand heart masks")):
        c = x + 1.9; box(a, x, 3.5, 3.8, 1.2, m, L, BLUE); box(a, x, 1.8, 3.8, 1.1, o); arrow(a, (c, 5.2), (c, 4.7)); arrow(a, (c, 3.5), (c, 2.9)); arrow(a, (c, 1.8), (c, 1.2))
    box(a, 1, .1, 9.8, 1.1, "Same test images and metrics (Dice, IoU, precision, recall)\nagainst the CheXmask reference", "#efefef")
    V.save(f, "pipeline", OUT)


def unet():
    f, a = blank(7.2, 3.9, 14.4, 7.6); ch = [32, 64, 128, 256, 512]; sz = [512, 256, 128, 64, 32]
    X = lambda i: .2 + 1.35 * i; Y = lambda i: 5.9 - 1.35 * i
    for i in range(5):
        x = X(i) if i < 4 else 6.35
        box(a, x, Y(i), 1.7, .85, f"{ch[i]} ch\n{sz[i]}²", "#cce3fd", BLUE, 7.5)
        if i < 4:
            xr = 12.5 - 1.35 * i; box(a, xr, Y(i), 1.7, .85, f"{ch[i]} ch\n{sz[i]}²", "#fde0cf", ORANGE, 7.5); arrow(a, (x + 1.7, Y(i) + .42), (xr, Y(i) + .42), V.INK2, linestyle="--")
            nx = X(i + 1) if i < 3 else 6.35; arrow(a, (x + 1.5, Y(i)), (nx + .4, Y(i + 1) + .85), BLUE)
            fx = (12.5 - 1.35 * (i + 1)) if i < 3 else 6.35; arrow(a, (fx + 1.3, Y(i + 1) + .85), (xr + .3, Y(i)), ORANGE)
    a.text(1.05, 7.0, "X-ray, 1 channel", ha="center", fontsize=8); a.text(13.35, 7.0, "4-class map", ha="center", fontsize=8); a.text(7.2, 6.5, "skip connections", ha="center", fontsize=8, color=V.INK2)
    a.text(.2, .55, "Encoder: 2 convolutions,\nthen max-pool", fontsize=8, va="center"); a.text(14.2, .55, "Decoder: up-convolution,\nconcatenate skip, 2 convolutions", fontsize=8, va="center", ha="right")
    V.save(f, "unet", OUT)


def overlap():
    f, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6)); a.axis("off"); a.set_aspect("equal"); a.set_xlim(0, 7); a.set_ylim(0, 4)
    a.add_patch(Circle((2.8, 2), 1.6, fc=BLUE, alpha=.4)); a.add_patch(Circle((4.2, 2), 1.6, fc=ORANGE, alpha=.4))
    for x, t in ((1.9, "FN"), (3.5, "TP"), (5.1, "FP")): a.text(x, 2, t, ha="center", va="center", fontsize=11)
    a.text(1.7, 3.75, "reference", ha="center", fontsize=8); a.text(5.3, 3.75, "prediction", ha="center", fontsize=8); a.text(6.6, .3, "TN", fontsize=11)
    i = np.linspace(0, 1, 100); b.plot(i, 2 * i / (1 + i), color=BLUE, lw=2); b.plot(i, i, color=V.AXIS, lw=1, ls="--"); b.set(xlabel="IoU", ylabel="Dice"); b.set_title("Dice is never below IoU", loc="left")
    f.tight_layout(); V.save(f, "overlap", OUT)


def tuning(G, mk, names):
    """Lecture parameter rules and tuned masks; needs Optimize_traditional.py to have run."""
    mt = Path("results/metrics")
    if not (mt / "classical_best.json").exists(): return
    S, B = load_json(mt / "classical_search.json"), load_json(mt / "classical_best.json"); f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for z, k, y, t in ((a, "sse_elbow", "mean SSE per pixel", "SSE against k"), (b, "k_sweep", "mean lung Dice", "Validation Dice against k")):
        x = [int(i) for i in S[k]]; z.plot(x, list(S[k].values()), color=BLUE, lw=2, marker="o", ms=5); z.set_xticks(x); z.set(xlabel="number of clusters k", ylabel=y); z.set_title(t, loc="left")
    a.set_ylim(0); b.set_ylim(0, 1); f.tight_layout(); V.save(f, "ksweep", OUT); R = []
    for n in names:
        i = resize(G[n], 256); R.append([(i, np.isin(resize(mk[n], 256, mask=True), (1, 2)).astype(np.uint8))] + [(i, T.segment_lungs(i, m, B[m]["params"]).astype(np.uint8)) for m in T.METHODS])
    V.panels(R, ["reference", "fixed T", "Otsu", "k-means", "mean shift", "hierarchical"], "classical_tuned", legend=False, root=OUT)


if __name__ == "__main__":
    pipeline(); unet(); overlap()
    tr = pd.read_csv(cfg["manifest"]); names = tr[(tr.split == "train") & (tr["view"] == "PA")].image.head(4).tolist()
    G, mk = {n: read_gray(IMG / n) for n in names}, {n: read_gray(MSK / n) for n in names}
    a = names[:3]; V.panels([[G[n], window(G[n]), clahe(window(G[n])), (G[n], mk[n])] for n in a], ["original", "windowed", "CLAHE", "CheXmask reference"], "preprocessing", root=OUT)
    rng = np.random.default_rng(3); p = load_yaml("configs/training.yaml")["augment"]; n = names[0]
    V.panels([[(G[n], mk[n])] + [augment(G[n], mk[n], rng, p) for _ in range(3)]], ["original", "augmented 1", "augmented 2", "augmented 3"], "augmentation", root=OUT)
    x = window(resize(G[n], 256)); body = T.body_region(x, 15); w = T.within_group_variance(x[body]); w[~np.isfinite(w)] = np.nan; t = T.otsu_threshold(x[body])
    f, (q, r) = plt.subplots(1, 2, figsize=(7.2, 2.6)); q.bar(np.arange(256), np.bincount(x[body], minlength=256), width=1, color=BLUE); r.plot(w, color=BLUE, lw=2)
    for z in (q, r): z.axvline(t, color=V.INK, lw=1, ls="--"); z.set_xlabel("grey level")
    q.set_ylabel("pixels"); q.set_title("Histogram inside the body", loc="left"); r.set_ylabel("within-group variance"); r.set_title(f"Minimum at T = {t}", loc="left"); f.tight_layout(); V.save(f, "otsu", OUT)
    R = []
    for n in names[:4]:
        i = resize(G[n], 256); R.append([(i, np.isin(resize(mk[n], 256, mask=True), (1, 2)).astype(np.uint8))] + [(i, T.segment_lungs(i, m, {**O.DEFAULTS[m], **O.DEFAULT_COMMON}).astype(np.uint8)) for m in T.METHODS])
    V.panels(R, ["reference", "fixed T", "Otsu", "k-means", "mean shift", "hierarchical"], "classical", legend=False, root=OUT)
    tuning(G, mk, names[:4])
