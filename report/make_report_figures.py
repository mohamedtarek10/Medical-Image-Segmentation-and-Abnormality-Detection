"""Figures for the report that need no trained model. Usage: python report/make_report_figures.py
Example images come from the TRAIN split, except the box examples (all NIH boxes are in the test set)."""
import io, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import Evaluation_matrices as M; import Parameter_optimization as O; import Traditional_segmentation as T; import Visualization as V
from Annotations import load_boxes, load_metadata, rle_decode
from DataGenerator2D import augment
from Preprocessing import clahe, read_gray, resize, scale_box, window
from Utils import load_json, load_yaml

OUT = "report/figures"; cfg = load_yaml("configs/dataset.yaml"); RAW = Path(cfg["images_dir"])
BLUE, ORANGE, AQUA, YEL = V.SERIES


def box(a, x, y, w, h, t, c="#ffffff", ec=V.AXIS, fs=8.5, ink=V.INK):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=c, ec=ec, lw=1.1)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=ink)


def arrow(a, p, q, c=V.INK2, **k): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, shrinkA=0, shrinkB=0, **k))


def blank(w, h, x, y):
    f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, x); a.set_ylim(0, y); a.axis("off"); return f, a


def pipeline():
    f, a = blank(7.2, 4.3, 12, 7.2); L = "#cce3fd"
    box(a, .1, 5.7, 3.4, 1.2, "NIH ChestX-ray14\n9,925 images selected"); box(a, 4.3, 5.7, 3.4, 1.2, "Preprocessing\n512 px, contrast, scaling"); box(a, 8.5, 5.7, 3.4, 1.2, "Patient-level split\ntrain / validation / test")
    arrow(a, (3.5, 6.3), (4.3, 6.3)); arrow(a, (7.7, 6.3), (8.5, 6.3))
    for x, t in ((.1, "Lecture 8 clustering\nlungs only"), (4.3, "U-Net / Attention U-Net\nlungs + heart"), (8.5, "DenseNet-121\nimage-level labels")): box(a, x, 3.5, 3.4, 1.2, t, L, BLUE); 
    a.plot([1.8, 10.2], [5.2, 5.2], color=V.INK2, lw=1.2); a.plot([10.2, 10.2], [5.7, 5.2], color=V.INK2, lw=1.2)
    for x in (1.8, 6, 10.2): arrow(a, (x, 5.2), (x, 4.7))
    for x, t in ((.1, "Dice, IoU against\nCheXmask"), (4.3, "Dice, IoU; heart width /\nchest width = CTR"), (8.5, "Probability +\nactivation map")): box(a, x, 1.8, 3.4, 1.1, t); arrow(a, (x + 1.7, 3.5), (x + 1.7, 2.9))
    for x, t in ((.1, "SEGMENTATION\nCOMPARISON"), (4.3, "CARDIOMEGALY\nby measurement"), (8.5, "CARDIOMEGALY, EFFUSION\nclassification, localisation")): box(a, x, .1, 3.4, 1.1, t, "#efefef", fs=7.6); arrow(a, (x + 1.7, 1.8), (x + 1.7, 1.2))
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


def masks_for(names):
    """Reads needed rows from the CheXmask CSV; works while that file is still downloading (.part)."""
    src = Path(cfg["chexmask_csv"]); src = src if src.exists() else Path(str(src) + ".part"); raw = src.open("rb").read(500_000_000); d = pd.read_csv(io.BytesIO(raw[:raw.rfind(b"\n") + 1]))
    out = {}
    for r in d[d["Image Index"].isin(names) & (d["Dice RCA (Mean)"] >= cfg["min_rca"])].to_dict("records"):
        m = np.zeros((1024, 1024), np.uint8)
        for k, c in ((1, "Right Lung"), (2, "Left Lung"), (3, "Heart")): m[rle_decode(r[c], (1024, 1024)) > 0] = k
        out[r["Image Index"]] = resize(m, 512, mask=True)
        if len(out) >= 40: break
    return out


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
    man = pd.read_csv(cfg["manifest"]); meta = load_metadata(cfg["annotations_dir"]); L = meta.labels.str.get_dummies("|").sum().drop("No Finding").sort_values(ascending=False)
    V.bars({k.replace("_", " "): v for k, v in L.items()}, "images", "Images per finding in the full NIH dataset", "labels", fmt="{:,.0f}", root=OUT)
    b = load_boxes(cfg["annotations_dir"]); rows, bx = [], {}
    for i, t in enumerate(cfg["targets"]):
        s = b[(b.label == t) & b.image.isin(man.image)].head(4); rows.append([resize(read_gray(RAW / n), 512) for n in s.image])
        for j, r in enumerate(s.itertuples()): bx[i, j] = [scale_box((r.x, r.y, r.w, r.h))]
    V.panels(rows, [""] * 4, "boxes", cfg["targets"], bx, legend=False, root=OUT)
    tr = man[(man.split == "train") & (man["view"] == "PA")]; mk = masks_for(set(tr.image)); tr = tr[tr.image.isin(mk)]; names = tr.image.tolist(); print("masks", len(mk))
    G = {n: resize(read_gray(RAW / n), 512) for n in names}
    a = names[:3]; V.panels([[G[n], window(G[n]), clahe(window(G[n])), (G[n], mk[n])] for n in a], ["original", "windowed", "CLAHE", "CheXmask reference"], "preprocessing", root=OUT)
    rng = np.random.default_rng(3); p = load_yaml("configs/training.yaml")["segmentation"]["augment"]; n = names[0]
    V.panels([[(G[n], mk[n])] + [augment(G[n], mk[n], rng, p) for _ in range(3)]], ["original", "augmented 1", "augmented 2", "augmented 3"], "augmentation", root=OUT)
    x = window(resize(G[n], 256)); body = T.body_region(x, 15); w = T.within_group_variance(x[body]); w[~np.isfinite(w)] = np.nan; t = T.otsu_threshold(x[body])
    f, (q, r) = plt.subplots(1, 2, figsize=(7.2, 2.6)); q.bar(np.arange(256), np.bincount(x[body], minlength=256), width=1, color=BLUE); r.plot(w, color=BLUE, lw=2)
    for z in (q, r): z.axvline(t, color=V.INK, lw=1, ls="--"); z.set_xlabel("grey level")
    q.set_ylabel("pixels"); q.set_title("Histogram inside the body", loc="left"); r.set_ylabel("within-group variance"); r.set_title(f"Minimum at T = {t}", loc="left"); f.tight_layout(); V.save(f, "otsu", OUT)
    R = []
    for n in names[:4]:
        i = resize(G[n], 256); R.append([(i, np.isin(resize(mk[n], 256, mask=True), (1, 2)).astype(np.uint8))] + [(i, T.segment_lungs(i, m, {**O.DEFAULTS[m], **O.DEFAULT_COMMON}).astype(np.uint8)) for m in T.METHODS])
    V.panels(R, ["reference", "fixed T", "Otsu", "k-means", "mean shift", "hierarchical"], "classical", legend=False, root=OUT)
    c = tr[tr.Cardiomegaly == 1].image.tolist()[:1] + tr[tr.labels == "No Finding"].image.tolist()[:1]; f, ax = plt.subplots(1, 2, figsize=(6.4, 3.4))
    for z, n in zip(ax, c):
        m = mk[n]; z.imshow(V.overlay(G[n], m)); z.axis("off"); h, l = M.mask_box(m == 3), M.mask_box((m == 1) | (m == 2))
        for (bb, yy, s) in ((h, h[1] + h[3] / 2, "heart"), (l, min(l[1] + l[3] + 14, 500), "chest")): z.annotate("", (bb[0], yy), (bb[0] + bb[2], yy), arrowprops=dict(arrowstyle="<->", color="black" if s == "chest" and yy > 480 else "white", lw=1.8, shrinkA=0, shrinkB=0)); z.text(bb[0] + bb[2] / 2, yy - 7, s, color="white", ha="center", fontsize=8, path_effects=[pe.withStroke(linewidth=2, foreground="black")])
        z.set_title(f"{'Cardiomegaly' if n == c[0] else 'No Finding'} label: CTR {M.cardiothoracic_ratio((m == 1) | (m == 2), m == 3):.2f}")
    f.tight_layout(); V.save(f, "ctr", OUT)
    tuning(G, mk, names[:4])
