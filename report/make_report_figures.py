"""Figures for the report. Usage: python report/make_report_figures.py
Method examples come from the TRAIN split, result figures from the TEST split. Needs prepared data."""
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
    f, a = blank(7.2, 5.3, 12, 7.2); L = "#cce3fd"
    box(a, .1, 5.7, 3.4, 1.2, "NIH ChestX-ray14\n2,800 patients"); box(a, 4.3, 5.7, 3.4, 1.2, "Preprocessing\n512 px, contrast, scaling"); box(a, 8.5, 5.7, 3.4, 1.2, "Patient-level split\ntrain / validation / test")
    arrow(a, (3.5, 6.3), (4.3, 6.3)); arrow(a, (7.7, 6.3), (8.5, 6.3)); a.plot([1.8, 10.2], [5.2, 5.2], color=V.INK2, lw=1.2); a.plot([10.2, 10.2], [5.7, 5.2], color=V.INK2, lw=1.2)
    for x, m, o in ((.1, "Lecture 8 clustering\n5 methods", "Lung mask"), (4.3, "Graph cut with an\naverage shape", "Right lung, left lung\nand heart masks"), (8.5, "U-Net\nattention gates off or on", "Right lung, left lung\nand heart masks")):
        c = x + 1.7; box(a, x, 3.5, 3.4, 1.2, m, L, BLUE); box(a, x, 1.8, 3.4, 1.1, o); arrow(a, (c, 5.2), (c, 4.7)); arrow(a, (c, 3.5), (c, 2.9)); arrow(a, (c, 1.8), (c, 1.2))
    box(a, .1, .1, 11.8, 1.1, "Same test images and metrics (Dice, IoU, precision, recall)\nagainst the CheXmask reference", "#efefef")
    arrow(a, (6, .1), (6, -.5)); box(a, .1, -1.6, 11.8, 1.1, "Heart width / chest width, measured with every method\nenlarged heart or not, against the NIH label", L, BLUE); a.set_ylim(-1.7, 7.2)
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


def graph_cut(G, mk, names):
    """How the graph cut works, on training images; needs Graph_cut.py to have run."""
    if not Path("results/metrics/graph_cut_best.json").exists(): return
    import Graph_cut as C
    s = C.load_shape(cfg); p = load_json("results/metrics/graph_cut_best.json")["params"]; f, ax = plt.subplots(len(names), 5, figsize=(11.5, 2.35 * len(names)), squeeze=False)
    for k, (r, n) in enumerate(zip(ax, names)):
        x = resize(G[n], 256); w = window(x); U = C.pixel_cost(w, s["fixed"], p["weight"]); im = None
        for a, i, t in zip(r, (x, None, V.overlay(x, U.argmin(0)), V.overlay(x, C.segment(G[n], s, p)), V.overlay(x, resize(mk[n], 256, mask=True))), ("X-ray", "average heart shape", "cheapest label per pixel", "after the graph cut", "reference")):
            if i is None: im = a.imshow(s["fixed"][3], cmap="magma", vmin=0, vmax=1)
            else: a.imshow(i, cmap="gray")
            a.axis("off")
            if k == 0: a.set_title(t, fontsize=10)
    f.tight_layout(); V.save(f, "graph_cut", OUT)


def results():
    """Test-set figures; needs the trained U-Net with attention, Evaluate.py and Heart_size.py."""
    import Heart_size as H; import Graph_cut as C; shape = C.load_shape(cfg)
    from Inference import clean, load, predict_mask
    e = "unet_attention"; mt = Path("results/metrics")
    if not (mt / f"heart_size_{e}.json").exists(): return
    log = pd.read_csv(f"ModelWeights_Normal/{e}/log.csv"); V.training_curves(log, "", "training", root=OUT)
    net, c = load(e); B = load_json(mt / "classical_best.json"); U, D = load_json(mt / f"heart_size_{e}.json"), load_json(mt / "heart_size_traditional.json")
    unet_mask = lambda x: clean(predict_mask(net, x, c["size"])); s = pd.read_csv(mt / f"seg_{e}.csv"); s = s[s.region == "heart"].sort_values("dice").reset_index(drop=True); R, L = [], []
    for k, w in ((0, "worst"), (len(s) // 2, "median"), (len(s) - 1, "best")):
        x, m = read_gray(IMG / s.image[k]), read_gray(MSK / s.image[k]); i = resize(x, 256); L.append(f"{w}: heart Dice {s.dice[k]:.2f}")
        R.append([x, (x, m), (x, predict_mask(net, x, c["size"])), (i, T.segment_lungs(i, "otsu", B["otsu"]["params"]).astype(np.uint8)), (i, C.segment(x, shape, load_json(mt / "graph_cut_best.json")["params"]))])
    V.panels(R, ["X-ray", "reference", "U-Net", "Otsu", "graph cut"], "cases", L, root=OUT)
    best = max(D, key=lambda m: D[m]["PA"]["validation"]["auc"]); du = pd.read_csv(mt / f"heart_size_{e}.csv"); dt = pd.read_csv(mt / "heart_size_traditional.csv"); dt = dt[dt.method == best]
    dg, Q = pd.read_csv(mt / "heart_size_graph_cut.csv"), load_json(mt / "heart_size_graph_cut.json")
    pa = lambda d: d[(d["split"] == "test") & (d["view"] == "PA")]; f, ax = plt.subplots(1, 3, figsize=(12, 3), sharex=True, sharey=True)
    for a, d, n, r in ((ax[0], du, "U-Net with attention", U), (ax[1], dg, "Graph cut", Q), (ax[2], dt, best.capitalize(), D[best])):
        for k, lab in ((0, "no cardiomegaly label"), (1, "cardiomegaly label")): a.hist(pa(d)[pa(d).cardiomegaly == k].ratio.dropna(), bins=np.arange(.2, .9, .025), density=True, alpha=.6, color=V.SERIES[k], label=lab)
        a.axvline(r["PA"]["test"]["chosen_cutoff"]["cutoff"], color=V.INK, ls="--", lw=1, label="cut-off"); a.set(xlabel="heart width / chest width", ylabel="density"); a.set_title(n, loc="left")
    ax[2].legend(); f.tight_layout(); V.save(f, "heart_ratio", OUT)
    q = pa(du); cut = U["PA"]["test"]["chosen_cutoff"]["cutoff"]; f, ax = plt.subplots(3, 4, figsize=(12, 9.8))
    for j, (title, y, pos) in enumerate((("found", 1, True), ("missed", 1, False), ("false alarm", 0, True), ("correctly passed", 0, False))):
        g = q[(q.cardiomegaly == y) & ((q.ratio >= cut) == pos)].sort_values("ratio"); n = g.iloc[len(g) // 2]; x = read_gray(IMG / n.image); m = unet_mask(x); g3 = C.segment(x, shape, load_json(mt / "graph_cut_best.json")["params"]); l = T.segment_lungs(x, best, B[best]["params"]); rt = dt[dt.image == n.image].ratio.iloc[0]
        for a, im, k, W, t in ((ax[0, j], x, m, H.lines_unet(m), f"{title}: ratio {n.ratio:.2f}"), (ax[1, j], resize(x, 256), g3, H.lines_unet(g3), f"Graph cut: ratio {H.heart_ratio(g3):.2f}"), (ax[2, j], resize(x, l.shape[0]), l.astype(np.uint8), H.lines_gap(l, D[best]["band"]), f"{best.capitalize()}: " + ("not measured" if np.isnan(rt) else f"ratio {rt:.2f}"))):
            a.imshow(V.overlay(im, k)); a.set_title(t); a.axis("off")
            for r, x0, x1 in W: a.plot([x0, x1], [r, r], color="white", lw=2, marker="|", ms=9)
    f.tight_layout(); V.save(f, "heart_examples", OUT)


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
    tuning(G, mk, names[:4]); graph_cut(G, mk, names[:2]); results()
