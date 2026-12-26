"""Detect a possibly enlarged heart (cardiomegaly) from its size. No extra network is trained.
  python Heart_size.py unet --attention     heart and lung masks of the U-Net with attention (leave --attention out for the plain one)
  python Heart_size.py traditional          lung masks of the five lecture methods
  python Heart_size.py graph_cut            heart and lung masks of the graph cut
  Add --val to use validation images only, without touching the test images.

Cardiothoracic ratio (CTR) = heart width / widest chest width.
U-Net and graph cut:  the heart width is measured on the heart mask.
Lecture methods:      these methods find lungs only, so the heart width is estimated as the widest gap between the two lungs, in a band
              of rows where the heart lies. The band is chosen on training images by comparing with the reference masks.
For all, the cut-off for each view is chosen on validation images and then applied to the test images.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from Evaluation_matrices import confusion, patient_bootstrap
from Preprocessing import read_gray
from Utils import load_json, load_yaml, save_json

OUT = Path("results/metrics")
CLINICAL = 0.5          # usual rule for PA (standing) X-rays
BANDS = [(a, b) for a in (.4, .5, .6, .7) for b in (.7, .8, .9, 1.0) if b > a]      # share of the lung height, from the top
N_BAND, WORKERS = 300, 6


def extent(m):
    """First and last column that contain the region, or None if it is empty."""
    x = np.where(np.asarray(m).any(0))[0]
    return (int(x[0]), int(x[-1])) if len(x) else None


def heart_ratio(mask):
    """Labels: 1 right lung, 2 left lung, 3 heart. NaN if the heart or one of the lungs is missing."""
    h, r, l = (extent(mask == k) for k in (3, 1, 2))
    if None in (h, r, l): return float("nan")
    return (h[1] - h[0] + 1) / (max(r[1], l[1]) - min(r[0], l[0]) + 1)


def row_gaps(lungs):
    """For every row between the top and bottom of the lungs: widest empty stretch with lung on both sides, 0 if there is none."""
    y = np.where(lungs.any(1))[0]; out = np.zeros(y[-1] - y[0] + 1 if len(y) else 0, int)
    for i in range(len(out)):
        x = np.where(lungs[y[0] + i])[0]
        if len(x) > 1: out[i] = np.diff(x).max() - 1
    return out


def gap_ratio(gaps, chest, band):
    """Heart width estimated from the gap between the lungs. NaN if the lungs were not found or have no gap."""
    g = gaps[int(band[0] * len(gaps)):max(int(band[1] * len(gaps)), 1)]
    return float(g.max() / chest) if len(g) and g.max() > 0 else float("nan")


def choose_cutoff(y, ratio):
    """Cut-off with the highest sensitivity + specificity (Youden index). Use validation images only."""
    f, t, th = roc_curve(y, ratio)
    return float(th[1:][np.argmax((t - f)[1:])])


def report(y, ratio, cutoff):
    y = np.asarray(y, bool); tp, fp, fn, tn = confusion(np.asarray(ratio) >= cutoff, y); sen, spe = tp / (tp + fn), tn / (tn + fp)
    return dict(cutoff=float(cutoff), sensitivity=sen, specificity=spe, precision=tp / (tp + fp) if tp + fp else 0.0,
                balanced_accuracy=(sen + spe) / 2, tp=tp, fp=fp, fn=fn, tn=tn)


def auc(y, s):
    if len(np.unique(y)) < 2: raise ValueError("one class")      # patient_bootstrap skips such resamples
    return float(roc_auc_score(y, s))


def measure(df, data, predict):
    """Ratio of every image from the predicted masks and from the reference masks."""
    rows = []
    for r in df.itertuples():
        rows.append(dict(image=r.image, patient=r.patient, split=r.split, view=r.view, cardiomegaly=r.cardiomegaly,
                         ratio=heart_ratio(predict(read_gray(Path(data["cache_dir"]) / r.image))),
                         ratio_reference=heart_ratio(read_gray(Path(data["masks_dir"]) / r.image))))
    return pd.DataFrame(rows)


def _lungs(paths, method, params):
    from Traditional_segmentation import segment_lungs
    m = segment_lungs(read_gray(paths[0]), method, params); e = extent(m)
    return row_gaps(m), e[1] - e[0] + 1 if e else 1, heart_ratio(read_gray(paths[1]))


def choose_band(found):
    """Band whose estimated ratio follows the reference ratio best (rank correlation), on training images. No disease labels are used."""
    ref = pd.Series([f[2] for f in found]); s = {b: pd.Series([gap_ratio(g, c, b) for g, c, _ in found]).fillna(0).corr(ref, method="spearman") for b in BANDS}
    best = max(s, key=s.get); return best, float(s[best])


def summarise(t):
    """An image that cannot be measured counts as `not detected`, so it is not dropped silently. ratio_error covers measured images only."""
    out = {"unmeasurable": {s: int(g.ratio.isna().sum()) for s, g in t.groupby("split")}}
    t = t.assign(error=(t.ratio - t.ratio_reference).abs(), ratio=t.ratio.fillna(0), ratio_reference=t.ratio_reference.fillna(0))
    for view in ("PA", "AP"):
        va, te = (t[(t["split"] == s) & (t["view"] == view)] for s in ("val", "test")); cut = choose_cutoff(va.cardiomegaly, va.ratio); out[view] = {}
        for name, d in (("validation", va), ("test", te)):
            if not len(d): continue
            y, s = d.cardiomegaly.to_numpy(), d.ratio.to_numpy()
            out[view][name] = {"images": len(d), "enlarged": int(y.sum()), "auc": auc(y, s), "auc_ci95": patient_bootstrap(lambda i: auc(y[i], s[i]), d.patient),
                               "auc_reference_masks": auc(y, d.ratio_reference), "ratio_error": float(d.error.mean()),
                               "chosen_cutoff": report(y, s, cut), "clinical_0.5": report(y, s, CLINICAL)}
    return out


def run(exp, data, splits=("val", "test"), out=OUT):
    from Inference import clean, load, predict_mask
    net, c = load(exp); d = pd.read_csv(data["manifest"]); d = d[d["split"].isin(splits)]
    t = measure(d, data, lambda im: clean(predict_mask(net, im, c["size"]))); r = summarise(t)
    if "test" in splits:
        t.to_csv(Path(out) / f"heart_size_{exp}.csv", index=False); save_json(r, Path(out) / f"heart_size_{exp}.json")
    return t, r


def run_traditional(data, splits=("val", "test"), out=OUT):
    d = pd.read_csv(data["manifest"]); tr = d[d["split"] == "train"]; tr = tr.sample(min(N_BAND, len(tr)), random_state=data["seed"]); d = d[d["split"].isin(splits)]
    paths = lambda q: [(Path(data["cache_dir"]) / n, Path(data["masks_dir"]) / n) for n in q.image]; T, R = [], {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for m, b in load_json("results/metrics/classical_best.json").items():
            f = partial(_lungs, method=m, params=b["params"]); band, rho = choose_band(list(pool.map(f, paths(tr), chunksize=8))); found = list(pool.map(f, paths(d), chunksize=8))
            t = d[["image", "patient", "split", "view", "cardiomegaly"]].assign(ratio=[gap_ratio(g, c, band) for g, c, _ in found], ratio_reference=[x[2] for x in found], method=m)
            R[m] = {"band": list(band), "band_correlation_train": rho, **summarise(t)}; T.append(t)
    t = pd.concat(T)
    if "test" in splits:
        t.to_csv(Path(out) / "heart_size_traditional.csv", index=False); save_json(R, Path(out) / "heart_size_traditional.json")
    return t, R


def run_graph_cut(data, splits=("val", "test"), out=OUT):
    from Graph_cut import segment_many
    d = pd.read_csv(data["manifest"]); d = d[d["split"].isin(splits)]; masks = segment_many(d.image, data); t = measure(d, data, lambda im: next(masks)); r = summarise(t)
    if "test" in splits:
        t.to_csv(Path(out) / "heart_size_graph_cut.csv", index=False); save_json(r, Path(out) / "heart_size_graph_cut.json")
    return t, r


def lines_unet(mask):
    """What is measured, for drawing: (row, first column, last column) of the heart and of the chest."""
    h, c = extent(mask == 3), extent(np.isin(mask, (1, 2))); y = np.where((mask == 3).any(1))[0]
    return [] if h is None or c is None else [(int(y.mean()), *h), (int(np.where(mask)[0].max()), *c)]


def lines_gap(lungs, band):
    """The same for the traditional masks: the widest gap inside the band, and the chest."""
    g = row_gaps(lungs); a = int(band[0] * len(g)); s = g[a:int(band[1] * len(g))]
    if not len(s) or s.max() == 0: return []
    top = np.where(lungs.any(1))[0]; y = int(top[0] + a + s.argmax()); x = np.where(lungs[y])[0]; k = np.diff(x).argmax()
    return [(y, int(x[k]) + 1, int(x[k + 1]) - 1), (int(top[-1]), *extent(lungs))]


def table(r):
    """One row per view, split and rule."""
    rows = {}
    for v in ("PA", "AP"):
        for s, x in r[v].items():
            for rule in ("chosen_cutoff", "clinical_0.5"):
                q = x[rule]; rows[(v, s, rule)] = {"images": x["images"], "enlarged": x["enlarged"], "AUC": x["auc"], **{k: q[k] for k in ("cutoff", "sensitivity", "specificity", "precision", "tp", "fp", "fn", "tn")}}
    return pd.DataFrame(rows).T.round(3)


def show(name, r):
    print(f"\n{name}: could not be measured {r['unmeasurable']}"); print(table(r).to_string())
    for v in ("PA", "AP"):
        for s, x in r[v].items(): print(f"{v} {s}: AUC {x['auc']:.3f} (95% CI {x['auc_ci95'][0]:.3f} to {x['auc_ci95'][1]:.3f}), with the reference masks {x['auc_reference_masks']:.3f}, mean ratio error {x['ratio_error']:.3f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=["unet", "traditional", "graph_cut"]); a.add_argument("--attention", action="store_true"); a.add_argument("--val", action="store_true"); a = a.parse_args()
    data = load_yaml("configs/dataset.yaml"); splits = ("val",) if a.val else ("val", "test")
    if a.what == "traditional":
        for m, r in run_traditional(data, splits)[1].items(): show(f"{m}, rows {r['band']} of the lung height, correlation {r['band_correlation_train']:.2f} on training images", r)
    elif a.what == "graph_cut": show("graph cut", run_graph_cut(data, splits)[1])
    else:
        e = "unet_attention" if a.attention else "unet"; show(e, run(e, data, splits)[1])
