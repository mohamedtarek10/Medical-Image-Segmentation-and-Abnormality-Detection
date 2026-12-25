"""Tune classical methods on validation images (never test).
  python scripts/optimize_classical.py [--budget 60] [--n 60] [--methods kmeans otsu]
Validation is split in two: `tune` drives the search, `confirm` shows whether the tuned parameters generalise.
"""
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parameter_optimization as O
from src.preprocessing import read_gray, resize, window
from src.traditional_segmentation import SIZE, kmeans_sse
from src.utils import load_yaml, save_json


def load(df, data):
    im = [resize(read_gray(Path(data["cache_dir"]) / n), SIZE) for n in df.image]
    gt = [np.isin(resize(read_gray(Path(data["masks_dir"]) / n), SIZE, mask=True), (1, 2)) for n in df.image]
    return im, gt


def heart_threshold_ceiling(df, data):
    """Best Dice ANY single intensity band [a, b] could give for the heart, chosen per image with the answer known.
    A low ceiling proves that intensity clustering cannot isolate the heart, whatever its parameters."""
    out = []
    for n in df.image:
        x = window(resize(read_gray(Path(data["cache_dir"]) / n), SIZE)); g = resize(read_gray(Path(data["masks_dir"]) / n), SIZE, mask=True) == 3
        a = np.concatenate([[0], np.bincount(x.ravel(), minlength=256).cumsum()]); t = np.concatenate([[0], np.bincount(x[g], minlength=256).cumsum()])
        i, j = np.triu_indices(257, 1); out.append((2 * (t[j] - t[i]) / (a[j] - a[i] + g.sum())).max())
    return float(np.mean(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=int, default=60); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--methods", nargs="*", default=list(O.SPACES)); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    data = load_yaml("configs/dataset.yaml"); d = pd.read_csv(data["seg_manifest"]); d = d[d.split == "val"].sample(frac=1, random_state=data["seed"])
    tune, conf = d.head(a.n), d.iloc[a.n:2 * a.n]; T, C = load(tune, data), load(conf, data); best, search = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        for m in a.methods:
            obj, chk = O.Objective(*T, m, pool), O.Objective(*C, m, pool); dflt = {**O.DEFAULTS[m], **O.DEFAULT_COMMON}
            for s in (("grid", "random", "tpe", "evolutionary") if m == "kmeans" else ("tpe",)):   # samplers are compared once, on k-means
                obj.cache.clear(); t0 = time.time(); p, v, h, st = O.optimise(obj, m, s, a.budget)
                search[f"{m}/{s}"] = {"best": v, "history": h, "seconds": time.time() - t0, "params": p}
                if s == "tpe":
                    best[m] = {"params": p, "default_params": dflt, "tune_dice": v, "tune_dice_default": obj(dflt), "confirm_dice": chk(p),
                               "confirm_dice_default": chk(dflt), "importance": O.importance(st)}
                print(m, s, round(v, 4), p, f"{time.time()-t0:.0f}s", flush=True)
    # lecture slides 50 and 60: SSE elbow, and validation Dice against K, all else at the tuned values
    elbow = {k: float(np.mean([kmeans_sse(window(i), k) / i.size for i in T[0]])) for k in range(1, 9)}
    ksweep = {}
    if "kmeans" in best:
        f = O.Objective(*T, "kmeans")
        ksweep = {k: max(f({**best["kmeans"]["params"], "k": k, "n_dark": n}) for n in range(1, k)) for k in range(2, 9)}
    save_json(best, "results/metrics/classical_best.json")
    save_json({"n_tune": len(tune), "n_confirm": len(conf), "budget": a.budget, "search": search, "sse_elbow": elbow, "k_sweep": ksweep,
               "heart_intensity_ceiling": heart_threshold_ceiling(tune, data)}, "results/metrics/classical_search.json")
