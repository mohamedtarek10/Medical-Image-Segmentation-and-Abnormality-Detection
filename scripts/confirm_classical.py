"""Score default and tuned classical methods on the held-back half of the validation images (never test), with bootstrap intervals.
  python scripts/confirm_classical.py      (run after optimize_classical.py)"""
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from optimize_classical import load
from src import traditional_segmentation as T
from src.metrics import seg_scores
from src.utils import load_json, load_yaml, save_json

if __name__ == "__main__":
    data = load_yaml("configs/dataset.yaml"); S = load_json("results/metrics/classical_search.json"); B = load_json("results/metrics/classical_best.json")
    d = pd.read_csv(data["seg_manifest"]); assert d.patient.is_unique, "one image per patient is assumed by the bootstrap"
    d = d[d.split == "val"].sample(frac=1, random_state=data["seed"]).iloc[S["n_tune"]:S["n_tune"] + S["n_confirm"]]; im, gt = load(d, data)
    ix = np.random.default_rng(data["seed"]).integers(0, len(d), (1000, len(d))); ci = lambda v: np.percentile(v[ix].mean(1), [2.5, 97.5]).tolist(); out, tuned = {}, {}
    for m, b in B.items():
        out[m] = {}
        for tag, p in (("default", b["default_params"]), ("tuned", b["params"])):
            M = [T.segment_lungs(i, m, p) for i in im]; s = np.array([seg_scores(a, g)["dice"] for a, g in zip(M, gt)])
            out[m][tag] = {"dice": float(s.mean()), "ci": ci(s), "median": float(np.median(s)), "below_half": int((s < .5).sum()), "empty": int(sum(not a.any() for a in M))}
        tuned[m] = s
    top = max(tuned, key=lambda m: tuned[m].mean())
    for m in tuned: out[m]["top_minus_this"] = {"top": top, "mean": float((tuned[top] - tuned[m]).mean()), "ci": ci(tuned[top] - tuned[m])}
    if "meanshift" in B:
        p, n = B["meanshift"]["params"], []
        for i in im:
            x = T.clahe(T.window(i), p["clahe"]); x = cv2.GaussianBlur(x, (0, 0), p["sigma"]) if p["sigma"] > 0 else x
            n.append(len(T.mean_shift_modes(x[T.body_region(x, p["air"])], p["h"])[1]))
        out["meanshift"]["modes_per_image"] = n
    save_json(out, "results/metrics/classical_confirm.json")
    for m, r in out.items(): print(m, {k: (round(r[k]["dice"], 3), np.round(r[k]["ci"], 3).tolist(), r[k]["empty"], r[k]["below_half"]) for k in ("default", "tuned")}, np.round(r["top_minus_this"]["ci"], 3).tolist())
