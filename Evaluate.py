"""Test-set evaluation of the segmentation methods against the CheXmask reference.
  python Evaluate.py unet                 lungs and heart, plain U-Net
  python Evaluate.py unet --attention     lungs and heart, U-Net with attention gates
  python Evaluate.py traditional          lungs only, lecture methods with default and tuned settings
  python Evaluate.py graph_cut            lungs and heart, graph cut with an average shape (traditional, not from the lecture)
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import Evaluation_matrices as M
from Preprocessing import read_gray
from Utils import load_json, load_yaml, save_json

OUT = Path("results/metrics")
REGIONS = {"lungs": (1, 2), "heart": (3,)}


def ci_mean(df, col):
    v = df[col].to_numpy()
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "median": float(np.median(v)),
            "ci95": M.patient_bootstrap(lambda s: v[s].mean(), df.patient)}


def summarise(df, by=("region",)):
    cols = ["dice", "iou", "precision", "recall", "specificity"]
    return {k if isinstance(k, str) else "/".join(map(str, k)): {"n": len(g), **{c: ci_mean(g, c) for c in cols}} for k, g in df.groupby(list(by) if len(by) > 1 else by[0])}


def seg_rows(df, predict, data, lungs_only=False):
    """predict(uint8 512 px image) -> integer label map, any square size. Classical methods give a binary lung mask (1)."""
    regions = {"lungs": REGIONS["lungs"]} if lungs_only else REGIONS
    rows = []
    for r in df.itertuples():
        gt = read_gray(Path(data["masks_dir"]) / r.image); p = predict(read_gray(Path(data["cache_dir"]) / r.image)).astype(np.uint8)
        if p.shape != gt.shape: p = cv2.resize(p, gt.shape[::-1], interpolation=cv2.INTER_NEAREST)
        for name, ids in regions.items():
            rows.append(dict(image=r.image, patient=r.patient, view=r.view, region=name,
                             **M.seg_scores(np.isin(p, ids), np.isin(gt, ids))))
    return pd.DataFrame(rows)


def evaluate_seg(exp, data):
    from Inference import load, predict_mask
    net, c = load(exp); d = pd.read_csv(data["manifest"]); d = d[d.split == "test"]
    rows = seg_rows(d, lambda im: predict_mask(net, im, c["size"]), data)
    rows.to_csv(OUT / f"seg_{exp}.csv", index=False)
    save_json({"overall": summarise(rows), "by_view": summarise(rows, ("region", "view"))}, OUT / f"seg_{exp}.json")
    return rows


def evaluate_traditional(data):
    from Traditional_segmentation import segment_lungs
    best = load_json(OUT / "classical_best.json"); d = pd.read_csv(data["manifest"]); d = d[d.split == "test"]; al = []
    for m, b in best.items():
        for variant, params in (("default", b["default_params"]), ("tuned", b["params"])):
            r = seg_rows(d, lambda im: segment_lungs(im, m, params), data, lungs_only=True)
            al.append(r.assign(method=m, variant=variant)); print(f"{m} {variant}: mean lung Dice {r.dice.mean():.3f}", flush=True)
    r = pd.concat(al); r.to_csv(OUT / "seg_traditional.csv", index=False)
    save_json({"overall": summarise(r, ("method", "variant")), "by_view": summarise(r[r.variant == "tuned"], ("method", "view"))}, OUT / "seg_traditional.json")
    return r


def evaluate_graph_cut(data):
    """Graph cut, and as a baseline the average shape alone, which is the same mask for every image."""
    from Graph_cut import load_shape, segment_many
    d = pd.read_csv(data["manifest"]); d = d[d.split == "test"]; masks = segment_many(d.image, data); r = seg_rows(d, lambda im: next(masks), data)
    mean = load_shape(data)["fixed"].argmax(0); b = seg_rows(d, lambda im: mean, data)
    pd.concat([r.assign(method="graph_cut"), b.assign(method="average_shape")]).to_csv(OUT / "seg_graph_cut.csv", index=False)
    save_json({"overall": summarise(r), "by_view": summarise(r, ("region", "view")), "average_shape": summarise(b)}, OUT / "seg_graph_cut.json")
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=["unet", "traditional", "graph_cut"]); a.add_argument("--attention", action="store_true", help="score the U-Net trained with attention gates"); a = a.parse_args()
    cfg = load_yaml("configs/dataset.yaml"); OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "traditional": evaluate_traditional(cfg)
    elif a.what == "graph_cut": evaluate_graph_cut(cfg)
    else: evaluate_seg("unet_attention" if a.attention else "unet", cfg)
    print("written to", OUT)
