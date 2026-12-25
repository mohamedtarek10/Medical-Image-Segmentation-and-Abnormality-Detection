"""Test-set evaluation. Thresholds always come from VALIDATION.
  python -m src.evaluate seg --exp unet            Dice/IoU/... vs CheXmask
  python -m src.evaluate traditional               same protocol, tuned classical methods (lungs only)
  python -m src.evaluate ctr --exp unet            cardiomegaly from CTR + heart box vs radiologist box
  python -m src.evaluate cls                       image-level classification
  python -m src.evaluate loc                       activation-map localisation vs radiologist boxes
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from . import metrics as M
from .annotations import load_boxes
from .preprocessing import read_gray, scale_box
from .utils import load_json, load_yaml, save_json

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
            rows.append(dict(image=r.image, patient=r.patient, view=r.view, cardiomegaly=r.Cardiomegaly, effusion=r.Effusion, region=name,
                             **M.seg_scores(np.isin(p, ids), np.isin(gt, ids))))
    return pd.DataFrame(rows)


def evaluate_seg(exp, data):
    from .inference import load, predict_mask
    net, c = load(exp); d = pd.read_csv(data["seg_manifest"]); d = d[d.split == "test"]
    rows = seg_rows(d, lambda im: predict_mask(net, im, c["size"]), data)
    rows.to_csv(OUT / f"seg_{exp}.csv", index=False)
    save_json({"overall": summarise(rows), "by_view": summarise(rows, ("region", "view")), "by_effusion": summarise(rows, ("region", "effusion")),
               "by_cardiomegaly": summarise(rows, ("region", "cardiomegaly"))}, OUT / f"seg_{exp}.json")
    return rows


def evaluate_traditional(data):
    from .traditional_segmentation import segment_lungs
    best = load_json(OUT / "classical_best.json"); d = pd.read_csv(data["seg_manifest"]); d = d[d.split == "test"]; al = []
    for m, b in best.items():
        for variant, params in (("default", b["default_params"]), ("tuned", b["params"])):
            r = seg_rows(d, lambda im: segment_lungs(im, m, params), data, lungs_only=True)
            al.append(r.assign(method=m, variant=variant))
    r = pd.concat(al); r.to_csv(OUT / "seg_traditional.csv", index=False)
    save_json({"overall": summarise(r, ("method", "variant")), "by_effusion": summarise(r[r.variant == "tuned"], ("method", "effusion")),
               "by_view": summarise(r[r.variant == "tuned"], ("method", "view"))}, OUT / "seg_traditional.json")
    return r


def ctr_table(predict, df, data, source):
    rows = []
    from .inference import clean, ctr_from_mask
    for r in df.itertuples():
        m = clean(predict(r.image)); s = 1024 / m.shape[0]; hb = M.mask_box(m == 3)
        rows.append(dict(image=r.image, patient=r.patient, split=r.split, view=r.view, target=r.Cardiomegaly, source=source, ctr=ctr_from_mask(m),
                         hx=hb and hb[0] * s, hy=hb and hb[1] * s, hw=hb and hb[2] * s, hh=hb and hb[3] * s))
    return pd.DataFrame(rows)


def ctr_report(t, boxes):
    """AUC of CTR for the cardiomegaly label; clinical 0.5 cut-off and a validation-chosen cut-off; heart box agreement."""
    out = {"unmeasurable": int(t.ctr.isna().sum())}; t = t.assign(ctr=t.ctr.fillna(0))
    for view in ("all", "PA", "AP"):
        s = t if view == "all" else t[t.view == view]; va, te = s[s.split == "val"], s[s.split == "test"]
        if va.target.nunique() < 2 or te.target.nunique() < 2: continue
        rep = {n: M.binary_report(te.target, te.ctr, th) for n, th in (("clinical_0.5", 0.5), ("validation", M.youden_threshold(va.target, va.ctr)))}
        y, c = te.target.to_numpy(), te.ctr.to_numpy()
        rep["auc_ci95"] = M.patient_bootstrap(lambda i: _auc(y[i], c[i]), te.patient); out[view] = rep
    b = boxes[boxes.label == "Cardiomegaly"].merge(t, on="image")
    iou = [0.0 if pd.isna(r.hx) else M.box_iou((r.hx, r.hy, r.hw, r.hh), (r.x, r.y, r.w, r.h)) for r in b.itertuples()]
    if iou: out["heart_box_vs_radiologist"] = {"n": len(iou), "mean_iou": float(np.mean(iou)), **{f"acc@{k}": float(np.mean(np.array(iou) >= k)) for k in (.25, .5, .7)}}
    return out


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2: raise ValueError("one class")
    return roc_auc_score(y, s)


def evaluate_ctr(exp, data):
    from .inference import load, predict_mask
    net, c = load(exp); d = pd.read_csv(data["manifest"]); d = d[d.split != "train"]; cache = Path(data["cache_dir"])
    t = ctr_table(lambda n: predict_mask(net, read_gray(cache / n), c["size"]), d, data, exp)
    t.to_csv(OUT / f"ctr_{exp}.csv", index=False); save_json(ctr_report(t, load_boxes(data["annotations_dir"])), OUT / f"ctr_{exp}.json")


def evaluate_cls(data, exp="classifier"):
    from .inference import load, predict_class
    net, c = load(exp); d = pd.read_csv(data["manifest"]); d = d[d.split != "train"].copy()
    P = np.array([predict_class(net, read_gray(Path(data["cache_dir"]) / n), c["size"])[0] for n in d.image])
    for k, t in enumerate(c["targets"]): d["p_" + t] = P[:, k]
    d.to_csv(OUT / "cls_predictions.csv", index=False); save_json(cls_report(d, c["targets"]), OUT / "cls.json")


def cls_report(d, targets):
    out = {}
    for t in targets:
        va, te = d[d.split == "val"], d[d.split == "test"]; th = M.youden_threshold(va[t], va["p_" + t])
        y, p = te[t].to_numpy(), te["p_" + t].to_numpy()
        out[t] = {**M.binary_report(y, p, th), "auc_ci95": M.patient_bootstrap(lambda i: _auc(y[i], p[i]), te.patient),
                  "auc_by_view": {v: _auc(g[t], g["p_" + t]) for v, g in te.groupby("view") if g[t].nunique() > 1}}
    out["macro_auc"] = float(np.mean([out[t]["auc"] for t in targets]))
    return out


def cam_box(cam, frac=0.5):
    """Box of the connected region that contains the peak of a [0, 1] map, at `frac` of the peak."""
    n, lab = cv2.connectedComponents((cam >= frac * cam.max()).astype(np.uint8), connectivity=8)
    return M.mask_box(lab == lab[np.unravel_index(cam.argmax(), cam.shape)])


def evaluate_loc(data, exp="classifier", frac=0.5):
    """`frac` is fixed in advance: every NIH box lies in the official test set, so there is none to tune on."""
    from .inference import load, predict_class
    net, c = load(exp); b = load_boxes(data["annotations_dir"]); man = pd.read_csv(data["manifest"])
    b = b[b.label.isin(c["targets"]) & b.image.isin(man.image)]; rows = []
    for r in b.itertuples():
        p, cam = predict_class(net, read_gray(Path(data["cache_dir"]) / r.image), c["size"]); k = c["targets"].index(r.label); m = cam[k]
        gt = scale_box((r.x, r.y, r.w, r.h), 1024, c["size"]); py, px = np.unravel_index(m.argmax(), m.shape); q = cam_box(m, frac)
        rows.append(dict(image=r.image, label=r.label, prob=p[k], iou=M.box_iou(q, gt), hit=gt[0] <= px <= gt[0] + gt[2] and gt[1] <= py <= gt[1] + gt[3],
                         bx=q[0], by=q[1], bw=q[2], bh=q[3]))
    t = pd.DataFrame(rows); t.to_csv(OUT / "loc.csv", index=False)
    save_json({k: {"n": len(g), "mean_iou": g.iou.mean(), "pointing_game": g.hit.mean(), **{f"acc@{v}": (g.iou >= v).mean() for v in (.1, .25, .5)}} for k, g in t.groupby("label")}, OUT / "loc.json")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=["seg", "traditional", "ctr", "cls", "loc"]); a.add_argument("--exp", default="unet"); a = a.parse_args()
    cfg = load_yaml("configs/dataset.yaml"); OUT.mkdir(parents=True, exist_ok=True)
    {"seg": lambda: evaluate_seg(a.exp, cfg), "traditional": lambda: evaluate_traditional(cfg), "ctr": lambda: evaluate_ctr(a.exp, cfg),
     "cls": lambda: evaluate_cls(cfg), "loc": lambda: evaluate_loc(cfg)}[a.what]()
    print("written to", OUT)
