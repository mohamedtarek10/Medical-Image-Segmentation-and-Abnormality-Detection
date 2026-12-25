"""Write the six notebooks. Edit here, not in the .ipynb files: running this replaces them."""
import json
from pathlib import Path

HEAD = '''from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
import Visualization as V
from Annotations import load_boxes, load_metadata
from Preprocessing import *
from Utils import load_json, load_yaml
%matplotlib inline
cfg = load_yaml("configs/dataset.yaml"); IMG, MSK, MET = Path(cfg["cache_dir"]), Path(cfg["masks_dir"]), Path("results/metrics")
def ready(path, how):
    ok = Path(path).exists()
    if not ok: print(f"{path} is missing. Run: {how}")
    return ok
SEG = Path(cfg["seg_manifest"]); PREP = "python 'DATA ORGANIZER/prepare_data.py'"'''
def model_cells(exp, build, metrics):
    """FadLane notebook order: compile the model, train, plot the history, evaluate, look at predictions."""
    run = f"python Train.py --exp {exp}"; seg = exp != "classifier"
    cells = [
     ("## COMPILING MODEL", f'from Models import {build.split("(")[0]}\nfrom Train import get_config, run\nmodel = {build}.build_model()\nprint(f"{{sum(p.numel() for p in model.parameters()):,}} parameters"); get_config("{exp}")'),
     (f"## Part 3 - Training\n\nSet `TRAIN = True` to train here; an interrupted run continues where it stopped. For long runs a terminal is safer, because closing the notebook stops the training: `{run}`",
      f'TRAIN = False\nif TRAIN: run(get_config("{exp}"), resume=Path("ModelWeights_Normal/{exp}/last.pt").exists())'),
     ("## Part 4 - Visualization", f'if ready("ModelWeights_Normal/{exp}/log.csv", "{run}"):\n    history = pd.read_csv("ModelWeights_Normal/{exp}/log.csv")\n    for y in {metrics}:\n        V.lines({{k: history[c] for k, c in y[1].items()}}, "epoch", y[0], f"model {{y[0]}} {exp}")')]
    if seg: cells += [
     ("## Evaluate\n\nTest-set scores, written by `Evaluate.py`.", f'if ready(MET / "seg_{exp}.json", "python Evaluate.py seg --exp {exp}"):\n    r = load_json(MET / "seg_{exp}.json")["overall"]; display(pd.DataFrame({{k: {{c: v[c]["mean"] for c in ("dice", "iou", "precision", "recall")}} for k, v in r.items()}}).T.round(3))'),
     ("Predictions on validation images: X-ray, reference, prediction", f'if ready("ModelWeights_Normal/{exp}/best.pt", "{run}") and ready(SEG, PREP):\n    from Inference import load, predict_mask\n    net, c = load("{exp}"); rows = []\n    for n in pd.read_csv(SEG).query("split == \'val\'").image.head(3):\n        x = read_gray(IMG / n); rows.append([x, (x, read_gray(MSK / n)), (x, predict_mask(net, x, c["size"]))])\n    V.panels(rows, ["X-ray", "reference", "prediction"])')]
    else: cells += [
     ("Predictions on validation images, with the activation map of each finding", f'if ready("ModelWeights_Normal/{exp}/best.pt", "{run}") and ready(SEG, PREP):\n    from Inference import load, predict_class\n    net, c = load("{exp}"); rows, lab = [], []\n    for n in pd.read_csv(cfg["manifest"]).query("split == \'val\' and Cardiomegaly == 1").image.head(3):\n        x = read_gray(IMG / n); p, cam = predict_class(net, x, c["size"]); rows.append([x] + [(m * 255).astype(np.uint8) for m in cam]); lab.append("p = " + ", ".join(f"{{v:.2f}}" for v in p))\n    V.panels(rows, ["X-ray"] + c["targets"], row_labels=lab, legend=False)')]
    return cells


LOSS = '("loss", {"train": "train_loss", "val": "val_loss"})'
DICE = f'[{LOSS}, ("dice", {{"right lung": "dice_right_lung", "left lung": "dice_left_lung", "heart": "dice_heart"}}), ("IoU", {{"IoU": "iou"}})]'
AUC = f'[{LOSS}, ("AUC", {{"Cardiomegaly": "auc_Cardiomegaly", "Effusion": "auc_Effusion"}})]'
NB = {
"dataset analysis": ("Dataset analysis and preprocessing", [
 ("Labels are image-level and text-mined. There are no pixel masks.", 'm = load_metadata(cfg["annotations_dir"]); b = load_boxes(cfg["annotations_dir"])\nL = m.labels.str.get_dummies("|")\nt = pd.DataFrame({"images": L.sum(), "patients": [m[L[c] == 1].patient.nunique() for c in L], "only finding": [((L[c] == 1) & (L.sum(axis=1) == 1)).sum() for c in L], "boxes": b.label.value_counts()}).fillna(0).astype(int).sort_values("images", ascending=False)\ndisplay(t); V.bars(t["images"].to_dict(), "images", "NIH ChestX-ray14 labels", fmt="{:,.0f}");'),
 ("Official split: patients must not overlap. All boxes are in the test set.", 'tr, te = (set(m[m.official == s].patient) for s in ("trainval", "test"))\nprint("patients in both official parts:", len(tr & te)); print("boxed images in test:", b.image.isin(m[m.official == "test"].image).mean())'),
 ("Selected subset", 'if ready(cfg["manifest"], "python \'DATA ORGANIZER/download_data.py\' manifest"):\n    d = pd.read_csv(cfg["manifest"]); display(d.groupby("split").agg(images=("image", "size"), patients=("patient", "nunique"), cardiomegaly=("Cardiomegaly", "sum"), effusion=("Effusion", "sum")))\n    display(pd.crosstab([d.split, d["view"]], d.labels.eq("No Finding").rename("normal")))'),
 ("File audit: missing, corrupt and duplicate images", 'if ready(MET / "data_audit.json", PREP): display(load_json(MET / "data_audit.json"))'),
 ("Radiologist boxes (yellow) for each finding", 'if ready(SEG, PREP):\n    rows, bx, lab = [], {}, []\n    for i, t in enumerate(cfg["targets"]):\n        s = b[(b.label == t) & [(IMG / n).exists() for n in b.image]].head(4); rows.append([read_gray(IMG / n) for n in s.image]); lab.append(t)\n        for j, r in enumerate(s.itertuples()): bx[i, j] = [scale_box((r.x, r.y, r.w, r.h))]\n    V.panels(rows, [""] * 4, row_labels=lab, boxes=bx, legend=False)'),
 ("Contrast steps", 'if ready(SEG, PREP):\n    s = pd.read_csv(SEG).query("split == \'train\'"); names = s.image.head(3)\n    rows = []\n    for n in names:\n        x = read_gray(IMG / n); w = window(x); rows.append([x, w, clahe(w), (x, read_gray(MSK / n))])\n    V.panels(rows, ["original", "windowed", "CLAHE", "reference mask"])'),
 ("Augmentation: small rotation, shift, scale and contrast. No flips.", 'if ready(SEG, PREP):\n    from DataGenerator2D import augment\n    from Train import get_config\n    p = get_config("unet")["augment"]; x, y = read_gray(IMG / names.iloc[0]), read_gray(MSK / names.iloc[0]); rng = np.random.default_rng(0)\n    V.panels([[(x, y)] + [augment(x, y, rng, p) for _ in range(4)]], ["original"] + [f"augmented {i}" for i in range(1, 5)])')]),
"traditional segmentation": ("Lecture 8 methods on lung fields, and parameter optimization", [
 ("Within-group variance on one X-ray: the threshold is its minimum (slides 23-27).", 'import Traditional_segmentation as T, Parameter_optimization as O\nif ready(SEG, PREP):\n    s = pd.read_csv(SEG).query("split == \'val\'"); x = window(resize(read_gray(IMG / s.image.iloc[0]), 256))\n    w = T.within_group_variance(x); w[~np.isfinite(w)] = np.nan\n    V.lines({"variance": w}, "threshold T", "within-group variance", f"Minimum at T = {T.otsu_threshold(x)}", x=np.arange(256))'),
 ("Default parameters. One lung colour is used because these methods do not separate left from right.", 'if ready(SEG, PREP):\n    rows = []\n    for n in s.image.head(4):\n        i, g = resize(read_gray(IMG / n), 256), resize(read_gray(MSK / n), 256, mask=True)\n        rows.append([(i, np.isin(g, (1, 2)).astype(np.uint8))] + [(i, T.segment_lungs(i, k, {**O.DEFAULTS[k], **O.DEFAULT_COMMON}).astype(np.uint8)) for k in T.METHODS])\n    V.panels(rows, ["reference"] + list(T.METHODS), legend=False)'),
 ("Tuned against default, on the images used for tuning and on held-out validation images", 'RUN = "python Optimize_traditional.py"\nif ready(MET / "classical_best.json", RUN):\n    B, S = load_json(MET / "classical_best.json"), load_json(MET / "classical_search.json")\n    display(pd.DataFrame({k: {c: v[c] for c in ("tune_dice_default", "tune_dice", "confirm_dice_default", "confirm_dice")} for k, v in B.items()}).T.round(3)); display({k: v["params"] for k, v in B.items()})'),
 ("Search methods at the same maximum budget (k-means)", 'if ready(MET / "classical_search.json", RUN): V.lines({k.split("/")[1]: v["history"] for k, v in S["search"].items() if k.startswith("kmeans/")}, "trial", "best validation Dice so far", "Search methods compared")'),
 ("Lecture rules: SSE elbow (slide 50) and validation sweep (slide 60)", 'if ready(MET / "classical_search.json", RUN):\n    V.lines({"SSE": list(S["sse_elbow"].values())}, "k", "mean SSE per pixel", "SSE elbow"); V.lines({"Dice": list(S["k_sweep"].values())}, "k", "validation Dice", "Validation sweep over k", x=[int(k) for k in S["k_sweep"]])'),
 ("Which parameters matter most", 'if ready(MET / "classical_best.json", RUN):\n    for k, v in B.items(): V.bars(v["importance"], "share of explained variance", k, fmt="{:.2f}")\n    print("best possible heart Dice from one intensity band:", round(S["heart_intensity_ceiling"], 3))')]),
"lung heart segmentation_Unet": ("Lung and heart segmentation using the U-Net model", model_cells("unet", "Unet()", DICE)),
"lung heart segmentation_AttentionUnet": ("Lung and heart segmentation using the Attention U-Net model", model_cells("attention_unet", "AttentionUnet()", DICE)),
"abnormality detection_Densenet": ("Cardiomegaly and effusion detection using DenseNet-121", model_cells("classifier", "Densenet(pretrained=False)", AUC)),
"testing": ("Testing: all methods on the test set", [
 ("Lungs: all methods, same images, same metric", 'res = {}\nif ready(MET / "seg_traditional.json", "python Evaluate.py traditional"): res |= {k.split("/")[0]: v for k, v in load_json(MET / "seg_traditional.json")["overall"].items() if k.endswith("tuned")}\nU = {e: load_json(MET / f"seg_{e}.json")["overall"] for e in ("unet", "attention_unet") if ready(MET / f"seg_{e}.json", f"python Evaluate.py seg --exp {e}")}\nres |= {e: v["lungs"] for e, v in U.items()}\nif res:\n    display(pd.DataFrame({k: {c: v[c]["mean"] for c in ("dice", "iou", "precision", "recall", "specificity")} for k, v in res.items()}).T.round(3))\n    display(Image(V.bars({k: v["dice"]["mean"] for k, v in res.items()}, "Dice (95% CI)", "Lung segmentation on the test set", "lung_dice", {k: v["dice"]["ci95"] for k, v in res.items()}), width=600))'),
 ("Heart: networks only", 'if U: display(pd.DataFrame({k: {c: v["heart"][c]["mean"] for c in ("dice", "iou", "precision", "recall")} for k, v in U.items()}).T.round(3))'),
 ("Cardiomegaly from the cardiothoracic ratio", 'if ready(MET / "ctr_unet.json", "python Evaluate.py ctr --exp unet"):\n    c = load_json(MET / "ctr_unet.json"); display(pd.DataFrame({(v, r): c[v][r] for v in ("all", "PA", "AP") if v in c for r in ("clinical_0.5", "validation")}).T.round(3)); display(c.get("heart_box_vs_radiologist"))'),
 ("Image-level classification", 'if ready(MET / "cls.json", "python Evaluate.py cls"):\n    c = load_json(MET / "cls.json")\n    for t in cfg["targets"]: print(t, "AUC", round(c[t]["auc"], 3), "95% CI", np.round(c[t]["auc_ci95"], 3), c[t]["auc_by_view"]); display(Image(V.confusion(c[t], t, f"confusion_{t}"), width=320))'),
 ("Localisation against radiologist boxes", 'if ready(MET / "loc.json", "python Evaluate.py loc"): display(pd.DataFrame(load_json(MET / "loc.json")).T.round(3))'),
 ("Test images at the worst, median and best heart Dice for the baseline U-Net. These are chosen by rank, not by eye.", 'if ready(MET / "seg_unet.csv", "python Evaluate.py seg --exp unet") and ready("ModelWeights_Normal/unet/best.pt", "python Train.py --exp unet"):\n    from Inference import load, predict_mask\n    r = pd.read_csv(MET / "seg_unet.csv").query("region == \'heart\'").sort_values("dice").reset_index(drop=True); k = [0, 1, 2, len(r) // 2, len(r) - 1]\n    nets = {e: load(e) for e in ("unet", "attention_unet") if Path(f"ModelWeights_Normal/{e}/best.pt").exists()}; rows = []\n    for n in r.image[k]:\n        x = read_gray(IMG / n); rows.append([x, (x, read_gray(MSK / n))] + [(x, predict_mask(net, x, c["size"])) for net, c in nets.values()])\n    display(Image(V.panels(rows, ["X-ray", "reference"] + list(nets), "cases", [f"Dice {v:.2f}" for v in r.dice[k]]), width=900))')]),
}


def cell(kind, text, i):
    c = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": text.splitlines(True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


if __name__ == "__main__":
    for name, (title, cells) in NB.items():
        flat = [("markdown", f"# {title}"), ("code", HEAD)] + [x for t, c in cells for x in (("markdown", t), ("code", c))]
        nb = {"cells": [cell(k, t, i) for i, (k, t) in enumerate(flat)], "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "torch", "display_name": "torch", "language": "python"}}}
        Path(f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", len(NB))
