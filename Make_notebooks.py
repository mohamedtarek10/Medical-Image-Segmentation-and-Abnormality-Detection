"""Write the four notebooks. Edit here, not in the .ipynb files: running this replaces them."""
import json
from pathlib import Path

HEAD = '''from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
import Visualization as V
from Preprocessing import *
from Utils import load_json, load_yaml
%matplotlib inline
cfg = load_yaml("configs/dataset.yaml"); IMG, MSK, MET = Path(cfg["cache_dir"]), Path(cfg["masks_dir"]), Path("results/metrics")
def ready(path, how):
    ok = Path(path).exists()
    if not ok: print(f"{path} is missing. Run: {how}")
    return ok
SEG = Path(cfg["manifest"]); PREP = "python 'DATA ORGANIZER/prepare_data.py'"'''
NB = {
"dataset analysis": ("Dataset analysis and preprocessing", [
 ("Images and patients in each split. Every patient has one image, so no patient is in two splits.", 'd = pd.read_csv(SEG); display(d.groupby("split").agg(images=("image", "size"), patients=("patient", "nunique"), PA_view=("view", lambda v: round((v == "PA").mean(), 2)), median_age=("age", "median"), female=("sex", lambda v: round((v == "F").mean(), 2))))'),
 ("File audit: missing, corrupt and duplicate images", 'if ready(MET / "data_audit.json", PREP): display(load_json(MET / "data_audit.json"))'),
 ("How much of the image each organ covers in the reference masks (100 training images)", 'if ready(MSK, PREP):\n    A = np.array([[(m == k).mean() for k in (1, 2, 3)] for m in (read_gray(MSK / n) for n in d[d.split == "train"].image.head(100))])\n    display(pd.DataFrame(A, columns=["right lung", "left lung", "heart"]).describe().loc[["mean", "min", "max"]].round(3))'),
 ("Contrast steps", 'if ready(SEG, PREP):\n    s = pd.read_csv(SEG).query("split == \'train\'"); names = s.image.head(3)\n    rows = []\n    for n in names:\n        x = read_gray(IMG / n); w = window(x); rows.append([x, w, clahe(w), (x, read_gray(MSK / n))])\n    V.panels(rows, ["original", "windowed", "CLAHE", "reference mask"])'),
 ("Augmentation: small rotation, shift, scale and contrast. No flips.", 'if ready(SEG, PREP):\n    from DataGenerator2D import augment\n    from Train import get_config\n    p = get_config()["augment"]; x, y = read_gray(IMG / names.iloc[0]), read_gray(MSK / names.iloc[0]); rng = np.random.default_rng(0)\n    V.panels([[(x, y)] + [augment(x, y, rng, p) for _ in range(4)]], ["original"] + [f"augmented {i}" for i in range(1, 5)])')]),
"traditional segmentation": ("Lecture 8 methods on lung fields, and parameter optimization", [
 ("Within-group variance on one X-ray: the threshold is its minimum (slides 23-27).", 'import Traditional_segmentation as T, Parameter_optimization as O\nif ready(SEG, PREP):\n    s = pd.read_csv(SEG).query("split == \'val\'"); x = window(resize(read_gray(IMG / s.image.iloc[0]), 256))\n    w = T.within_group_variance(x); w[~np.isfinite(w)] = np.nan\n    V.lines({"variance": w}, "threshold T", "within-group variance", f"Minimum at T = {T.otsu_threshold(x)}", x=np.arange(256))'),
 ("Default parameters. One lung colour is used because these methods do not separate left from right.", 'if ready(SEG, PREP):\n    rows = []\n    for n in s.image.head(4):\n        i, g = resize(read_gray(IMG / n), 256), resize(read_gray(MSK / n), 256, mask=True)\n        rows.append([(i, np.isin(g, (1, 2)).astype(np.uint8))] + [(i, T.segment_lungs(i, k, {**O.DEFAULTS[k], **O.DEFAULT_COMMON}).astype(np.uint8)) for k in T.METHODS])\n    V.panels(rows, ["reference"] + list(T.METHODS), legend=False)'),
 ("Tuned against default, on the images used for tuning and on held-out validation images", 'RUN = "python Optimize_traditional.py"\nif ready(MET / "classical_best.json", RUN):\n    B, S = load_json(MET / "classical_best.json"), load_json(MET / "classical_search.json")\n    display(pd.DataFrame({k: {c: v[c] for c in ("tune_dice_default", "tune_dice", "confirm_dice_default", "confirm_dice")} for k, v in B.items()}).T.round(3)); display({k: v["params"] for k, v in B.items()})'),
 ("Search methods at the same maximum budget (k-means)", 'if ready(MET / "classical_search.json", RUN): V.lines({k.split("/")[1]: v["history"] for k, v in S["search"].items() if k.startswith("kmeans/")}, "trial", "best validation Dice so far", "Search methods compared")'),
 ("Lecture rules: SSE elbow (slide 50) and validation sweep (slide 60)", 'if ready(MET / "classical_search.json", RUN):\n    V.lines({"SSE": list(S["sse_elbow"].values())}, "k", "mean SSE per pixel", "SSE elbow"); V.lines({"Dice": list(S["k_sweep"].values())}, "k", "validation Dice", "Validation sweep over k", x=[int(k) for k in S["k_sweep"]])'),
 ("Which parameters matter most", 'if ready(MET / "classical_best.json", RUN):\n    for k, v in B.items(): V.bars(v["importance"], "share of explained variance", k, fmt="{:.2f}")\n    print("best possible heart Dice from one intensity band:", round(S["heart_intensity_ceiling"], 3))')]),
"lung heart segmentation_Unet": ("Lung and heart segmentation using the U-Net model", [
 ("## COMPILING MODEL\n\n`ATTENTION` is the switch: `False` is the plain U-Net, `True` adds attention gates. Change it and run the notebook again to see the other version.",
  'ATTENTION = False\nfrom Models import Unet\nfrom Train import get_config, run\nunet = Unet(attention=ATTENTION)\nmodel = unet.build_model()\nc = get_config(ATTENTION); W = Path("ModelWeights_Normal") / c["exp"]; TRAIN_CMD = "python Train.py" + " --attention" * ATTENTION\nprint(c["exp"], f"{sum(p.numel() for p in model.parameters()):,} parameters"); c'),
 ("## Part 3 - Training\n\nSet `TRAIN = True` to train here; an interrupted run continues where it stopped. For long runs a terminal is safer, because closing the notebook stops the training: `python Train.py` or `python Train.py --attention`",
  'TRAIN = False\nif TRAIN: run(c, resume=(W / "last.pt").exists())'),
 ("## Part 4 - Visualization", 'if ready(W / "log.csv", TRAIN_CMD):\n    history = pd.read_csv(W / "log.csv")\n    for name, y in (("loss", {"train": "train_loss", "val": "val_loss"}), ("dice", {"right lung": "dice_right_lung", "left lung": "dice_left_lung", "heart": "dice_heart"}), ("IoU", {"IoU": "iou"})):\n        V.lines({k: history[v] for k, v in y.items()}, "epoch", name, f"model {name} {c[\'exp\']}")'),
 ("## Evaluate\n\nTest-set scores, written by `Evaluate.py`.", 'if ready(MET / f"seg_{c[\'exp\']}.json", "python Evaluate.py unet" + " --attention" * ATTENTION):\n    r = load_json(MET / f"seg_{c[\'exp\']}.json")["overall"]; display(pd.DataFrame({k: {m: v[m]["mean"] for m in ("dice", "iou", "precision", "recall")} for k, v in r.items()}).T.round(3))'),
 ("Predictions on validation images: X-ray, reference, prediction", 'if ready(W / "best.pt", TRAIN_CMD) and ready(MSK, PREP):\n    from Inference import load, predict_mask\n    net, k = load(c["exp"]); rows = []\n    for n in pd.read_csv(SEG).query("split == \'val\'").image.head(3):\n        x = read_gray(IMG / n); rows.append([x, (x, read_gray(MSK / n)), (x, predict_mask(net, x, k["size"]))])\n    V.panels(rows, ["X-ray", "reference", "prediction"])')]),
"testing": ("Testing: all methods on the test set", [
 ("Lungs: all methods, same images, same metric", 'res = {}\nif ready(MET / "seg_traditional.json", "python Evaluate.py traditional"): res |= {k.split("/")[0]: v for k, v in load_json(MET / "seg_traditional.json")["overall"].items() if k.endswith("tuned")}\nU = {e: load_json(MET / f"seg_{e}.json")["overall"] for e, s in (("unet", ""), ("unet_attention", " --attention")) if ready(MET / f"seg_{e}.json", f"python Evaluate.py unet{s}")}\nres |= {e: v["lungs"] for e, v in U.items()}\nif res:\n    display(pd.DataFrame({k: {c: v[c]["mean"] for c in ("dice", "iou", "precision", "recall", "specificity")} for k, v in res.items()}).T.round(3))\n    display(Image(V.bars({k: v["dice"]["mean"] for k, v in res.items()}, "Dice (95% CI)", "Lung segmentation on the test set", "lung_dice", {k: v["dice"]["ci95"] for k, v in res.items()}), width=600))'),
 ("Heart: U-Net only, without and with attention", 'if U: display(pd.DataFrame({k: {c: v["heart"][c]["mean"] for c in ("dice", "iou", "precision", "recall")} for k, v in U.items()}).T.round(3))'),
 ("Test images at the worst, median and best heart Dice for the plain U-Net. These are chosen by rank, not by eye.", 'if ready(MET / "seg_unet.csv", "python Evaluate.py unet") and ready("ModelWeights_Normal/unet/best.pt", "python Train.py"):\n    from Inference import load, predict_mask\n    r = pd.read_csv(MET / "seg_unet.csv").query("region == \'heart\'").sort_values("dice").reset_index(drop=True); k = [0, 1, 2, len(r) // 2, len(r) - 1]\n    nets = {e: load(e) for e in ("unet", "unet_attention") if Path(f"ModelWeights_Normal/{e}/best.pt").exists()}; rows = []\n    for n in r.image[k]:\n        x = read_gray(IMG / n); rows.append([x, (x, read_gray(MSK / n))] + [(x, predict_mask(net, x, c["size"])) for net, c in nets.values()])\n    display(Image(V.panels(rows, ["X-ray", "reference"] + list(nets), "cases", [f"Dice {v:.2f}" for v in r.dice[k]]), width=900))')]),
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
