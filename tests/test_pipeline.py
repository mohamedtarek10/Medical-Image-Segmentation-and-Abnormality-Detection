"""End-to-end checks on a tiny synthetic dataset in a temp folder. Nothing here trains a project model."""
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from src import evaluate as E, train
from src.preprocessing import write_png
from src.utils import load_json, save_json


@pytest.fixture()
def data(tmp_path, monkeypatch):
    rng = np.random.default_rng(0); rows = []; box = ["Image Index,Finding Label,Bbox [x,y,w,h],,,"]
    for k in ("img", "mask", "ann"): (tmp_path / k).mkdir()
    for i in range(36):
        big = i % 2; w = 26 if big else 14; m = np.zeros((128, 128), np.uint8)
        cv2.ellipse(m, (38, 64), (20, 42), 0, 0, 360, 1, -1); cv2.ellipse(m, (90, 64), (20, 42), 0, 0, 360, 2, -1); cv2.ellipse(m, (66, 82), (w, 16), 0, 0, 360, 3, -1)
        img = np.clip(np.choose(m, [170, 60, 60, 200]) + rng.normal(0, 6, m.shape), 0, 255).astype(np.uint8); n = f"{i:03d}.png"
        write_png(tmp_path / "img" / n, img); write_png(tmp_path / "mask" / n, m)
        rows.append(dict(image=n, patient=i, view="PA" if i % 3 else "AP", split=("train", "val", "test")[i // 12], Cardiomegaly=big, Effusion=int(i % 4 > 1)))
        if i >= 24 and big: box.append(f"{n},Cardiomegaly,{(66 - w) * 8},{66 * 8},{(2 * w + 1) * 8},{33 * 8},,,")
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False); (tmp_path / "ann/BBox_List_2017.csv").write_text("\n".join(box))
    monkeypatch.setattr(E, "OUT", tmp_path)
    return dict(cache_dir=str(tmp_path / "img"), masks_dir=str(tmp_path / "mask"), manifest=str(tmp_path / "m.csv"), seg_manifest=str(tmp_path / "m.csv"), annotations_dir=str(tmp_path / "ann"))


def cfg(**k):
    c = train.get_config("unet"); c.update(size=128, workers=0, epochs=1, model={"name": "unet", "base": 4, "depth": 3, "num_classes": 4}, **k); return c


def test_checkpoint_resume_continues(data, tmp_path):
    train.run(cfg(), out=tmp_path / "a", data=data); log = train.run(cfg(), resume=True, epochs=2, out=tmp_path / "a", data=data)
    assert [r["epoch"] for r in log] == [0, 1] and (tmp_path / "a/best.pt").exists() and 0 <= log[-1]["score"] <= 1


def test_perfect_prediction_scores_one(data):
    d = pd.read_csv(data["seg_manifest"])
    from src.preprocessing import read_gray
    it = iter(d.image); r = E.seg_rows(d, lambda im: read_gray(Path(data["masks_dir"]) / next(it)), data)
    assert (r[["dice", "iou", "specificity"]] == 1).all().all() and set(r.region) == {"lungs", "heart"}


def test_ctr_separates_enlarged_hearts_and_matches_boxes(data):
    from src.annotations import load_boxes
    from src.preprocessing import read_gray
    d = pd.read_csv(data["manifest"]); d = d[d.split != "train"]
    t = E.ctr_table(lambda n: read_gray(Path(data["masks_dir"]) / n), d, data, "gt"); r = E.ctr_report(t, load_boxes(data["annotations_dir"]))
    assert r["all"]["validation"]["auc"] == 1 and r["heart_box_vs_radiologist"]["mean_iou"] > .95


def test_traditional_evaluation(data, tmp_path):
    p = {"T": 120, "sigma": 1., "open_r": 2, "close_r": 2}; save_json({"fixed_threshold": {"params": p, "default_params": p}}, tmp_path / "classical_best.json")
    E.evaluate_traditional(data); assert load_json(tmp_path / "seg_traditional.json")["overall"]["fixed_threshold/tuned"]["dice"]["mean"] > .85


def test_classifier_reports_and_localisation(data, tmp_path, monkeypatch):
    from src.models.classifier import Classifier
    net = Classifier(2, pretrained=False).eval(); monkeypatch.setattr("src.inference.load", lambda e: (net, {"size": 128, "targets": ["Cardiomegaly", "Effusion"]}))
    E.evaluate_cls(data); E.evaluate_loc(data)
    assert 0 <= load_json(tmp_path / "cls.json")["macro_auc"] <= 1 and load_json(tmp_path / "loc.json")["Cardiomegaly"]["n"] == 6


def test_cam_box_picks_peak_component():
    c = np.zeros((50, 50)); c[5:15, 5:15] = .8; c[30:40, 20:45] = 1; assert E.cam_box(c) == (20, 30, 25, 10)


def test_figures(tmp_path):
    from src import visualization as V
    g = np.full((64, 64), 90, np.uint8); m = np.zeros((64, 64), np.uint8); m[10:40, 5:25] = 1; m[10:40, 40:60] = 2; m[30:50, 25:45] = 3
    log = pd.DataFrame({"epoch": range(5), "train_loss": [5, 4, 3, 2, 1], "val_loss": [5, 4, 3, 3, 3], "dice_heart": [.1, .3, .5, .6, .7], "iou": [.1, .2, .3, .4, .5]})
    out = tmp_path / "f"
    f = [V.panels([[g, (g, m)], [g]], ["input", "prediction"], "p", boxes={(0, 0): [(5, 5, 20, 20)]}, root=out), V.bars({"otsu": .8, "k-means": .85}, "Dice", "SYNTHETIC", "b", {"otsu": (.75, .84), "k-means": (.8, .9)}, root=out),
         V.confusion(dict(tn=80, fp=20, fn=10, tp=90), "SYNTHETIC", "c", root=out), V.training_curves(log, "SYNTHETIC", "t", root=out), V.lines({"a": [1, 2], "b": [2, 3]}, "x", "y", "SYNTHETIC", "l", root=out)]
    assert all(p.stat().st_size > 3000 for p in f)
