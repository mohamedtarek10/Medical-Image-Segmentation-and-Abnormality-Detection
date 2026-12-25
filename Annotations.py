"""NIH ChestX-ray14 metadata, boxes, CheXmask RLE decoding and patient-level splits."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

BOX_LABEL_FIX = {"Infiltrate": "Infiltration"}


def load_metadata(ann_dir) -> pd.DataFrame:
    ann = Path(ann_dir)
    d = pd.read_csv(ann / "Data_Entry_2017_v2020.csv")
    d = d.rename(columns={"Image Index": "image", "Finding Labels": "labels", "Patient ID": "patient",
                          "Patient Age": "age", "Patient Gender": "sex", "View Position": "view"})
    d = d[["image", "labels", "patient", "age", "sex", "view"]]
    test = set((ann / "test_list.txt").read_text().split())
    trainval = set((ann / "train_val_list.txt").read_text().split())
    d["official"] = np.where(d.image.isin(test), "test", np.where(d.image.isin(trainval), "trainval", "none"))
    return d


def load_boxes(ann_dir) -> pd.DataFrame:
    """Boxes are x, y, w, h in the 1024x1024 image frame."""
    b = pd.read_csv(Path(ann_dir) / "BBox_List_2017.csv").iloc[:, :6]
    b.columns = ["image", "label", "x", "y", "w", "h"]
    b["label"] = b.label.replace(BOX_LABEL_FIX)
    return b


def has(labels: pd.Series, name: str) -> pd.Series:
    return labels.str.split("|").apply(lambda v: name in v)


def rle_decode(rle: str, shape) -> np.ndarray:
    """CheXmask RLE: space-separated (start, length) pairs, row-major. See tests for the convention check."""
    s = np.array(str(rle).split(), dtype=np.int64)
    out = np.zeros(shape[0] * shape[1], np.uint8)
    for a, n in zip(s[0::2] , s[1::2]):
        out[a:a + n] = 1
    return out.reshape(shape)


def select_subset(meta: pd.DataFrame, boxes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """All cardiomegaly + sampled effusion + view-matched normals; all target-class boxed images are kept.

    Normals are sampled to the PA/AP mix of the positives, otherwise a model could
    use the view position (AP = bedside = sicker) as a shortcut for disease.
    """
    m = meta[(meta.age >= cfg["min_age"]) & (meta.age <= 100)].copy()
    for t in cfg["targets"]:
        m[t] = has(m.labels, t).astype(int)
    boxed = set(boxes[boxes.label.isin(cfg["targets"])].image)
    parts = []
    for part in ("trainval", "test"):
        p = m[m.official == part]
        card = p[p.Cardiomegaly == 1]
        eff = p[(p.Effusion == 1) & (p.Cardiomegaly == 0)]
        must = eff[eff.image.isin(boxed)]
        n = max(0, cfg["n_effusion"][part] - len(must))
        eff = pd.concat([must, eff.drop(must.index).sample(n, random_state=cfg["seed"])])
        pos = pd.concat([card, eff])
        extra = p[p.image.isin(boxed) & ~p.image.isin(pos.image)]
        norm = p[p.labels == "No Finding"]
        pa = (pos.view == "PA").mean()
        n_pa = int(round(cfg["n_normal"][part] * pa))
        norm = pd.concat([norm[norm.view == "PA"].sample(n_pa, random_state=cfg["seed"]),
                          norm[norm.view == "AP"].sample(cfg["n_normal"][part] - n_pa, random_state=cfg["seed"])])
        parts.append(pd.concat([pos, extra, norm]))
    out = pd.concat(parts).drop_duplicates("image")
    # validation: whole patients taken from the official train_val part
    rng = np.random.default_rng(cfg["seed"])
    pats = np.sort(out[out.official == "trainval"].patient.unique())
    val = set(rng.permutation(pats)[: int(round(cfg["val_fraction"] * len(pats)))])
    out["split"] = np.where(out.official == "test", "test", np.where(out.patient.isin(val), "val", "train"))
    assert_patient_disjoint(out)
    return out.sort_values("image").reset_index(drop=True)


def assert_patient_disjoint(df: pd.DataFrame) -> None:
    n = df.groupby("patient").split.nunique()
    if (n > 1).any():
        raise ValueError(f"patient leakage: {list(n[n > 1].index[:5])}")
