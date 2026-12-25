"""Build the 512 px images, decode the CheXmask masks, check both, write the audit.
  python 'DATA ORGANIZER/prepare_data.py'            # safe to re-run
"""
import hashlib, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Annotations import assert_patient_disjoint, rle_decode
from Preprocessing import read_gray, resize, write_png
from Utils import load_yaml, save_json

CFG = load_yaml("configs/dataset.yaml")


def cache_image(name):
    """Returns (name, status, md5 of decoded pixels, intensity std)."""
    try:
        img = read_gray(Path(CFG["images_dir"]) / name)
    except IOError:
        return name, "corrupt", "", float("nan")
    dst = Path(CFG["cache_dir"]) / name
    small = resize(img, CFG["cache_size"])
    if not dst.exists(): write_png(dst, small)
    return name, "ok" if img.shape == (1024, 1024) else f"shape{img.shape}", hashlib.md5(img.tobytes()).hexdigest(), float(img.std())


def write_mask(row):
    shape = (int(row["Height"]), int(row["Width"]))
    m = np.zeros(shape, np.uint8)
    m[rle_decode(row["Right Lung"], shape) > 0] = 1
    m[rle_decode(row["Left Lung"], shape) > 0] = 2
    m[rle_decode(row["Heart"], shape) > 0] = 3          # heart wins where contours overlap
    small = cv2.resize(m, (CFG["cache_size"],) * 2, interpolation=cv2.INTER_NEAREST)
    write_png(Path(CFG["masks_dir"]) / row["Image Index"], small)
    return row["Image Index"], [int((small == k).sum()) for k in (1, 2, 3)]


if __name__ == "__main__":
    for k in ("cache_dir", "masks_dir"): Path(CFG[k]).mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(CFG["manifest"]); assert_patient_disjoint(man)
    present = man[[(Path(CFG["images_dir"]) / i).exists() for i in man.image]]
    with ProcessPoolExecutor(6) as ex: res = list(ex.map(cache_image, present.image, chunksize=32))
    r = pd.DataFrame(res, columns=["image", "status", "md5", "std"])
    dup = r[(r.md5 != "") & r.md5.duplicated(keep=False)]
    cols = ["Image Index", "Dice RCA (Mean)", "Left Lung", "Right Lung", "Heart", "Height", "Width"]
    keep = pd.concat([c[c["Image Index"].isin(set(man.image))] for c in pd.read_csv(CFG["chexmask_csv"], usecols=cols, chunksize=4000)])
    with ProcessPoolExecutor(6) as ex: areas = list(ex.map(write_mask, keep.to_dict("records"), chunksize=32))
    audit = dict(manifest=len(man), downloaded=len(present), missing=len(man) - len(present), corrupt=int((r.status == "corrupt").sum()),
                 odd_shape=int(r.status.str.startswith("shape").sum()), exact_duplicates=int(len(dup)), duplicate_images=dup.image.tolist()[:20],
                 nearly_blank=int((r["std"] < 10).sum()), masks_written=len(areas), masks_with_empty_class=sum(min(a) == 0 for _, a in areas),
                 rca_below_threshold=int((keep["Dice RCA (Mean)"] < CFG["min_rca"]).sum()), split=man.split.value_counts().to_dict())
    save_json(audit, "results/metrics/data_audit.json"); print(audit)
