"""Load checkpoints and predict.
  python Inference.py path/to/xray.png [--seg unet] [--out results/predictions]
Research code, not a medical device.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from Evaluation_matrices import cardiothoracic_ratio
from Preprocessing import read_gray, write_png, zscore


def load(exp, root="ModelWeights_Normal", dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu"); f = Path(root) / exp / "best.pt"
    if not f.exists(): raise FileNotFoundError(f"{f} not found - train first: python Train.py --exp {exp}")
    s = torch.load(f, map_location=dev, weights_only=False); c = s["cfg"]
    if c["task"] == "segmentation":
        from Models import segmentation_model
        net = segmentation_model(c["model"])
    else:
        from Models import Densenet
        net = Densenet(len(c["targets"]), pretrained=False).build_model()
    net.load_state_dict(s["net"])
    return net.to(dev).eval(), c


def to_tensor(img, size, dev):
    if img.shape[0] != size: img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(zscore(img))[None, None].to(dev)


@torch.no_grad()
def predict_mask(net, img, size):
    dev = next(net.parameters()).device
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        o = net(to_tensor(img, size, dev))
    return o.argmax(1)[0].byte().cpu().numpy()


def predict_class(net, img, size):
    """Probabilities, and one activation map per target at `size` (maps are not segmentations)."""
    p, cam = net.cam(to_tensor(img, size, next(net.parameters()).device))
    return p[0].cpu().numpy(), cam[0].cpu().numpy()


def largest_component(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return lab == 1 + st[1:, 4].argmax() if n > 1 else m.astype(bool)


def clean(mask):
    """Keep the largest component of each organ, so one stray pixel cannot change a width measurement."""
    out = np.zeros_like(mask)
    for k in (1, 2, 3): out[largest_component(mask == k) & (mask == k)] = k
    return out


def ctr_from_mask(mask):
    return cardiothoracic_ratio((mask == 1) | (mask == 2), mask == 3)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("image"); a.add_argument("--seg", default="unet"); a.add_argument("--out", default="results/predictions"); a = a.parse_args()
    from Visualization import overlay
    img = read_gray(a.image); net, c = load(a.seg); m = clean(predict_mask(net, img, c["size"]))
    Path(a.out).mkdir(parents=True, exist_ok=True); stem = Path(a.image).stem
    write_png(Path(a.out) / f"{stem}_mask.png", m)
    write_png(Path(a.out) / f"{stem}_overlay.png", overlay(cv2.resize(img, m.shape[::-1]), m)[..., ::-1])
    print(f"cardiothoracic ratio: {ctr_from_mask(m):.3f} (above 0.50 suggests cardiomegaly on an adult PA film)")
    try:
        cn, cc = load("classifier"); p, _ = predict_class(cn, img, cc["size"])
        print({t: round(float(v), 3) for t, v in zip(cc["targets"], p)})
    except FileNotFoundError as e: print(e)
