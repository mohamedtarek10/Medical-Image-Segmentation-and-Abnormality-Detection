"""Load checkpoints and predict.
  python Inference.py path/to/xray.png [--attention] [--out results/predictions]
Research code, not a medical device.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from DataGenerator2D import CLASSES
from Models import Unet
from Preprocessing import read_gray, write_png, zscore


def load(exp, root="ModelWeights_Normal", dev=None):
    """exp: `unet` or `unet_attention`. The checkpoint itself says whether attention is on."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu"); f = Path(root) / exp / "best.pt"
    if not f.exists(): raise FileNotFoundError(f"{f} not found - train first: python Train.py{' --attention' if exp == 'unet_attention' else ''}")
    s = torch.load(f, map_location=dev, weights_only=False); c = s["cfg"]
    net = Unet(**c["model"]).build_model(); net.load_state_dict(s["net"])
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


def largest_component(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return lab == 1 + st[1:, 4].argmax() if n > 1 else m.astype(bool)


def clean(mask):
    """Keep the largest component of each organ, which drops stray pixels."""
    out = np.zeros_like(mask)
    for k in (1, 2, 3): out[largest_component(mask == k) & (mask == k)] = k
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("image"); a.add_argument("--attention", action="store_true"); a.add_argument("--out", default="results/predictions"); a = a.parse_args()
    from Visualization import overlay
    img = read_gray(a.image); net, c = load("unet_attention" if a.attention else "unet"); m = clean(predict_mask(net, img, c["size"]))
    Path(a.out).mkdir(parents=True, exist_ok=True); stem = Path(a.image).stem
    write_png(Path(a.out) / f"{stem}_mask.png", m)
    write_png(Path(a.out) / f"{stem}_overlay.png", overlay(cv2.resize(img, m.shape[::-1]), m)[..., ::-1])
    print({name: f"{(m == k).mean():.1%} of the image" for k, name in enumerate(CLASSES) if k}); print("saved to", a.out)
    from Heart_size import heart_ratio
    print(f"heart width / chest width: {heart_ratio(m):.2f} (above about 0.5 on a standing PA X-ray suggests an enlarged heart; not a diagnosis)")
