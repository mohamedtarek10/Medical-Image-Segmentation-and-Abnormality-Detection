"""Grayscale preprocessing shared by classical and deep pipelines."""
import cv2
import numpy as np


def read_gray(path) -> np.ndarray:
    # some NIH PNGs are RGBA; IMREAD_GRAYSCALE collapses them to one 8-bit channel
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if img is None:
        raise IOError(f"unreadable image: {path}")
    return img


def write_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(path)
    buf.tofile(str(path))


def resize(img, size, mask=False):
    """NIH images are already square (1024x1024), so a square resize adds no new distortion."""
    if img.shape[0] != img.shape[1]:
        raise ValueError(f"expected a square image, got {img.shape}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)


def scale_box(box, src=1024, dst=512):
    """x, y, w, h between square frames."""
    return tuple(float(v) * dst / src for v in box)


def window(img, lo=1, hi=99):
    """Percentile contrast stretch to uint8 (robust to burned-in markers)."""
    a, b = np.percentile(img, [lo, hi])
    return (np.clip((img.astype(np.float32) - a) / max(b - a, 1), 0, 1) * 255).astype(np.uint8)


def clahe(img, clip=2.0, grid=8):
    return cv2.createCLAHE(clip, (grid, grid)).apply(img) if clip > 0 else img


def zscore(img):
    x = img.astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)
