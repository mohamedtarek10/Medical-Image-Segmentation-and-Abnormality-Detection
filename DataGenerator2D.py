"""Torch datasets on the 512 px PNG cache. Images are read lazily; nothing is held in RAM."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from Preprocessing import read_gray, zscore

CLASSES = ("background", "right lung", "left lung", "heart")


def augment(img, mask, rng, p):
    """Small rotation/shift/scale and brightness/contrast only.
    No horizontal flip: it would move the heart to the wrong side (dextrocardia) and swap lung labels."""
    if rng.random() < p.get("geom", 0.8):
        n = img.shape[0]
        M = cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(-1, 1) * p.get("rotate", 10), 1 + rng.uniform(-1, 1) * p.get("scale", 0.1))
        M[:, 2] += rng.uniform(-1, 1, 2) * p.get("shift", 0.05) * n
        img = cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR)
        if mask is not None: mask = cv2.warpAffine(mask, M, (n, n), flags=cv2.INTER_NEAREST)
    if rng.random() < p.get("photo", 0.8):
        x = img.astype(np.float32) / 255
        x = np.clip(x, 0, 1) ** np.exp(rng.uniform(-1, 1) * p.get("gamma", 0.3))
        x = (x - 0.5) * (1 + rng.uniform(-1, 1) * p.get("contrast", 0.2)) + 0.5
        img = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    return img, mask


class DataGenerator2D(Dataset):
    def __init__(self, df, cache_dir, masks_dir=None, size=512, targets=None, aug=None):
        self.names = df.image.tolist(); self.cache, self.masks = Path(cache_dir), Path(masks_dir) if masks_dir else None
        self.size, self.aug = size, aug
        self.y = df[targets].to_numpy(np.float32) if targets else None

    def __len__(self): return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]; img = read_gray(self.cache / n)
        mask = read_gray(self.masks / n) if self.masks else None
        if img.shape[0] != self.size:
            img = cv2.resize(img, (self.size,) * 2, interpolation=cv2.INTER_AREA)
            if mask is not None: mask = cv2.resize(mask, (self.size,) * 2, interpolation=cv2.INTER_NEAREST)
        if self.aug:
            rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,))))   # torch RNG: differs per worker and epoch
            img, mask = augment(img, mask, rng, self.aug)
        out = {"image": torch.from_numpy(zscore(img))[None], "name": n}
        if mask is not None: out["mask"] = torch.from_numpy(mask.astype(np.int64))
        if self.y is not None: out["y"] = torch.from_numpy(self.y[i])
        return out
