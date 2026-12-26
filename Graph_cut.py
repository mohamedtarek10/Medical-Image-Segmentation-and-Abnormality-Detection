"""Graph cut with an average shape: a traditional method that finds the right lung, left lung and heart at the same time.
  python Graph_cut.py                    choose the settings on 60 validation images, check them on the other 240 (about 5 minutes)
  python Graph_cut.py path/to/xray.png   segment one X-ray

Not from Lecture 8. No neural network is used, but the average shape is learned from the training masks.
Every pixel gets one of 4 labels so that this total cost is as small as possible:
  sum over pixels       -log(average shape) - weight * log(chance of the grey level in that organ)
  sum over neighbours   smooth * exp(-difference in grey level^2 / (2 * mean difference^2)), paid where the label changes
The labels are found by alpha-expansion (Boykov, Veksler, Zabih 2001): repeated two-label cuts, each solved exactly.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from hashlib import md5
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from Preprocessing import read_gray, resize, window, write_png
from Utils import load_json, load_yaml, save_json

SIZE, WORKERS, BEST = 256, 8, Path("results/metrics/graph_cut_best.json")
# weight: trust in the grey levels, smooth: price of a border, move: how far the average shape follows the lungs of a first cut (0 to 1)
GRID = [dict(weight=w, smooth=s, move=m) for w in (.3, 1., 2., 4.) for s in (5., 20., 50., 120.) for m in (0., .3, 1.)]
STEPS = [(0, 1, 1.), (1, 0, 1.), (1, 1, .7), (1, -1, .7)]          # neighbour (down, right) and its share; diagonals are further away


# ---------------------------------------------------------------- graph cut
def ahead(a, dy, dx, fill=0):
    """For every pixel, the value of its neighbour at (y + dy, x + dx)."""
    o = np.full_like(a, fill); h, w = a.shape; o[:h - dy, max(0, -dx):w - max(0, dx)] = a[dy:, max(0, dx):w + min(0, dx)]; return o


def behind(a, dy, dx):
    """Move every value to the neighbour it refers to (the reverse of `ahead`)."""
    o = np.zeros_like(a); h, w = a.shape; o[dy:, max(0, dx):w + min(0, dx)] = a[:h - dy, max(0, -dx):w - max(0, dx)]; return o


def links(img):
    """Strength of the link to each neighbour: strong between similar pixels, weak across an edge."""
    x = img.astype(float); inside = [ahead(np.ones_like(x), dy, dx) for dy, dx, _ in STEPS]; d = [(ahead(x, dy, dx) - x) ** 2 for dy, dx, _ in STEPS]
    v = np.mean([(a * i).sum() / i.sum() for a, i in zip(d, inside)])
    return [i * c * np.exp(-a / (2 * v + 1e-6)) for a, i, (_, _, c) in zip(d, inside, STEPS)]


def cost(U, W, smooth, f):
    """Total cost of the labelling f. U: cost of every label at every pixel, W: links."""
    return np.take_along_axis(U, f[None], 0).sum() + smooth * sum((w * (ahead(f, dy, dx, -1) != f)).sum() for w, (dy, dx, _) in zip(W, STEPS))


def graph_cut(U, W, smooth, cycles=3):
    """Alpha-expansion: for one label at a time, find the best set of pixels that should change to it, until nothing improves."""
    import maxflow
    f = U.argmin(0); e = cost(U, W, smooth, f)
    for _ in range(cycles):
        start = e
        for a in range(len(U)):
            g = maxflow.Graph[float](); ids = g.add_grid_nodes(f.shape); change = U[a].astype(float).copy(); keep = np.take_along_axis(U, f[None], 0)[0].astype(float)
            for w, (dy, dx, _) in zip(W, STEPS):
                q = ahead(f, dy, dx); w = smooth * w; A, B, C = w * (f != q), w * (f != a), w * (q != a)      # cost if both keep, only q changes, only p changes
                change += C - A - behind(C, dy, dx); s = np.zeros((3, 3)); s[1 + dy, 1 + dx] = 1
                g.add_grid_edges(ids, weights=B + C - A, structure=s, symmetric=False)
            m = np.minimum(change, keep); g.add_grid_tedges(ids, change - m, keep - m); g.maxflow()
            n = np.where(g.get_grid_segments(ids), a, f); en = cost(U, W, smooth, n)
            if en < e - 1e-6: f, e = n, en
        if e >= start - 1e-6: break
    return f


# ---------------------------------------------------------------- average shape
def lung_box(mask):
    y, x = np.where((mask == 1) | (mask == 2)); return np.array([y.min(), y.max(), x.min(), x.max()], float)


def place(P, old, new):
    """Move and stretch the shape maps so that the lung box `old` lands on `new`."""
    sy, sx = (new[1] - new[0]) / (old[1] - old[0]), (new[3] - new[2]) / (old[3] - old[2]); A = np.array([[sx, 0, new[2] - sx * old[2]], [0, sy, new[0] - sy * old[0]]])
    o = np.stack([cv2.warpAffine(p.astype(np.float32), A, p.shape[::-1], flags=cv2.INTER_LINEAR) for p in P[1:]])
    return np.concatenate([1 - o.sum(0, keepdims=True).clip(0, 1), o])


def average_shape(masks):
    """Share of the masks in which each pixel belongs to each label. `fixed`: as they are. `aligned`: after their lung boxes are lined up on `box`."""
    boxes = np.array([lung_box(m) for m in masks]); b = boxes.mean(0); fixed, aligned = 0, 0
    for m, q in zip(masks, boxes): h = np.stack([m == k for k in range(4)]).astype(np.float32); fixed = fixed + h; aligned = aligned + place(h, q, b)
    return {"fixed": fixed / len(masks), "aligned": aligned / len(masks), "box": b, "range": np.percentile(boxes, [1, 99], axis=0)}


def load_shape(data):
    """Average shape of the training masks. Built once and kept beside the masks; built again if the training list changes."""
    d = pd.read_csv(data["manifest"]); names = d[d["split"] == "train"].image.tolist(); key = md5("".join(names).encode()).hexdigest(); f = Path(data["masks_dir"]).parent / "average_shape.npz"
    if f.exists():
        with np.load(f) as z:
            if str(z["key"]) == key: return {k: z[k] for k in z.files if k != "key"}
    with ThreadPoolExecutor(WORKERS) as t: s = average_shape(list(t.map(lambda n: resize(read_gray(Path(data["masks_dir"]) / n), SIZE, mask=True), names)))
    np.savez_compressed(f, key=key, **s); return s


# ---------------------------------------------------------------- segmentation
def grey_levels(img, w):
    """Smoothed histogram of the pixels, each counted with weight w."""
    h = ndi.gaussian_filter1d(np.bincount(img.ravel(), w.ravel(), 256), 6) + 1e-3 * w.sum() / 256 + 1e-9; return h / h.sum()


def pixel_cost(img, P, weight):
    """Grey levels of each organ are taken from this X-ray, where the average shape is most sure of the organ."""
    H = np.stack([grey_levels(img, np.where(p >= .7 * p.max(), p, 0)) for p in P]); return -np.log(P + 1e-3) - weight * np.log(H[:, img])


def largest_parts(f):
    """Largest connected part of every organ."""
    o = np.zeros(f.shape, np.uint8)
    for k in (1, 2, 3):
        lab, n = ndi.label(f == k)
        if n: o[lab == 1 + np.bincount(lab.ravel())[1:].argmax()] = k
    return o


def segment(img, shape, params):
    """img: uint8 grayscale, any square size -> SIZE x SIZE labels: 0 background, 1 right lung, 2 left lung, 3 heart."""
    x = cv2.GaussianBlur(window(resize(img, SIZE)), (0, 0), 1.); W = links(x); P = shape["fixed"]
    f = largest_parts(graph_cut(pixel_cost(x, P, params["weight"]), W, params["smooth"]))
    if params["move"] > 0:                                    # line the average shape up with the lungs that were found, then cut again
        b = np.clip(lung_box(f), *shape["range"]) if np.isin(f, (1, 2)).any() else shape["box"]       # an unusual box is pulled back to the training range
        P = place(shape["aligned"], shape["box"], params["move"] * b + (1 - params["move"]) * shape["box"])
        f = largest_parts(graph_cut(pixel_cost(x, P, params["weight"]), W, params["smooth"]))
    return f


def _one(path, shape, params): return segment(read_gray(path), shape, params)


def segment_many(names, data, params=None):
    """Label masks of several images, in the same order."""
    f = partial(_one, shape=load_shape(data), params=params or load_json(BEST)["params"])
    with ProcessPoolExecutor(WORKERS, initializer=cv2.setNumThreads, initargs=(1,)) as pool: yield from pool.map(f, [Path(data["cache_dir"]) / n for n in names], chunksize=4)


def dice2(p, g):
    """Dice of the lungs and of the heart."""
    from Evaluation_matrices import seg_scores
    p = cv2.resize(p.astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_NEAREST); return [seg_scores(np.isin(p, k), np.isin(g, k))["dice"] for k in ((1, 2), (3,))]


def _tune(name, data, shape, grid):
    x, g = read_gray(Path(data["cache_dir"]) / name), read_gray(Path(data["masks_dir"]) / name); return [dice2(segment(x, shape, p), g) for p in grid]


def tune(data, n=60, grid=GRID, out=BEST):
    """The same 60 validation images as for the lecture methods. The highest mean of lung and heart Dice wins."""
    d = pd.read_csv(data["manifest"]); d = d[d["split"] == "val"].sample(frac=1, random_state=data["seed"]).image; shape = load_shape(data)
    f = partial(_tune, data=data, shape=shape)
    with ProcessPoolExecutor(WORKERS, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        s = np.mean(list(pool.map(partial(f, grid=grid), d[:n])), 0); i = int(s.mean(1).argmax()); c = np.array(list(pool.map(partial(f, grid=[grid[i]]), d[n:])))[:, 0]
    a = np.array([dice2(shape["fixed"].argmax(0), read_gray(Path(data["masks_dir"]) / k)) for k in d[n:]]); name = lambda v: dict(zip(("lungs", "heart"), map(float, v)))
    r = {"params": grid[i], "settings_tried": len(grid), "tuning_images": n, "tuning_dice": name(s[i]), "check_images": len(d) - n, "check_dice": name(c.mean(0)), "check_dice_average_shape": name(a.mean(0)),
         "trials": [{**p, **name(v)} for p, v in zip(grid, s)]}
    save_json(r, out); return r


if __name__ == "__main__":
    data = load_yaml("configs/dataset.yaml")
    if len(sys.argv) > 1:
        from Heart_size import heart_ratio
        from Visualization import overlay
        x = read_gray(sys.argv[1]); m = segment(x, load_shape(data), load_json(BEST)["params"]); o = Path("results/predictions"); o.mkdir(parents=True, exist_ok=True); o /= f"{Path(sys.argv[1]).stem}_graph_cut.png"
        write_png(o, overlay(resize(x, SIZE), m)[..., ::-1]); print("saved", o, f"- heart width / chest width: {heart_ratio(m):.2f}")
    else:
        r = tune(data); print({k: v for k, v in r.items() if k != "trials"})
