"""Lecture 8 segmentation methods applied to LUNG FIELD segmentation.

Lecture methods : greylevel thresholding (fixed T; T minimising within-group variance),
                  k-means, mean shift, hierarchical (agglomerative) clustering.
Added by project: contrast windowing/CLAHE, Gaussian smoothing, `body_region`, and `lung_postprocess`
                  (border clearing, opening, component selection, hole filling).
Every method first yields a binary "dark" map, because aerated lung is darker than tissue.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from .preprocessing import clahe, window

SIZE = 256


def within_group_variance(img):
    """sigma_W^2(T) for T = 0..255, group o: i <= T, group b: i > T (lecture slides 23-26)."""
    P = np.bincount(img.ravel(), minlength=256).astype(float); P /= P.sum()
    i = np.arange(256)
    po = np.cumsum(P); pb = 1 - po
    m1, m2 = np.cumsum(i * P), np.cumsum(i * i * P)
    with np.errstate(divide="ignore", invalid="ignore"):
        vo = m2 / po - (m1 / po) ** 2
        vb = (m2[-1] - m2) / pb - ((m1[-1] - m1) / pb) ** 2
        w = vo * po + vb * pb
    w[(po <= 1e-12) | (pb <= 1e-12)] = np.inf
    return w


def otsu_threshold(img) -> int:
    return int(np.argmin(within_group_variance(img)))


def body_region(img, air):
    """False on near-black regions connected to the image border: air outside the patient and collimation.
    Otherwise that air is the darkest cluster, and the threshold separates air from body instead of lung from tissue."""
    if air <= 0: return np.ones(img.shape, bool)
    lab, n = ndi.label(img <= air)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    body = ~np.isin(lab, edge[edge > 0])
    return body if body.mean() > 0.2 else np.ones(img.shape, bool)


def threshold_dark(img, body, offset=0, **_):
    return img <= np.clip(otsu_threshold(img[body]) + offset, 0, 254)


def fixed_dark(img, body, T=110, **_):
    return img <= T


def kmeans(X, k, iters=50, restarts=3, seed=0, weights=None):
    """Lloyd's algorithm (slides 36-39) with several random starts (slide 51). Returns labels, centres, SSE."""
    X = np.asarray(X, np.float64); X = X[:, None] if X.ndim == 1 else X
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    rng = np.random.default_rng(seed); best = None
    p = w / w.sum(); k = min(k, int((p > 0).sum()))
    for _ in range(restarts):
        c = X[rng.choice(len(X), k, replace=False, p=p)]
        for _ in range(iters):
            d = ((X[:, None] - c[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            new = np.array([np.average(X[lab == j], axis=0, weights=w[lab == j]) if w[lab == j].sum() > 0 else c[j] for j in range(k)])
            if np.allclose(new, c, atol=1e-3): break
            c = new
        d = ((X[:, None] - c[None]) ** 2).sum(-1); lab = d.argmin(1)
        sse = float((w * d.min(1)).sum())
        if best is None or sse < best[2]: best = (lab, c, sse)
    return best


def _hist(img):
    v = np.arange(256, dtype=float)
    return v, np.bincount(img.ravel(), minlength=256).astype(float)


def _dark_lut(labels, centres, n_dark):
    """Clusters ordered by mean intensity; the n_dark darkest are foreground."""
    order = np.argsort(np.asarray(centres).ravel())
    return np.isin(labels, order[:n_dark])


def kmeans_dark(img, body, k=3, n_dark=1, seed=0, **_):
    # 1-D intensity feature space: clustering the weighted histogram equals clustering all pixels
    v, h = _hist(img[body])
    lab, c, _s = kmeans(v, k, weights=h, seed=seed)
    return _dark_lut(lab, c, min(n_dark, len(c) - 1))[img]


def kmeans_sse(img, k, seed=0):
    v, h = _hist(img)
    return kmeans(v, k, weights=h, seed=seed)[2]


def mean_shift_modes(img, h, iters=300, tol=1e-2):
    """Gaussian-kernel mean shift on intensity (slides 83-85): x <- sum x_i g(|x-x_i|^2/h^2) / sum g."""
    v, w = _hist(img)
    x = v.copy()
    for _ in range(iters):
        g = np.exp(-((x[:, None] - v[None]) / h) ** 2) * w[None]
        s = g.sum(1)
        new = np.where(s > 1e-9, (g * v[None]).sum(1) / np.maximum(s, 1e-9), x)
        if np.abs(new - x).max() < tol:
            x = new; break
        x = new
    order = np.argsort(x); lab = np.zeros(256, int); modes = [x[order[0]]]
    for a, b in zip(order[:-1], order[1:]):          # windows ending near the same mode merge
        if x[b] - x[a] > h / 2: modes.append(x[b])
        lab[b] = len(modes) - 1
    return lab, np.array(modes)


def meanshift_dark(img, body, h=20.0, n_dark=1, **_):
    lab, modes = mean_shift_modes(img[body], h)
    if len(modes) < 2: return np.zeros(img.shape, bool)   # one mode: no segmentation exists at this bandwidth
    return _dark_lut(lab, modes, min(n_dark, len(modes) - 1))[img]


def hierarchical_dark(img, body, k=3, n_dark=1, grid=48, linkage="ward", **_):
    """Bottom-up clustering (slides 90-96). O(n^2) memory forces a coarse grid of block means."""
    from scipy.cluster.hierarchy import fcluster, linkage as link
    small = cv2.resize(img, (grid, grid), interpolation=cv2.INTER_AREA).astype(float)
    small = small[cv2.resize(body.astype(np.uint8), (grid, grid), interpolation=cv2.INTER_NEAREST) > 0]
    lab = fcluster(link(small.reshape(-1, 1), linkage), k, "maxclust") - 1
    c = np.array([small[lab == j].mean() for j in range(lab.max() + 1)])
    if len(c) < 2: return np.zeros(img.shape, bool)
    # propagate to pixels through the nearest cluster mean
    near = np.abs(np.arange(256)[:, None] - c[None]).argmin(1)
    return _dark_lut(near, c, min(n_dark, len(c) - 1))[img]


METHODS = {"fixed_threshold": fixed_dark, "otsu": threshold_dark, "kmeans": kmeans_dark,
           "meanshift": meanshift_dark, "hierarchical": hierarchical_dark}


def lung_postprocess(dark, open_r=3, close_r=5, min_area=0.02):
    """Drop dark regions touching the border (air outside the body), keep the two best lung candidates."""
    m = dark.astype(np.uint8); n = m.shape[0]
    if open_r: m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1,) * 2))
    cnt, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
    cand = []
    for j in range(1, cnt):
        x, y, w, h, a = st[j]
        edge = (lab[0] == j).sum() + (lab[-1] == j).sum() + (lab[:, 0] == j).sum() + (lab[:, -1] == j).sum()
        if a < min_area * n * n or edge > 0.1 * n: continue
        cand.append((a, j))
    keep = np.isin(lab, [j for _, j in sorted(cand, reverse=True)[:2]])
    if close_r and keep.any():
        p = 2 * close_r
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1,) * 2)
        keep = cv2.morphologyEx(np.pad(keep, p).astype(np.uint8), cv2.MORPH_CLOSE, k)[p:-p, p:-p]
    return ndi.binary_fill_holes(keep)


def segment_lungs(img, method, params, postprocess=True):
    """img: uint8 grayscale of any square size -> boolean lung mask at SIZE x SIZE."""
    x = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA) if img.shape[0] != SIZE else img
    x = clahe(window(x), params.get("clahe", 0.0))
    s = params.get("sigma", 1.0)
    if s > 0: x = cv2.GaussianBlur(x, (0, 0), s)
    body = body_region(x, params.get("air", 15))
    d = METHODS[method](x, body, **params) & body
    if not postprocess: return d
    return lung_postprocess(d, params.get("open_r", 3), params.get("close_r", 5))
