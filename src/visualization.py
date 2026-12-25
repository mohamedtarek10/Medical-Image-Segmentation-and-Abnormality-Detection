"""Report figures. One colour per anatomical class everywhere: right lung blue, left lung orange, heart aqua."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}; NAMES = {1: "right lung", 2: "left lung", 3: "heart"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]; INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10, "text.color": INK,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False})


def _rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])


def save(fig, name, root="results/figures"):
    p = Path(root) / f"{name}.png"; p.parent.mkdir(parents=True, exist_ok=True); fig.savefig(p); plt.close(fig); return p


def overlay(img, mask, alpha=0.38):
    out = np.repeat(img[..., None], 3, 2).astype(float)
    for k, c in COLORS.items(): out[mask == k] = (1 - alpha) * out[mask == k] + alpha * _rgb(c)
    return out.astype(np.uint8)


def panels(rows, titles, name=None, row_labels=None, boxes=None, legend=True, **kw):
    """rows: list of lists of images. An item is a gray image, or (gray, label mask) to overlay.
    boxes: {(row, col): [(x, y, w, h), ...]} in that panel's pixels."""
    r, c = len(rows), max(map(len, rows)); fig, ax = plt.subplots(r, c, figsize=(2.3 * c, 2.4 * r + .3), squeeze=False)
    for i, row in enumerate(rows):
        for a in ax[i, len(row):]: a.axis("off")          # rows may have different lengths
        for j, it in enumerate(row):
            a = ax[i, j]; a.imshow(overlay(*it) if isinstance(it, tuple) else it, cmap="gray"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values(): s.set_visible(False)
            if i == 0: a.set_title(titles[j])
            if j == 0 and row_labels: a.set_ylabel(row_labels[i], color=INK)
            for b in (boxes or {}).get((i, j), []): a.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec="#f2a600", lw=1.6))
    if legend: fig.legend(handles=[Patch(color=COLORS[k], label=NAMES[k]) for k in COLORS], loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .05 if legend else 0, 1, 1))
    return save(fig, name, **kw) if name else fig


def lines(series, xlabel, ylabel, title, name=None, x=None, **kw):
    """series: {label: values}; at most four."""
    if len(series) > 4: raise ValueError("more than four lines: use separate panels")
    fig, a = plt.subplots(figsize=(5.2, 3.2))
    for (k, v), c in zip(series.items(), SERIES): a.plot(x if x is not None else np.arange(1, len(v) + 1), v, color=c, lw=2, label=k)
    a.set(xlabel=xlabel, ylabel=ylabel); a.set_title(title, loc="left")
    if len(series) > 1: a.legend()
    return save(fig, name, **kw) if name else fig


def bars(values, xlabel, title, name=None, errors=None, fmt="{:.3f}", **kw):
    """Horizontal bars, one hue. errors: {label: (low, high)} confidence limits."""
    k = list(values); v = [values[i] for i in k]; fig, a = plt.subplots(figsize=(5.4, .42 * len(k) + 1)); y = np.arange(len(k))
    a.barh(y, v, color=SERIES[0], height=.55); top = list(v)
    if errors:
        lo, hi = np.array([errors[i] for i in k]).T; a.errorbar(v, y, xerr=[np.array(v) - lo, hi - np.array(v)], fmt="none", ecolor=INK, lw=1, capsize=2); top = list(hi)
    for i, (t, w) in enumerate(zip(top, v)): a.annotate(fmt.format(w), (t, i), xytext=(5, 0), textcoords="offset points", va="center")
    a.set_yticks(y, k); a.invert_yaxis(); a.grid(axis="y", visible=False); a.set_xlabel(xlabel); a.set_title(title, loc="left"); a.margins(x=.14)
    return save(fig, name, **kw) if name else fig


def confusion(rep, title, name=None, **kw):
    m = np.array([[rep["tn"], rep["fp"]], [rep["fn"], rep["tp"]]]); fig, a = plt.subplots(figsize=(3, 2.8)); q = m / m.sum(1, keepdims=True)
    a.imshow(q, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#1757ac"]), vmin=0, vmax=1); a.grid(False)
    for i in range(2):
        for j in range(2): a.text(j, i, f"{m[i, j]}\n{q[i, j]:.0%}", ha="center", va="center", color="white" if q[i, j] > .5 else INK)
    a.set_xticks([0, 1], ["negative", "positive"]); a.set_yticks([0, 1], ["negative", "positive"]); a.set(xlabel="predicted", ylabel="NIH label"); a.set_title(title, loc="left")
    return save(fig, name, **kw) if name else fig


def training_curves(log, title, name, **kw):
    """Loss and score are different scales, so they get separate panels, never a second axis."""
    cols = [c for c in log if c.startswith(("dice_", "auc_"))] + (["iou"] if "iou" in log else []); fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2)); e = log.epoch + 1
    for k, c in zip(("train_loss", "val_loss"), SERIES): a.plot(e, log[k], color=c, lw=2, label=k.replace("_", " "))
    for k, c in zip(cols, SERIES): b.plot(e, log[k], color=c, lw=2, label=k.replace("_", " "))
    a.set(xlabel="epoch", ylabel="loss"); b.set(xlabel="epoch", ylabel="validation score"); a.legend(); b.legend(); a.set_title(title, loc="left"); fig.tight_layout()
    return save(fig, name, **kw)
