"""Report figures. One colour per anatomical class everywhere: right lung blue, left lung orange, heart aqua."""
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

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


def panels(rows, titles, name=None, row_labels=None, legend=True, **kw):
    """rows: list of lists of images. An item is a gray image, or (gray, label mask) to overlay."""
    r, c = len(rows), max(map(len, rows)); fig, ax = plt.subplots(r, c, figsize=(2.3 * c, 2.4 * r + .3), squeeze=False)
    for i, row in enumerate(rows):
        for a in ax[i, len(row):]: a.axis("off")          # rows may have different lengths
        for j, it in enumerate(row):
            a = ax[i, j]; a.imshow(overlay(*it) if isinstance(it, tuple) else it, cmap="gray"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values(): s.set_visible(False)
            if i == 0: a.set_title(titles[j])
            if j == 0 and row_labels: a.set_ylabel(row_labels[i], color=INK)
    if legend: fig.legend(handles=[Patch(color=COLORS[k], label=NAMES[k]) for k in COLORS], loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .05 if legend else 0, 1, 1))
    return save(fig, name, **kw) if name else fig


def lines(series, xlabel, ylabel, title, name=None, x=None, **kw):
    """series: {label: values}; at most four."""
    if len(series) > 4: raise ValueError("more than four lines: use separate panels")
    fig, a = plt.subplots(figsize=(5.2, 3.2))
    for (k, v), c in zip(series.items(), SERIES): a.plot(x if x is not None else np.arange(1, len(v) + 1), v, color=c, lw=2, label=k, marker="o" if len(v) == 1 else None)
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


def training_curves(log, title, name=None, **kw):
    """Loss, mean Dice (training and validation) and validation Dice per organ, one panel each. Dots keep a single epoch visible."""
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3)); e = log.epoch + 1
    sets = [("loss", {"training": "train_loss", "validation": "val_loss"}), ("mean Dice", {"training": "train_score", "validation": "score"}),
            ("validation Dice per organ", {n: "dice_" + n.replace(" ", "_") for n in NAMES.values()})]
    for a, (what, cols) in zip(ax, sets):
        for (k, c), col in zip(cols.items(), SERIES):
            if c in log and log[c].notna().any(): a.plot(e, log[c], color=col, lw=2, marker="o", ms=4, label=k)
        a.set(xlabel="epoch"); a.set_title(what, loc="left"); a.legend(); a.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        if len(log) == 1: a.set_xlim(e.iloc[0] - .5, e.iloc[0] + .5)
    fig.suptitle(title, x=.01, ha="left", fontsize=11); fig.tight_layout()
    return save(fig, name, **kw) if name else fig


def training_table(log):
    """Training and validation metrics of the latest epoch and of the best one so far."""
    import pandas as pd
    cols = {"loss": ("train_loss", "val_loss"), "mean Dice": ("train_score", "score"), "IoU": ("train_iou", "iou")}
    cols.update({f"Dice {n}": (f"train_dice_{n.replace(' ', '_')}", f"dice_{n.replace(' ', '_')}") for n in NAMES.values()}); rows = {}
    for what, r in (("latest", log.iloc[-1]), ("best", log.loc[log.score.idxmax()])):
        for i, s in enumerate(("training", "validation")): rows[(f"{what} (epoch {int(r.epoch) + 1})", s)] = {k: r.get(c[i], np.nan) for k, c in cols.items()}
    return pd.DataFrame(rows).T.round(4).astype(object).where(lambda d: d.notna(), "-")


class LiveTraining:
    """Notebook display for Train.run(monitor=...): a progress line, a metrics table updated after each epoch,
    and the curves once at the end or when training is paused."""
    def __init__(self, title, epochs):
        from IPython.display import display
        self.title, self.epochs, self.t0, self.last, self.ep = title, epochs, 0, 0, None
        self.text = display({"text/plain": "starting..."}, raw=True, display_id=True)
        self.table = display({"text/plain": "The metrics appear after the first epoch."}, raw=True, display_id=True); self.log = None

    def step(self, ep, i, n, loss):
        now = time.time()
        if ep != self.ep: self.ep, self.t0, self.last = ep, now, 0
        if now - self.last < 1 and i < n: return          # redraw at most once a second
        self.last = now; k = 30 * i // n; left = (now - self.t0) / max(i - 1, 1) * (n - i)
        self.text.update({"text/plain": f"epoch {ep + 1} of at most {self.epochs}  [{'#' * k}{'.' * (30 - k)}]  batch {i}/{n}  loss {loss:.4f}  "
                                        + (f"about {left:.0f} s left in this epoch" if i < n else "checking validation images...")}, raw=True)

    def epoch(self, log):
        import pandas as pd
        self.log = pd.DataFrame(log); self.table.update(training_table(self.log))

    def finish(self):
        from IPython.display import display
        if self.log is None: return                       # stopped before the first epoch ended
        b = self.log.loc[self.log.score.idxmax()]
        fig = training_curves(self.log, f"{self.title}: best validation Dice {b.score:.3f} at epoch {int(b.epoch) + 1}")
        display(fig); plt.close(fig)
