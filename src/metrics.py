"""Segmentation, box and classification metrics.

All segmentation scores are computed per image from the confusion counts of HARD
masks, then averaged. They are bounded in [0, 1] by construction.
"""
import numpy as np


def confusion(pred, gt):
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    if p.shape != g.shape:   # silent broadcasting is what lets an IoU exceed 1
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    return tp, fp, fn, p.size - tp - fp - fn


def _div(a, b):
    return a / b if b else 1.0   # empty prediction on empty target counts as correct


def seg_scores(pred, gt) -> dict:
    tp, fp, fn, tn = confusion(pred, gt)
    return dict(dice=_div(2 * tp, 2 * tp + fp + fn), iou=_div(tp, tp + fp + fn), precision=_div(tp, tp + fp),
                recall=_div(tp, tp + fn), specificity=_div(tn, tn + fp))


def mask_box(m):
    """Tight x, y, w, h, or None when empty."""
    ys, xs = np.where(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def box_iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u else 0.0


def cardiothoracic_ratio(lungs, heart):
    """Max horizontal heart extent / max horizontal lung-field extent (thoracic width proxy).

    Both are horizontal, so any left-right rescaling of the image cancels.
    """
    h, l = mask_box(heart), mask_box(lungs)
    return float("nan") if h is None or l is None else h[2] / l[2]


def binary_report(y, score, thr) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int); score = np.asarray(score, float); p = score >= thr
    tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum()); tn = int((~p & (y == 0)).sum())
    pr, se = _div(tp, tp + fp), _div(tp, tp + fn)
    return dict(n=len(y), positives=int(y.sum()), auc=roc_auc_score(y, score), ap=average_precision_score(y, score), threshold=float(thr),
                precision=pr, sensitivity=se, specificity=_div(tn, tn + fp), f1=_div(2 * tp, 2 * tp + fp + fn), tp=tp, fp=fp, fn=fn, tn=tn)


def youden_threshold(y, score):
    from sklearn.metrics import roc_curve
    f, t, th = roc_curve(y, score)
    return float(th[1:][np.argmax((t - f)[1:])])


def patient_bootstrap(values_fn, patients, n=1000, seed=42):
    """95% CI, resampling patients (images of one patient are not independent)."""
    patients = np.asarray(patients); u, inv = np.unique(patients, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))])
        try:
            v = values_fn(s)
        except ValueError:
            continue
        if np.isfinite(v): out.append(v)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
