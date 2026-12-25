"""Segmentation metrics and the training loss.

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


def dice_coef_loss(logits, y, smooth=1.0):
    """1 - mean soft Dice over the foreground classes. logits: (B, C, H, W), y: integer labels (B, H, W)."""
    import torch.nn.functional as F        # imported here so the classical methods do not load torch
    p = logits.softmax(1)[:, 1:]
    t = F.one_hot(y, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    i, s = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    return 1 - ((2 * i + smooth) / (s + smooth)).mean()


class SegLoss:
    """w_ce * cross-entropy (or focal) + w_dice * dice_coef_loss."""
    def __init__(self, w_ce=1.0, w_dice=1.0, focal_gamma=0.0, class_weights=None):
        self.w_ce, self.w_dice, self.g, self.cw = w_ce, w_dice, focal_gamma, class_weights

    def __call__(self, logits, y):
        import torch
        import torch.nn.functional as F
        logits = logits.float()            # Dice sums overflow FP16 at 512x512
        w = torch.tensor(self.cw, device=logits.device) if self.cw else None
        ce = F.cross_entropy(logits, y, weight=w, reduction="none")
        if self.g > 0: ce = (1 - torch.exp(-ce)) ** self.g * ce
        loss = self.w_ce * ce.mean()
        return loss + self.w_dice * dice_coef_loss(logits, y) if self.w_dice else loss
