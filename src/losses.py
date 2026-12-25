"""Dice, cross-entropy and focal losses for C-class logits with integer targets."""
import torch
from torch import nn
import torch.nn.functional as F


class SegLoss(nn.Module):
    """w_ce * CE (or focal) + w_dice * (1 - mean foreground soft Dice)."""
    def __init__(self, w_ce=1.0, w_dice=1.0, focal_gamma=0.0, class_weights=None):
        super().__init__()
        self.w_ce, self.w_dice, self.g = w_ce, w_dice, focal_gamma
        self.register_buffer("cw", torch.tensor(class_weights) if class_weights else None)

    def forward(self, logits, y):
        logits = logits.float()            # Dice sums overflow FP16 at 512x512
        ce = F.cross_entropy(logits, y, weight=self.cw, reduction="none")
        if self.g > 0: ce = (1 - torch.exp(-ce)) ** self.g * ce
        loss = self.w_ce * ce.mean()
        if self.w_dice:
            p = logits.softmax(1)[:, 1:]
            t = F.one_hot(y, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
            i, s = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
            loss = loss + self.w_dice * (1 - ((2 * i + 1) / (s + 1)).mean())
        return loss
