"""Attention U-Net (Oktay et al., 2018): additive gates re-weight skip features before concatenation."""
import torch
from torch import nn
from .unet import UNet


class AttentionGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        i = max(c // 2, 1)
        self.wx = nn.Sequential(nn.Conv2d(c, i, 1, bias=False), nn.BatchNorm2d(i))
        self.wg = nn.Sequential(nn.Conv2d(c, i, 1, bias=False), nn.BatchNorm2d(i))
        self.psi = nn.Sequential(nn.Conv2d(i, 1, 1), nn.Sigmoid())

    def forward(self, skip, g):
        return skip * self.psi(torch.relu(self.wx(skip) + self.wg(g)))


class AttentionUNet(UNet):
    def make_skips(self, ch):
        return nn.ModuleList([AttentionGate(ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])

    def gate(self, k, skip, up):
        return self.skip[k](skip, up)
