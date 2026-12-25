"""U-Net in PyTorch, ported from FadLane `Models.Unet` (Keras).

Kept from FadLane : 5 levels, two 3x3 convs per level, max-pool down, 2x2 transposed-conv up, concat skips, He init.
Changed           : grayscale input, logits for C classes instead of one sigmoid, BatchNorm, configurable width.
"""
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, i, o, norm=True):
        layers = []
        for a, b in ((i, o), (o, o)):
            layers.append(nn.Conv2d(a, b, 3, padding=1, bias=not norm))
            if norm: layers.append(nn.BatchNorm2d(b))
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=32, depth=5, norm=True):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.factor = 2 ** (depth - 1)
        self.enc = nn.ModuleList([ConvBlock(a, b, norm) for a, b in zip([in_channels] + ch[:-1], ch)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)])
        self.skip = self.make_skips(ch)
        self.dec = nn.ModuleList([ConvBlock(2 * ch[i - 1], ch[i - 1], norm) for i in range(depth - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], num_classes, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def make_skips(self, ch):
        return None

    def gate(self, k, skip, up):
        return skip

    def forward(self, x):
        if x.shape[-1] % self.factor or x.shape[-2] % self.factor:
            raise ValueError(f"input size must be a multiple of {self.factor}, got {tuple(x.shape)}")
        feats = []
        for k, e in enumerate(self.enc):
            x = e(x if k == 0 else self.pool(x)); feats.append(x)
        feats.pop()
        for k, (u, d) in enumerate(zip(self.up, self.dec)):
            x = u(x)
            x = d(torch.cat([self.gate(k, feats.pop(), x), x], 1))
        return self.head(x)


def build_model(cfg):
    from .attention_unet import AttentionUNet
    kind = {"unet": UNet, "attention_unet": AttentionUNet}[cfg["name"]]
    return kind(cfg.get("in_channels", 1), cfg.get("num_classes", 4), cfg.get("base", 32), cfg.get("depth", 5), cfg.get("norm", True))
