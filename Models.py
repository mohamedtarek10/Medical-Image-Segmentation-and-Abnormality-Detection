"""One segmentation network, used the FadLane way:
    unet = Unet()                  # plain U-Net
    unet = Unet(attention=True)    # the same network with attention gates on the skip connections
    model = unet.build_model()

Ported from FadLane `Models.Unet` (Keras) to PyTorch. Attention gates follow Oktay et al., 2018.
Kept from FadLane : 5 levels, two 3x3 convs per level, max-pool down, 2x2 transposed-conv up, concat skips, He init.
Changed           : grayscale input, logits for C classes instead of one sigmoid, BatchNorm, configurable width.
"""
import torch
from torch import nn


class Unet:
    def __init__(self, IMG_CHANNELS=1, NUM_CLASSES=4, base=32, depth=5, norm=True, attention=False):
        self.IMG_CHANNELS = IMG_CHANNELS
        self.NUM_CLASSES = NUM_CLASSES
        self.base, self.depth, self.norm, self.attention = base, depth, norm, attention

    def build_model(self):
        return UnetModule(self.IMG_CHANNELS, self.NUM_CLASSES, self.base, self.depth, self.norm, self.attention)


class ConvBlock(nn.Sequential):
    def __init__(self, i, o, norm=True):
        layers = []
        for a, b in ((i, o), (o, o)):
            layers.append(nn.Conv2d(a, b, 3, padding=1, bias=not norm))
            if norm: layers.append(nn.BatchNorm2d(b))
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class AttentionGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        i = max(c // 2, 1)
        self.wx = nn.Sequential(nn.Conv2d(c, i, 1, bias=False), nn.BatchNorm2d(i))
        self.wg = nn.Sequential(nn.Conv2d(c, i, 1, bias=False), nn.BatchNorm2d(i))
        self.psi = nn.Sequential(nn.Conv2d(i, 1, 1), nn.Sigmoid())

    def forward(self, skip, g):
        return skip * self.psi(torch.relu(self.wx(skip) + self.wg(g)))


class UnetModule(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=32, depth=5, norm=True, attention=False):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.factor = 2 ** (depth - 1)
        self.enc = nn.ModuleList([ConvBlock(a, b, norm) for a, b in zip([in_channels] + ch[:-1], ch)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)])
        self.skip = nn.ModuleList([AttentionGate(ch[i - 1]) for i in range(depth - 1, 0, -1)]) if attention else None
        self.dec = nn.ModuleList([ConvBlock(2 * ch[i - 1], ch[i - 1], norm) for i in range(depth - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], num_classes, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        if x.shape[-1] % self.factor or x.shape[-2] % self.factor:
            raise ValueError(f"input size must be a multiple of {self.factor}, got {tuple(x.shape)}")
        feats = []
        for k, e in enumerate(self.enc):
            x = e(x if k == 0 else self.pool(x)); feats.append(x)
        feats.pop()
        for k, (u, d) in enumerate(zip(self.up, self.dec)):
            x = u(x)
            s = feats.pop()
            if self.skip is not None: s = self.skip[k](s, x)      # the attention switch
            x = d(torch.cat([s, x], 1))
        return self.head(x)
