"""All networks in one file, used the FadLane way:
    unet = Unet()
    model = unet.build_model()

Unet          : U-Net for lungs and heart, ported from FadLane `Models.Unet` (Keras) to PyTorch.
AttentionUnet : the same network with attention gates on the skip connections (Oktay et al., 2018).
Densenet      : ImageNet-pretrained DenseNet-121 for image-level cardiomegaly and effusion labels.

Kept from FadLane : 5 levels, two 3x3 convs per level, max-pool down, 2x2 transposed-conv up, concat skips, He init.
Changed           : grayscale input, logits for C classes instead of one sigmoid, BatchNorm, configurable width.
"""
import torch
from torch import nn


# ---------------------------------------------------------------- builders
class Unet:
    def __init__(self, IMG_CHANNELS=1, NUM_CLASSES=4, base=32, depth=5, norm=True):
        self.IMG_CHANNELS = IMG_CHANNELS
        self.NUM_CLASSES = NUM_CLASSES
        self.base, self.depth, self.norm = base, depth, norm

    def build_model(self):
        return UnetModule(self.IMG_CHANNELS, self.NUM_CLASSES, self.base, self.depth, self.norm)


class AttentionUnet(Unet):
    def build_model(self):
        return AttentionUnetModule(self.IMG_CHANNELS, self.NUM_CLASSES, self.base, self.depth, self.norm)


class Densenet:
    def __init__(self, NUM_CLASSES=2, pretrained=True):
        self.NUM_CLASSES, self.pretrained = NUM_CLASSES, pretrained

    def build_model(self):
        return DensenetModule(self.NUM_CLASSES, self.pretrained)


def segmentation_model(cfg):
    """Build from the `model` entry of configs/experiments.yaml."""
    kind = {"unet": Unet, "attention_unet": AttentionUnet}[cfg["name"]]
    return kind(cfg.get("in_channels", 1), cfg.get("num_classes", 4), cfg.get("base", 32), cfg.get("depth", 5), cfg.get("norm", True)).build_model()


# ---------------------------------------------------------------- U-Net
class ConvBlock(nn.Sequential):
    def __init__(self, i, o, norm=True):
        layers = []
        for a, b in ((i, o), (o, o)):
            layers.append(nn.Conv2d(a, b, 3, padding=1, bias=not norm))
            if norm: layers.append(nn.BatchNorm2d(b))
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class UnetModule(nn.Module):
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


# ---------------------------------------------------------------- Attention U-Net
class AttentionGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        i = max(c // 2, 1)
        self.wx = nn.Sequential(nn.Conv2d(c, i, 1, bias=False), nn.BatchNorm2d(i))
        self.wg = nn.Sequential(nn.Conv2d(c, i, 1, bias=False), nn.BatchNorm2d(i))
        self.psi = nn.Sequential(nn.Conv2d(i, 1, 1), nn.Sigmoid())

    def forward(self, skip, g):
        return skip * self.psi(torch.relu(self.wx(skip) + self.wg(g)))


class AttentionUnetModule(UnetModule):
    def make_skips(self, ch):
        return nn.ModuleList([AttentionGate(ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])

    def gate(self, k, skip, up):
        return self.skip[k](skip, up)


# ---------------------------------------------------------------- DenseNet-121 classifier
class DensenetModule(nn.Module):
    def __init__(self, n_out=2, pretrained=True):
        super().__init__()
        from torchvision.models import DenseNet121_Weights, densenet121
        m = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.fc = m.features, nn.Linear(1024, n_out)

    def forward(self, x, return_maps=False):
        f = torch.relu(self.features(x.expand(-1, 3, -1, -1)))
        o = self.fc(f.mean((2, 3)))
        return (o, f) if return_maps else o

    @torch.no_grad()
    def cam(self, x):
        """With global average pooling + one linear layer, Grad-CAM equals class activation mapping (up to a constant)."""
        o, f = self(x, True)
        c = torch.relu(torch.einsum("kc,bchw->bkhw", self.fc.weight, f))
        c = nn.functional.interpolate(c.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return o.sigmoid(), c / c.amax((2, 3), keepdim=True).clamp(min=1e-6)
