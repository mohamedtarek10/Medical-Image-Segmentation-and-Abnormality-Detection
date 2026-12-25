"""ImageNet-pretrained DenseNet-121 for multilabel image-level classification, with Grad-CAM."""
import torch
from torch import nn


class Classifier(nn.Module):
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
