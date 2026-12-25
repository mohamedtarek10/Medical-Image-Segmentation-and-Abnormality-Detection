import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from DataGenerator2D import augment
from Evaluation_matrices import SegLoss
from Models import AttentionUnet, Densenet, Unet, segmentation_model


@pytest.mark.parametrize("name", ["unet", "attention_unet"])
@pytest.mark.parametrize("nc", [1, 4])
def test_shapes_and_gradients(name, nc):
    net = segmentation_model({"name": name, "base": 4, "num_classes": nc})
    o = net(torch.randn(2, 1, 64, 64)); assert o.shape == (2, nc, 64, 64)
    o.sum().backward(); assert all(p.grad is not None for p in net.parameters())


def test_bad_size_rejected():
    with pytest.raises(ValueError): segmentation_model({"name": "unet", "base": 4})(torch.randn(1, 1, 50, 50))


def test_loss_limits():
    y = torch.randint(0, 4, (2, 16, 16)); good = torch.nn.functional.one_hot(y, 4).permute(0, 3, 1, 2) * 40.
    assert SegLoss()(good, y) < 0.01 < 1 < SegLoss()(-good, y)


def test_overfits_one_batch():
    torch.manual_seed(0); net = segmentation_model({"name": "unet", "base": 8, "depth": 3, "num_classes": 2})
    y = torch.zeros(2, 32, 32, dtype=torch.long); y[:, 8:24, 8:24] = 1; x = y[:, None].float() + .3 * torch.randn(2, 1, 32, 32)
    opt = torch.optim.AdamW(net.parameters(), 1e-2); f = SegLoss()
    for _ in range(40): opt.zero_grad(); l = f(net(x), y); l.backward(); opt.step()
    assert (net(x).argmax(1) == y).float().mean() > 0.98


def test_augment_keeps_mask_labels_and_alignment():
    m = np.zeros((64, 64), np.uint8); m[20:40, 10:30] = 1; m[20:40, 35:50] = 3
    img = np.where(m > 0, 200, 20).astype(np.uint8); i, k = augment(img, m, np.random.default_rng(1), {"photo": 0, "geom": 1})
    assert set(np.unique(k)) <= {0, 1, 3} and ((i > 110) == (k > 0)).mean() > 0.97


def test_fadlane_style_builders():
    for kind, name in ((Unet, "unet"), (AttentionUnet, "attention_unet")):
        assert list(kind(base=4).build_model().state_dict()) == list(segmentation_model({"name": name, "base": 4}).state_dict())
    assert Densenet(2, pretrained=False).build_model().fc.out_features == 2
