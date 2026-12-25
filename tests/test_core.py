import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Evaluation_matrices as M; import Traditional_segmentation as T
from Annotations import assert_patient_disjoint, rle_decode
from Preprocessing import scale_box


def test_metrics_known_values():
    p = np.zeros((4, 4), int); g = p.copy(); p[0, :2] = 1; g[0, 1:3] = 1
    s = M.seg_scores(p, g)
    assert s["dice"] == 0.5 and s["iou"] == pytest.approx(1 / 3) and s["precision"] == s["recall"] == 0.5
    assert s["specificity"] == pytest.approx(13 / 14)


def test_metrics_reject_broadcast():
    with pytest.raises(ValueError): M.seg_scores(np.ones((4, 4, 1)), np.ones((4, 4, 3)))


def test_empty_masks():
    z = np.zeros((3, 3)); assert M.seg_scores(z, z)["dice"] == 1 and M.seg_scores(z, np.ones((3, 3)))["dice"] == 0


def test_boxes_and_ctr():
    l = np.zeros((100, 100), bool); h = l.copy(); l[10:90, 10:90] = 1; h[50:80, 30:70] = 1
    assert M.mask_box(h) == (30, 50, 40, 30) and M.cardiothoracic_ratio(l, h) == 0.5
    assert np.isnan(M.cardiothoracic_ratio(l, h * 0))
    assert M.box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3) and M.box_iou((0, 0, 1, 1), (5, 5, 1, 1)) == 0
    assert scale_box((100, 200, 50, 60)) == (50, 100, 25, 30)


def test_rle_roundtrip():
    m = np.zeros((5, 7), np.uint8); m[1, 2:5] = 1; m[3, 0:7] = 1
    assert (rle_decode("9 3 21 7", (5, 7)) == m).all()


def bimodal(a=100, b=150, s=10):
    rng = np.random.default_rng(0)
    x = np.where(np.arange(128 * 128).reshape(128, 128) % 128 < 50, a, b) + rng.normal(0, s, (128, 128))
    return np.clip(x, 0, 255).astype(np.uint8)


def test_otsu_matches_lecture_and_opencv():
    import cv2
    img = bimodal(); t = T.otsu_threshold(img)
    assert abs(t - 124) <= 3                                 # lecture slide 28: means 100/150 -> T = 124
    assert abs(t - cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0]) <= 1


def test_kmeans_reproduces_lecture_example():
    X = np.array([[6.8, 12.6], [.8, 9.8], [1.2, 11.6], [2.8, 9.6], [3.8, 9.9], [4.4, 6.5], [4.8, 1.1], [6, 19.9], [6.2, 18.5], [7.6, 17.4],
                  [7.8, 12.2], [6.6, 7.7], [8.2, 4.5], [8.4, 6.9], [9, 3.4], [9.6, 11.1]])
    c = np.array([X[4], X[10], X[8]])                        # slide 41 initial centroids
    lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
    new = np.array([X[lab == j].mean(0) for j in range(3)])  # slide 43
    assert np.allclose(new, [[4.6, 7.1], [8.2, 10.7], [6.6, 18.6]], atol=0.1)
    _, centres, sse = T.kmeans(X, 3, restarts=20)
    assert sse <= ((X - new[lab]) ** 2).sum()


def test_weighted_histogram_kmeans_equals_pixel_kmeans():
    img = bimodal()
    h = np.bincount(img.ravel(), minlength=256)
    a = T.kmeans(np.arange(256.), 2, weights=h)[1]; b = T.kmeans(img.ravel().astype(float), 2)[1]
    assert np.allclose(np.sort(a.ravel()), np.sort(b.ravel()), atol=0.1)


def test_mean_shift_modes():
    lab, m = T.mean_shift_modes(bimodal(), 15)
    big = [x for x in m if 80 < x < 170]
    assert len(big) == 2 and abs(big[0] - 100) < 4 and abs(big[1] - 150) < 4


@pytest.mark.parametrize("method", list(T.METHODS))
def test_methods_find_synthetic_lungs(method):
    import cv2
    img = np.full((256, 256), 180, np.uint8); gt = np.zeros((256, 256), np.uint8)
    for x in (80, 176): cv2.ellipse(gt, (x, 128), (30, 70), 0, 0, 360, 1, -1)
    img[gt > 0] = 60; img[:, :12] = 5                        # dark air at the border must be dropped
    img = np.clip(img + np.random.default_rng(0).normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    p = {"T": 120, "k": 2, "n_dark": 1, "h": 25., "sigma": 1.}
    if method in ("kmeans", "hierarchical"): p.update(k=3, n_dark=2)
    if method == "meanshift": p["n_dark"] = 2
    assert M.seg_scores(T.segment_lungs(img, method, p), gt)["dice"] > 0.93


def test_body_region_drops_border_air_only():
    img = np.full((100, 100), 150, np.uint8); img[:, :10] = 0; img[40:60, 40:60] = 0
    b = T.body_region(img, 15); assert not b[:, :10].any() and b[:, 10:].all()


def test_patient_leak_detected():
    assert_patient_disjoint(pd.DataFrame({"patient": [1, 1, 2], "split": ["a", "a", "b"]}))
    with pytest.raises(ValueError): assert_patient_disjoint(pd.DataFrame({"patient": [1, 1], "split": ["a", "b"]}))


def test_real_manifest_is_disjoint():
    f = Path(__file__).parents[1] / "data/processed/manifest.csv"
    if not f.exists(): pytest.skip("no manifest")
    d = pd.read_csv(f); assert_patient_disjoint(d); assert not d.image.duplicated().any()
