"""Heart-size detection on synthetic masks."""
import numpy as np
import pandas as pd
import pytest
import Heart_size as H


def mask(heart=40):
    """100 x 200 px: chest from column 20 to 179, heart `heart` px wide in the middle, lungs beside it."""
    m = np.zeros((100, 200), np.uint8); m[10:90, 20:180] = 1; m[10:90, 100:180] = 2; a = 100 - heart // 2
    m[10:90, 95:105] = 0; m[50:80, a:a + heart] = 3; return m


def test_ratio_is_heart_width_over_chest_width():
    assert H.heart_ratio(mask(40)) == 40 / 160 and H.heart_ratio(mask(96)) == 96 / 160


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_missing_organ_is_not_measured(missing):
    m = mask(); m[m == missing] = 0; assert np.isnan(H.heart_ratio(m))


def test_gap_between_lungs_estimates_the_same_ratio():
    m = mask(60); lungs = np.isin(m, (1, 2)); g = H.row_gaps(lungs)
    assert H.gap_ratio(g, 160, (.4, .8)) == H.heart_ratio(m) and H.gap_ratio(g, 160, (0, .3)) == 10 / 160


def test_one_lung_or_none_is_not_measured():
    m = mask(); assert np.isnan(H.gap_ratio(H.row_gaps(m == 1), 80, (.4, .8))) and np.isnan(H.gap_ratio(H.row_gaps(m > 9), 1, (.4, .8)))


def test_cutoff_comes_from_validation_only_and_counts_are_right():
    y = [0, 0, 1, 1]
    def rows(split, s): return [dict(image=f"{split}{v}{i}", patient=f"{split}{v}{i}", split=split, view=v, cardiomegaly=c, ratio=r, ratio_reference=r) for v in ("PA", "AP") for i, (c, r) in enumerate(zip(y, s))]
    r = H.summarise(pd.DataFrame(rows("val", [.40, .45, .55, .60]) + rows("test", [.40, .58, .50, np.nan])))["PA"]
    q = r["test"]["chosen_cutoff"]; assert q["cutoff"] == .55 and r["validation"]["auc"] == 1
    assert (q["tp"], q["fp"], q["fn"], q["tn"]) == (0, 1, 2, 1)          # the unmeasured image is a missed case
