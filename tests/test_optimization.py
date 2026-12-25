import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("optuna")
from src import parameter_optimization as O


@pytest.mark.parametrize("sampler", ["grid", "random", "tpe", "evolutionary"])
def test_samplers_run_within_budget(sampler):
    rng = np.random.default_rng(0); I, G = [], []
    for _ in range(2):
        g = np.zeros((256, 256), np.uint8)
        for x in (80, 176): cv2.ellipse(g, (x, 128), (30, 70), 0, 0, 360, 1, -1)
        I.append(np.clip(np.where(g, 90, 170) + rng.normal(0, 8, g.shape), 0, 255).astype(np.uint8)); G.append(g)
    f = O.Objective(I, G, "otsu"); p, v, h, st = O.optimise(f, "otsu", sampler, 16)
    assert set(p) == set(O.space("otsu")) and len(h) <= 16 and h == sorted(h) and v == h[-1] and f(p) == pytest.approx(v)
    if sampler == "tpe": assert set(O.importance(st)) == set(p)
