"""Graph cut on tiny images, where the best answer can be found by trying everything, and on a made-up chest."""
import itertools
import cv2
import numpy as np
import pytest
pytest.importorskip("maxflow")
import Graph_cut as G


def test_two_labels_give_the_lowest_possible_cost():
    r = np.random.default_rng(0)
    for _ in range(15):
        U, W = r.random((2, 3, 4)) * 2, G.links(r.integers(0, 255, (3, 4))); f = G.graph_cut(U, W, .8)
        assert G.cost(U, W, .8, f) == pytest.approx(min(G.cost(U, W, .8, np.array(c).reshape(3, 4)) for c in itertools.product((0, 1), repeat=12)))


def test_four_labels_are_close_to_the_lowest_cost_and_never_worse_than_no_smoothing():
    r = np.random.default_rng(1)
    for _ in range(5):
        U, W = r.random((4, 2, 3)) * 2, G.links(r.integers(0, 255, (2, 3))); e = G.cost(U, W, .5, G.graph_cut(U, W, .5))
        best = min(G.cost(U, W, .5, np.array(c).reshape(2, 3)) for c in itertools.product(range(4), repeat=6)); assert best - 1e-9 <= e <= 1.1 * best and e <= G.cost(U, W, .5, U.argmin(0)) + 1e-9


def test_links_are_weak_across_an_edge():
    x = np.zeros((4, 6), np.uint8); x[:, 3:] = 200; w = G.links(x)[0]; assert w[0, 2] < .1 < w[0, 0] and w[0, 5] == 0


def chest(dx=0, heart=34):
    m = np.zeros((256, 256), np.uint8)
    for k, x in ((1, 80), (2, 176)): cv2.ellipse(m, (x + dx, 128), (34, 75), 0, 0, 360, k, -1)
    cv2.ellipse(m, (133 + dx, 160), (heart, 34), 0, 0, 360, 3, -1); return m


def test_finds_lungs_and_heart_together_in_a_shifted_chest():
    shape = G.average_shape([chest(d) for d in range(-12, 13, 3)]); m = chest(8); x = np.clip(np.where(np.isin(m, (1, 2)), 70, 180) + np.random.default_rng(0).normal(0, 8, m.shape), 0, 255).astype(np.uint8)
    f = G.segment(x, shape, dict(weight=2., smooth=50., move=.3)); assert f.shape == (256, 256) and set(np.unique(f)) == {0, 1, 2, 3} and min(G.dice2(f, m)) > .85


def test_average_shape_lands_on_the_new_lung_box():
    m = chest(); s = G.average_shape([m]); b = s["box"] + [10, 20, -15, 5]; assert np.abs(G.lung_box(G.place(s["aligned"], s["box"], b).argmax(0)) - b).max() <= 1.5
