"""Parameter selection for the classical methods. Uses VALIDATION images only.

Lecture strategy  : sweep K / T / bandwidth, inspect SSE and validation performance (slides 48-50, 60).
Added comparison  : grid, random, Bayesian (TPE) and evolutionary (genetic, NSGA-II sampler) search, equal budgets.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from Evaluation_matrices import seg_scores
from Traditional_segmentation import segment_lungs

COMMON = {"air": ("int", 0, 40), "sigma": ("float", 0.0, 4.0), "clahe": ("float", 0.0, 4.0), "open_r": ("int", 0, 8), "close_r": ("int", 0, 12)}
SPACES = {
    "fixed_threshold": {"T": ("int", 40, 200)},
    "otsu": {"offset": ("int", -40, 40)},
    "kmeans": {"k": ("int", 2, 8), "n_dark": ("int", 1, 4)},
    "meanshift": {"h": ("float", 6.0, 50.0), "n_dark": ("int", 1, 3)},
    "hierarchical": {"k": ("int", 2, 8), "n_dark": ("int", 1, 4)},
}
DEFAULTS = {"fixed_threshold": {"T": 127}, "otsu": {"offset": 0}, "kmeans": {"k": 3, "n_dark": 1},
            "meanshift": {"h": 20.0, "n_dark": 1}, "hierarchical": {"k": 3, "n_dark": 1}}
DEFAULT_COMMON = {"air": 15, "sigma": 1.0, "clahe": 0.0, "open_r": 3, "close_r": 5}


def space(method):
    return {**SPACES[method], **COMMON}


def _one(a):
    img, gt, method, params = a
    return seg_scores(segment_lungs(img, method, params), gt)["dice"]


class Objective:
    """Mean validation Dice, evaluated in parallel and memoised."""
    def __init__(self, images, masks, method, pool=None):
        self.data, self.method, self.pool, self.cache = list(zip(images, masks)), method, pool, {}

    def __call__(self, params):
        key = tuple(sorted((k, round(v, 4)) for k, v in params.items()))
        if key not in self.cache:
            jobs = [(i, m, self.method, params) for i, m in self.data]
            r = self.pool.map(_one, jobs, chunksize=max(1, len(jobs) // 16)) if self.pool else map(_one, jobs)
            self.cache[key] = float(np.mean(list(r)))
        return self.cache[key]


def optimise(obj, method, sampler="tpe", budget=60, seed=42):
    """Returns best params, best score, and the best-so-far history."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sp = space(method)
    if sampler == "grid":
        # coarsest grid that fits the budget: the budget is spread over ALL dimensions
        lv = max(2, int(np.floor(budget ** (1 / len(sp)))))
        g = {k: sorted({(int(round(v)) if t == "int" else float(v)) for v in np.linspace(a, b, lv + 2)[1:-1]}) for k, (t, a, b) in sp.items()}
        smp = optuna.samplers.GridSampler(g, seed=seed)
        budget = min(budget, int(np.prod([len(v) for v in g.values()])))
    else:
        smp = {"random": lambda: optuna.samplers.RandomSampler(seed=seed),
               "tpe": lambda: optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=15),
               "evolutionary": lambda: optuna.samplers.NSGAIISampler(population_size=12, seed=seed)}[sampler]()
    st = optuna.create_study(direction="maximize", sampler=smp)
    if sampler != "grid": st.enqueue_trial({**DEFAULTS[method], **DEFAULT_COMMON})

    def f(t):
        p = {k: (t.suggest_int(k, a, b) if ty == "int" else t.suggest_float(k, a, b)) for k, (ty, a, b) in sp.items()}
        return obj(p)
    st.optimize(f, n_trials=budget)
    hist = np.maximum.accumulate([t.value for t in st.trials]).tolist()
    return st.best_params, st.best_value, hist, st


def importance(study):
    import optuna
    return {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
