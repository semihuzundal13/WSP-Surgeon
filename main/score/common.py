"""Formulas shared by H1 and H2. Only numpy, so they can be tested without a model: python score/common.py"""
import itertools
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
N_BOOT, SEED = 10000, 0


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(obj, path):
    """Write to a temporary file first, so that a crash never leaves a half-written result."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def subsets(players):
    return [frozenset(c) for k in range(len(players) + 1) for c in itertools.combinations(players, k)]


def shapley_per_item(values, players):
    """Exact Shapley values, item by item.

    values: {frozenset of players: array of outcomes, one per test item}, for every subset.
    Returns {player: array}. The mean of each array is that player's Shapley value, and the values of all
    players add up to value(all) - value(none).
    """
    n = len(players)
    out = {}
    for p in players:
        phi = 0.0
        for s in subsets([q for q in players if q != p]):
            w = math.factorial(len(s)) * math.factorial(n - len(s) - 1) / math.factorial(n)
            phi = phi + w * (np.asarray(values[s | {p}], float) - np.asarray(values[s], float))
        out[p] = phi
    return out


def mean_ci(x, n_boot=N_BOOT, seed=SEED):
    """Mean with a 95% percentile bootstrap interval over items."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = [x[rng.integers(0, len(x), (min(500, n_boot - i), len(x)))].mean(1) for i in range(0, n_boot, 500)]
    lo, hi = np.percentile(np.concatenate(boots), [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x))}


def n_eff(effects):
    """Participation number 1 / sum(p_i^2) with p_i = |e_i| / sum|e|: 1 = one part does everything, N = all equal."""
    e = np.abs(np.asarray(effects, float))
    return float(e.sum() ** 2 / (e ** 2).sum()) if e.any() else float("nan")


def gini(effects):
    """Gini coefficient of |effects|: 0 = all equal, close to 1 = one part does everything."""
    e = np.sort(np.abs(np.asarray(effects, float)))
    n = len(e)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(e) / (n * e.sum())) if e.any() else float("nan")


def weighted_kappa(a, b, k=3):
    """Cohen's kappa with linear weights for two lists of labels 0..k-1."""
    m = np.zeros((k, k))
    for i, j in zip(a, b):
        m[i, j] += 1
    m /= m.sum()
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    expected = (w * np.outer(m.sum(1), m.sum(0))).sum()
    return float(1 - (w * m).sum() / expected) if expected else float("nan")


def self_test():
    # glove game: L is worth 2/3, each R 1/6
    P = ["L", "R1", "R2"]
    v = {s: np.array([float("L" in s and len(s) > 1)]) for s in subsets(P)}
    phi = shapley_per_item(v, P)
    assert np.allclose([phi[p][0] for p in P], [2 / 3, 1 / 6, 1 / 6])
    # efficiency: random game with 4 players, 7 items
    rng = np.random.default_rng(1)
    P = list("abcd")
    v = {s: rng.random(7) for s in subsets(P)}
    assert np.allclose(sum(shapley_per_item(v, P).values()), v[frozenset(P)] - v[frozenset()])
    assert abs(n_eff([0, 0, 5]) - 1) < 1e-12 and abs(n_eff([2, -2, 2, 2]) - 4) < 1e-12
    assert abs(gini([1, 1, 1, 1])) < 1e-12 and abs(gini([0, 0, 0, 1]) - 0.75) < 1e-12
    assert weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    ci = mean_ci(rng.normal(1, 1, 400), 2000)
    assert ci["lo"] < 1 < ci["hi"]
    print("common.py: all formula tests passed")


if __name__ == "__main__":
    self_test()
