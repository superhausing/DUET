"""Smoke test: DUET recovers a well-separated 3-view Gaussian mixture.  Run: python -m pytest tests"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from duet import DUET, metrics


def make(n=600, k=4, seed=0):
    rng = np.random.default_rng(seed); y = rng.integers(0, k, n)
    views = [rng.normal(0, 3, (k, d))[y] + rng.normal(0, 1, (n, d)) for d in (8, 12, 20)]
    return views, y


def test_duet_recovers_mixture():
    views, y = make()
    model = DUET(seeds=2, budgets=(1, 2))
    labels = model.fit_predict(views, 4)
    assert labels.shape == y.shape
    assert metrics(y, labels)[0] > 0.9
    assert abs(sum(model.info["weights"]) - 1) < 1e-6
