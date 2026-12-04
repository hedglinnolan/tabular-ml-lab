"""The evidence probe gives the same numbers on the same rows, every run.

The probe's wide-classification model (L1 logistic regression, liblinear)
had no `random_state`, so liblinear drew its coordinate order from NumPy's
global random state. The app reseeds that state on some pages and not
others, so the permuted baseline (and with it the probe's "signal" verdict)
could change between two runs on the same training rows.

The probe now takes the session's random seed (`random_seed`, default 42,
the seed the lockbox seals with) and hands it to every random draw and
every estimator.
"""
import ast
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml import coach_probe
from ml.coach_probe import run_probe

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _wide_near_collinear(seed=3, n=40, p=120):
    """p > n, blocks of near-copies: liblinear's coordinate order matters."""
    r = np.random.default_rng(seed)
    base = r.normal(size=(n, 10))
    X = np.hstack([base + 0.01 * r.normal(size=(n, 10)) for _ in range(p // 10)])
    y = (base[:, 0] + base[:, 1] + r.normal(scale=1.5, size=n) > 0).astype(int)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(p)]), pd.Series(y)


def _numbers(r):
    return (r.linear_score, r.permuted_score, r.permuted_spread, r.tree_score,
            r.half_data_score, r.n_rows_used, r.n_features_used)


def test_the_probe_does_not_read_numpys_global_random_state():
    X, y = _wide_near_collinear()
    results = []
    for global_seed in (1, 2, 12345):
        np.random.seed(global_seed)
        results.append(_numbers(run_probe(X, y, task_type="classification")))
    assert results[0] == results[1] == results[2], results


@pytest.mark.parametrize("task_type", ["regression", "classification"])
@pytest.mark.parametrize("wide", [False, True])
def test_every_probe_estimator_carries_the_seed(task_type, wide):
    model = coach_probe._linear_pipeline(task_type, wide=wide, seed=7).named_steps["model"]
    assert model.get_params()["random_state"] == 7
    tree = coach_probe._tree_estimator(task_type, seed=7)
    assert tree.get_params()["random_state"] == 7


def test_the_probe_uses_the_seed_it_is_given():
    X, y = _wide_near_collinear()
    a = _numbers(run_probe(X, y, task_type="classification", seed=7))
    b = _numbers(run_probe(X, y, task_type="classification", seed=7))
    c = _numbers(run_probe(X, y, task_type="classification", seed=42))
    d = _numbers(run_probe(X, y, task_type="classification"))
    assert a == b
    assert a != c, "a different session seed should draw different folds"
    assert c == d, "no seed means the app default, 42"


def test_the_preprocess_page_passes_the_session_seed():
    src = open(os.path.join(ROOT, "pages", "05_Preprocess.py"), encoding="utf-8").read()
    calls = [n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run_probe"]
    assert calls, "the Preprocess page no longer calls run_probe"
    for call in calls:
        seed_kw = [k for k in call.keywords if k.arg == "seed"]
        assert seed_kw, "run_probe is called without the session seed"
        assert "random_seed" in ast.unparse(seed_kw[0].value)
