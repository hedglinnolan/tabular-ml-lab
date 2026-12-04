"""Does stability selection keep its error bound? A simulation.

Runs `ml.feature_selection.stability_selection` at its defaults (cutoff 0.75,
PFER 1, 100 random halves) on simulated data with features i.i.d. N(0, 1):

    null:    no feature is related to the outcome;
    signal:  the first three are, the rest are not.

    numeric:     y = 0.5 x1 + 0.4 x2 + 0.3 x3 + e, e ~ N(0, 1)   (null: y = e)
    two-class:   logit P(y = 1) = 0.8 x1 + 0.6 x2 + 0.4 x3          (null: 0)
    three-class: multinomial, class scores (0, 0.8 x1 - 0.4 x3, 0.6 x2 + 0.4 x3)

For each setting it reports the mean number of stable features unrelated to
the outcome (V) beside the Meinshausen-Bühlmann bound q^2 / ((2 cutoff - 1) p)
the run states, the share of data sets with at least one, and the share of
the related features found. The bound is on the expected value of V, so the
mean over data sets is what is compared with it.

Run from the repository root:

    python scripts/stability_selection_error_simulation.py 40 6
"""
from __future__ import annotations

import itertools
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def simulate(kind: str, scenario: str, n: int, p: int, rep: int):
    """One data set: (X, y, task_type, number of related features)."""
    offset = {"numeric": 0, "two-class": 1, "three-class": 2}[kind] + (3 if scenario == "null" else 0)
    rng = np.random.RandomState(100_003 * rep + 11 * n + p + 1000 * offset)
    X = rng.normal(size=(n, p))
    s = 0.0 if scenario == "null" else 1.0
    if kind == "numeric":
        y = s * (0.5 * X[:, 0] + 0.4 * X[:, 1] + 0.3 * X[:, 2]) + rng.normal(size=n)
        task = "regression"
    elif kind == "two-class":
        lp = s * (0.8 * X[:, 0] + 0.6 * X[:, 1] + 0.4 * X[:, 2])
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-lp))).astype(int)
        task = "classification"
    else:
        eta = s * np.column_stack([np.zeros(n), 0.8 * X[:, 0] - 0.4 * X[:, 2],
                                   0.6 * X[:, 1] + 0.4 * X[:, 2]])
        P = np.exp(eta - eta.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        y = (rng.uniform(size=(n, 1)) > P.cumsum(1)).sum(1)
        task = "classification"
    return X, y, task, (0 if scenario == "null" else 3)


def one(kind: str, scenario: str, n: int, p: int, rep: int) -> dict:
    sys.path.insert(0, ROOT)
    warnings.filterwarnings("ignore")
    from ml.feature_selection import stability_selection

    X, y, task, n_related = simulate(kind, scenario, n, p, rep)
    names = [f"x{j}" for j in range(p)]
    t0 = time.time()
    res = stability_selection(X, y, names, task_type=task)
    stable = {int(f[1:]) for f in res.selected_features}
    return dict(outcome=kind, scenario=scenario, n=n, p=p, rep=rep,
                q=res.details["q"], bound=res.details["pfer_bound"],
                V=len([j for j in stable if j >= n_related]),
                related_found=(len([j for j in stable if j < n_related]) / n_related
                               if n_related else np.nan),
                secs=time.time() - t0)


def main(reps: int, n_jobs: int) -> None:
    import pandas as pd
    from joblib import Parallel, delayed

    jobs = list(itertools.product(["numeric", "two-class", "three-class"], ["null", "signal"],
                                  [100, 400], [10, 50], range(reps)))
    t0 = time.time()
    df = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(one)(*j) for j in jobs))
    g = df.groupby(["outcome", "scenario", "n", "p"])
    summary = g.agg(q=("q", "first"), bound=("bound", "first"), mean_V=("V", "mean"),
                    se_V=("V", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                    any_V=("V", lambda v: float(np.mean(v > 0))),
                    related_found=("related_found", "mean"), secs=("secs", "mean"))
    print(summary.round(3).to_string())
    print(f"{len(jobs)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40,
         int(sys.argv[2]) if len(sys.argv) > 2 else 4)
