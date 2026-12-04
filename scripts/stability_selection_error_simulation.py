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

Result with 40 data sets per setting (Dec 2026, this commit's code). V is the
number of stable features unrelated to the outcome; "found" is the share of
the three related features in the stable set.

    outcome      data    n    p   q  bound  mean V  (se)    V >= 1  found
    numeric      null    100  10  2  0.8    0.025   (0.025) 2.5%
    numeric      null    100  50  5  1.0    0.100   (0.048) 10%
    numeric      null    400  10  2  0.8    0.250   (0.069) 25%
    numeric      null    400  50  5  1.0    0.125   (0.053) 12.5%
    numeric      signal  100  10  2  0.8    0       (0)     0%      40%
    numeric      signal  100  50  5  1.0    0       (0)     0%      50%
    numeric      signal  400  10  2  0.8    0       (0)     0%      60%
    numeric      signal  400  50  5  1.0    0.050   (0.035) 5%      99%
    two-class    null    100  10  2  0.8    0.050   (0.035) 5%
    two-class    null    100  50  5  1.0    0.150   (0.057) 15%
    two-class    null    400  10  2  0.8    0.100   (0.048) 10%
    two-class    null    400  50  5  1.0    0.125   (0.053) 12.5%
    two-class    signal  100  10  2  0.8    0       (0)     0%      24%
    two-class    signal  100  50  5  1.0    0       (0)     0%      22.5%
    two-class    signal  400  10  2  0.8    0       (0)     0%      58%
    two-class    signal  400  50  5  1.0    0       (0)     0%      77.5%
    three-class  null    100  10  2  0.8    0.025   (0.025) 2.5%
    three-class  null    100  50  5  1.0    0.025   (0.025) 2.5%
    three-class  null    400  10  2  0.8    0.075   (0.042) 7.5%
    three-class  null    400  50  5  1.0    0.100   (0.048) 10%
    three-class  signal  100  10  2  0.8    0       (0)     0%      20%
    three-class  signal  100  50  5  1.0    0.025   (0.025) 2.5%    17.5%
    three-class  signal  400  10  2  0.8    0       (0)     0%      43%
    three-class  signal  400  50  5  1.0    0       (0)     0%      97%

In every setting the mean V is below the stated bound. With q = 2 and a cutoff
of 0.75, at most two features can be stable (the selection frequencies sum to
at most q), so the p = 10 rows cannot find all three related features.

Run from the repository root (about 15 minutes on six cores):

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
