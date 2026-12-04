"""How often does a feature unrelated to the outcome pass the stability-selection screen?

Runs `ml.feature_selection.stability_selection` (100 random halves, one fixed
penalty, 0.6 threshold) on simulated data: features i.i.d. N(0, 1), the first
three related to the outcome, the other p - 3 unrelated.

    numeric:     y = s * (0.5 x1 + 0.4 x2 + 0.3 x3 + e), e ~ N(0, 1), s = 1 (also 0.1, 10)
    two-class:   logit P(y = 1) = 0.8 x1 + 0.6 x2 + 0.4 x3
    three-class: multinomial, class scores (0, 0.8 x1 - 0.4 x3, 0.6 x2 + 0.4 x3)

For each setting it reports the share of unrelated features that pass 0.6
(mean over replicates), the share of data sets in which at least one passes,
and the share of related features that pass.

Result with 40 replicates per setting (Dec 2026, this commit's code):

    outcome      units  n    p   unrelated passing  >= 1 passes  related passing
    numeric      x1     100  10  100%               100%         100%
    numeric      x1     100  50  100%               100%         100%
    numeric      x1     400  10  100%               100%         100%
    numeric      x1     400  50  100%               100%         100%
    numeric      x0.1   100  10  19%                73%          97%
    numeric      x0.1   400  10  2%                 10%          100%
    numeric      x10    100  10  100%               100%         100%
    numeric      x10    400  10  100%               100%         100%
    two-class           100  10  100%               100%         100%
    two-class           100  50  28%                100%         88%
    two-class           400  10  96%                100%         100%
    two-class           400  50  91%                100%         100%
    three-class         100  10  100%               100%         100%
    three-class         100  50  82%                100%         98%
    three-class         400  10  100%               100%         100%
    three-class         400  50  100%               100%         100%

The penalty is alpha = 0.01 on the mean-loss scale for every outcome. With a
standardized feature, the lasso keeps a feature whose covariance with the
outcome exceeds alpha; for an unrelated feature that covariance has a standard
deviation of about sd(y) / sqrt(n / 2), far above 0.01 at these sample sizes,
so most unrelated features pass. The outcome is not standardized, which is why
the numeric rows depend on its units.

Run from the repository root (about three minutes on six cores):

    python scripts/stability_screen_noise_simulation.py 40 6
"""
from __future__ import annotations

import itertools
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(kind: str, n: int, p: int, rep: int, y_scale: float = 1.0) -> dict:
    sys.path.insert(0, ROOT)
    warnings.filterwarnings("ignore")
    from ml.feature_selection import stability_selection

    offset = {"numeric": 0, "two-class": 1, "three-class": 2}[kind]
    rng = np.random.RandomState(10_000 * rep + 7 * n + p + offset)
    X = rng.normal(size=(n, p))
    if kind == "numeric":
        y = y_scale * (0.5 * X[:, 0] + 0.4 * X[:, 1] + 0.3 * X[:, 2] + rng.normal(size=n))
        task = "regression"
    elif kind == "two-class":
        lp = 0.8 * X[:, 0] + 0.6 * X[:, 1] + 0.4 * X[:, 2]
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-lp))).astype(int)
        task = "classification"
    else:
        eta = np.column_stack([np.zeros(n), 0.8 * X[:, 0] - 0.4 * X[:, 2],
                               0.6 * X[:, 1] + 0.4 * X[:, 2]])
        P = np.exp(eta - eta.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        y = (rng.uniform(size=(n, 1)) > P.cumsum(1)).sum(1)
        task = "classification"
    names = [f"x{j}" for j in range(p)]
    freq = np.array([stability_selection(X, y, names, task_type=task).scores[f] for f in names])
    return dict(outcome=kind, units=y_scale, n=n, p=p, rep=rep,
                unrelated_passing=float(np.mean(freq[3:] >= 0.6)),
                any_unrelated=float(np.any(freq[3:] >= 0.6)),
                related_passing=float(np.mean(freq[:3] >= 0.6)))


def main(reps: int, n_jobs: int) -> None:
    import pandas as pd
    from joblib import Parallel, delayed

    jobs = [(k, n, p, r, 1.0) for k, n, p, r in itertools.product(
        ["numeric", "two-class", "three-class"], [100, 400], [10, 50], range(reps))]
    jobs += [("numeric", n, 10, r, s) for n in (100, 400) for r in range(reps) for s in (0.1, 10.0)]
    t0 = time.time()
    df = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(one)(*j) for j in jobs))
    summary = df.groupby(["outcome", "units", "n", "p"])[
        ["unrelated_passing", "any_unrelated", "related_passing"]].mean()
    print(summary.round(3).to_string())
    print(f"{len(jobs)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40,
         int(sys.argv[2]) if len(sys.argv) > 2 else 4)
