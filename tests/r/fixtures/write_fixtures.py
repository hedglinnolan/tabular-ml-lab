"""Write the CSV fixtures the R reference scripts read.

Most reference scripts build their data from literal vectors or from a
deterministic formula that R and Python evaluate identically. These fixtures
exist where the data come from NumPy's random number generator, which R cannot
reproduce, or where the app's own resampling draws have to be shared:

    bca_sample.csv              y_true, y_pred: RandomState(2026), n = 600
    bca_replicates.csv          the 1,000 bootstrap RMSE replicates drawn the way
                                ml/bootstrap.py draws them (RandomState(42))
    calibration_binary.csv      y, p: RandomState(404), n = 300
    calibration_continuous.csv  obs, pred: RandomState(405), n = 200
    glm_logistic.csv            x1, x2, x3, y: RandomState(1101), n = 400
    stability_subsamples.csv    the 100 half-subsamples (0-based row numbers)
                                ml/feature_selection.py stability_selection
                                draws with random_state = 42 on 60 rows

Each array is generated exactly as the pytest file that pins it generates it,
and tests/test_r_fixtures_are_what_their_generator_writes.py checks that the
committed CSVs still equal what this script produces. Every float is written
with repr(), the shortest decimal string that reads back as the same double.

Run from the repository root:

    python tests/r/fixtures/write_fixtures.py
"""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def bca_sample():
    rng = np.random.RandomState(2026)
    n = 600
    y_true = rng.normal(50.0, 10.0, n)
    y_pred = y_true + (rng.exponential(5.0, n) - 5.0)
    return y_true, y_pred


def bca_replicates(y_true, y_pred, n_resamples=1000, seed=42):
    """RMSE on each resample, in the order ml.bootstrap.bootstrap_metric draws them."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    t = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        t[i] = float(np.sqrt(np.mean((y_true[idx] - y_pred[idx]) ** 2)))
    return t


def calibration_binary():
    rng = np.random.RandomState(404)
    n = 300
    lp = rng.normal(-0.5, 1.2, n)
    p = 1 / (1 + np.exp(-lp))
    true_lp = 0.3 + 0.7 * lp
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-true_lp))).astype(int)
    return y, p


def calibration_continuous():
    rng = np.random.RandomState(405)
    pred = rng.normal(100, 15, 200)
    obs = 8 + 0.9 * pred + rng.normal(0, 10, 200)
    return obs, pred


def glm_logistic():
    rng = np.random.RandomState(1101)
    n = 400
    X = rng.normal(size=(n, 3))
    lp = -0.4 + 1.1 * X[:, 0] - 0.7 * X[:, 1] + 0.2 * X[:, 2]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-lp))).astype(int)
    return X, y


def stability_subsamples(n_rows=60, n_subsamples=100, sample_fraction=0.5, seed=42):
    """The row draws of ml.feature_selection.stability_selection, in its order.

    Each iteration draws the subsample and then one integer for the estimator's
    random_state, so the second draw has to be made here too.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n_subsamples):
        rows.append(rng.choice(n_rows, size=int(n_rows * sample_fraction), replace=False))
        rng.randint(10000)
    return np.array(rows)


def _fmt(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def csv_text(header, columns) -> str:
    lines = [",".join(header)]
    for row in zip(*columns):
        lines.append(",".join(_fmt(v) for v in row))
    return "\n".join(lines) + "\n"


def fixtures() -> dict:
    """{file name: CSV text}."""
    y_true, y_pred = bca_sample()
    y_bin, p_bin = calibration_binary()
    obs, pred = calibration_continuous()
    X, y_glm = glm_logistic()
    sub = stability_subsamples()
    return {
        "bca_sample.csv": csv_text(["y_true", "y_pred"], [y_true, y_pred]),
        "bca_replicates.csv": csv_text(["t"], [bca_replicates(y_true, y_pred)]),
        "calibration_binary.csv": csv_text(["y", "p"], [y_bin, p_bin]),
        "calibration_continuous.csv": csv_text(["obs", "pred"], [obs, pred]),
        "glm_logistic.csv": csv_text(["x1", "x2", "x3", "y"],
                                     [X[:, 0], X[:, 1], X[:, 2], y_glm]),
        "stability_subsamples.csv": csv_text([f"s{j + 1}" for j in range(sub.shape[1])],
                                             [sub[:, j] for j in range(sub.shape[1])]),
    }


def main() -> None:
    for name, text in fixtures().items():
        with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print("wrote", name)


if __name__ == "__main__":
    main()
