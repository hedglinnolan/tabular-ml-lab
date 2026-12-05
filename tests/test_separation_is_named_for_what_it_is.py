"""Complete and quasi-complete separation are told apart (Albert & Anderson, 1984).

Complete separation: some combination of predictors puts every event strictly
on one side and every non-event strictly on the other. Quasi-complete: the
outcomes can be split only with some rows of both outcomes on the dividing
boundary itself. In both the maximum-likelihood coefficients are infinite.

The validity check found separation with a linear program that maximizes a sum
of margins, then called it complete only if that one solution happened to put
every row strictly inside. The maximizing solution often leaves rows on the
boundary, so completely separated data were reported as quasi-complete. The
kind is now decided by a second, feasibility, problem: is there a direction
with every row's margin at least 1?
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _complete_cases():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(200, 2))
    yield x, (x[:, 0] > 0).astype(int)
    x1 = np.arange(1, 21, dtype=float).reshape(-1, 1)
    yield x1, (x1[:, 0] > 10.5).astype(int)
    rng = np.random.default_rng(3)
    x3 = rng.normal(size=(60, 3))
    yield x3, (x3 @ np.array([1.0, -0.5, 0.3]) > 0.2).astype(int)


def _quasi_complete_cases():
    # The textbook case: x = 3 holds one row of each outcome.
    yield np.array([1, 2, 3, 3, 4, 5], dtype=float).reshape(-1, 1), np.array([0, 0, 0, 1, 1, 1])
    # Two predictors; x0 splits the outcomes except at x0 = 0, where both occur.
    rng = np.random.default_rng(5)
    x0 = np.concatenate([rng.uniform(-3, -0.5, 30), [0.0, 0.0, 0.0, 0.0],
                         rng.uniform(0.5, 3, 30)])
    x1 = rng.normal(size=len(x0))
    y = np.concatenate([np.zeros(30), [0, 1, 0, 1], np.ones(30)]).astype(int)
    yield np.column_stack([x0, x1]), y


def test_completely_separated_data_are_called_complete():
    from ml import model_validity as mv
    for x, y in _complete_cases():
        chk = mv.separation(x, y)
        assert chk.status == mv.WARN
        assert chk.cell == "complete", chk.cell
        assert chk.plot["strict_rows"] == len(y)
        assert "strictly on its own side" in chk.reason


def test_quasi_completely_separated_data_are_called_quasi_complete():
    from ml import model_validity as mv
    for x, y in _quasi_complete_cases():
        chk = mv.separation(x, y)
        assert chk.status == mv.WARN
        assert chk.cell == "quasi-complete", chk.cell
        assert "on the dividing boundary" in chk.reason


def test_overlapping_outcomes_are_not_separated():
    from ml import model_validity as mv
    rng = np.random.default_rng(14)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] + rng.normal(0, 1, 200) > 0).astype(int)
    assert mv.separation(x, y).status == mv.PASS


def test_the_glm_names_the_kind_it_found():
    from models.glm import GLMWrapper
    x, y = next(_complete_cases())
    msg = " ".join(GLMWrapper(task_type="classification").fit(x, y)["fit_warnings"])
    assert "(complete separation)" in msg and "quasi" not in msg
    assert "do not exist" in msg
    x, y = next(_quasi_complete_cases())
    msg = " ".join(GLMWrapper(task_type="classification").fit(x, y)["fit_warnings"])
    assert "(quasi-complete separation)" in msg
    assert "complete or quasi-complete" not in msg
