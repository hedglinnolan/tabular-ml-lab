"""Cook's distance is R's cooks.distance(lm(...)).

D_i = e_i^2 / (p * s^2) * h_i / (1 - h_i)^2 with s^2 = SSE / (n - p) and p the
number of coefficients (Cook 1977). Values printed by base R 4.6.0:

    fit <- lm(y ~ x1 + x2); cooks.distance(fit); hatvalues(fit)

Dividing by SSE / n instead inflated every value by n / (n - p), 4/3 here.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

X1 = [1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1, 9.4, 10.2, 11.5, 15.0]
X2 = [3.3, 1.9, 4.4, 2.8, 5.1, 3.7, 6.2, 4.0, 5.5, 7.1, 6.6, 2.0]
Y = [5.1, 6.0, 8.2, 9.1, 11.3, 11.9, 15.2, 14.8, 17.9, 20.4, 21.7, 35.0]
R_COOKS = [0.21135457446544992, 0.03901696149815820, 0.08724482228579206,
           0.08884729721951072, 0.03505726001451009, 0.03419914066158108,
           0.00242728655235317, 0.06765578644629425, 0.01866928111046758,
           0.04897932713768780, 0.04488434594175025, 12.28445443363086476]
R_MAX_LEVERAGE = 0.810210941495722


def _run():
    from ml.eda_actions import influence_diagnostics

    df = pd.DataFrame({"x1": X1, "x2": X2, "y": Y})
    signals = SimpleNamespace(task_type_final="regression", numeric_cols=["x1", "x2", "y"])
    return influence_diagnostics(df, "y", ["x1", "x2"], signals, {})


def test_every_cooks_distance_matches_r():
    out = _run()
    cook_fig = next(fig for kind, fig in out["figures"] if "Cook" in fig.layout.title.text)
    np.testing.assert_allclose(np.asarray(cook_fig.data[0].y, dtype=float), R_COOKS, rtol=1e-9)


def test_max_cooks_and_leverage_match_r():
    out = _run()
    assert out["stats"]["max_cooks"] == pytest.approx(max(R_COOKS), rel=1e-9)
    assert out["stats"]["max_leverage"] == pytest.approx(R_MAX_LEVERAGE, rel=1e-9)
    assert out["stats"]["n_high_cooks"] == 1
