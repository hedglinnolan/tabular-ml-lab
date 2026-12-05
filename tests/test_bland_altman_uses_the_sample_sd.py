"""Bland-Altman limits of agreement use the sample SD of the differences.

Expected values from base R 4.6.0, as Bland & Altman (1986) and
BlandAltmanLeh compute them:

    d <- a - b; mean(d) + c(-1.96, 1.96) * sd(d)

np.std divides by n, which drew the limits about 6.5% too narrow at n = 8.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

A = np.array([10.2, 11.5, 9.8, 12.1, 10.9, 11.0, 9.5, 12.4])
B = np.array([10.0, 11.9, 9.1, 12.0, 11.3, 10.4, 9.9, 12.0])
R_MEAN = 0.0999999999999999
R_SD = 0.456696210375594
R_LOA = (-0.795124572336164, 0.995124572336164)
TOL = 1e-12


def test_bland_altman_stats_match_r():
    from ml.eval import analyze_bland_altman

    s = analyze_bland_altman(A, B)
    assert s["mean_diff"] == pytest.approx(R_MEAN, abs=TOL)
    assert s["std_diff"] == pytest.approx(R_SD, abs=TOL)
    assert s["loa_low"] == pytest.approx(R_LOA[0], abs=TOL)
    assert s["loa_high"] == pytest.approx(R_LOA[1], abs=TOL)
    assert s["n_outside_loa"] == 0


def test_bland_altman_plot_draws_the_same_limits():
    from visualizations import plot_bland_altman

    fig = plot_bland_altman(A, B)
    ys = sorted(float(shape.y0) for shape in fig.layout.shapes)
    assert ys == pytest.approx([R_LOA[0], R_MEAN, R_LOA[1]], abs=TOL)


def test_bland_altman_plot_ignores_missing_pairs_like_the_stats():
    from ml.eval import analyze_bland_altman
    from visualizations import plot_bland_altman

    a = np.append(A, np.nan)
    b = np.append(B, 3.0)
    fig = plot_bland_altman(a, b)
    ys = sorted(float(shape.y0) for shape in fig.layout.shapes)
    s = analyze_bland_altman(a, b)
    assert ys == pytest.approx([s["loa_low"], s["mean_diff"], s["loa_high"]], abs=TOL)
    assert ys == pytest.approx([R_LOA[0], R_MEAN, R_LOA[1]], abs=TOL)
