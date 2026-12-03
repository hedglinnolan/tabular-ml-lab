"""A Welch's ANOVA with no p-value is not reported as "not significant".

Welch's ANOVA weights each group by n / s², so a group with one value or no
spread leaves it undefined and `k_sample_location_test` returns NaN. The
Hypothesis Testing page printed its verdict as `p < alpha`, and `nan < alpha`
is False, so it would have said "not statistically significant" about a test
that produced no number. Both ways: a real p still gets its verdict.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from streamlit.testing.v1 import AppTest
from tests.integration.conftest import build_test_dataframe, inject_data_state


def _run_with(p):
    from ml.stats_tests import K_SAMPLE_ANOVA
    at = AppTest.from_file("pages/09_Hypothesis_Testing.py", default_timeout=60)
    inject_data_state(at, build_test_dataframe())
    at.session_state["test_type_selection"] = "Multi-group comparison (numeric variable, multiple groups)"
    at.session_state["hypothesis_test_results"] = {
        "test_type": "multi_group", "numeric_var": "age", "group_var": "smoking",
        "groups": ["never", "former", "current"],
        "group_means": {"never": 50.0, "former": 51.0, "current": 52.0},
        "stat": float("nan") if p != p else 4.2, "p": p,
        "test_name": (f"{K_SAMPLE_ANOVA} (undefined: a group has fewer than two "
                      f"values or no spread)") if p != p else K_SAMPLE_ANOVA,
        "parametric": True, "parametric_default": True,
        "assumption_basis": "fixture", "assumption_overridden": False,
    }
    at.run()
    if at.exception:
        pytest.fail("; ".join(str(e.value)[:300] for e in at.exception))
    return at


def _text(at):
    return "\n".join(str(e.value) for kind in ("info", "warning")
                     for e in getattr(at, kind))


def test_no_p_value_means_no_verdict():
    text = _text(_run_with(float("nan")))
    assert "no statistic or p-value was computed" in text
    assert "statistically significant" not in text


def test_a_real_p_value_still_gets_its_verdict():
    text = _text(_run_with(0.01))
    assert "statistically significant" in text
    assert "no statistic or p-value was computed" not in text
