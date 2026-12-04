"""Train & Compare reads plainly: model names that can be read, no jargon, no repeats.

Three things a screenshot review found on the K7 results:

  - the model names in the validity matrix were the grid's index, which renders
    in the header's muted gray, so the one thing that says which row is which
    was the hardest to read;
  - the fold stability cell said "0.7× fold-size noise", which says nothing to
    a researcher who has not met the term;
  - the "first on unseen rows" line appeared twice, under the performance table
    and again at the top of the coach summary.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd

from ml import model_validity as mv

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _folds(n, k):
    return np.repeat(np.arange(k), n // k)


def test_fold_stability_is_said_in_plain_words():
    rng = np.random.default_rng(11)
    y = rng.normal(0, 1, 1000)
    pred = y + rng.normal(0, 1, 1000)
    for fid, noise in ((_folds(1000, 5), 1.0), (_folds(1000, 5), None)):
        p = pred if noise else y + rng.normal(0, 1, 1000) * np.where(fid == 2, 3.0, 1.0)
        check = mv.fold_stability(y, p, fid, mv._rmse, "RMSE")
        said = f"{check.cell} {check.reason}"
        assert "fold-size" not in said and "noise" not in said, said
        assert check.cell.endswith("× chance variation"), check.cell
        assert "random sets of rows the size of a fold" in check.reason, check.reason
        assert "varies from fold to fold" in check.reason


def test_the_validity_matrix_shows_model_names_as_dark_body_text():
    from utils.train_results_ui import MODEL_COLUMN, _matrix_styler
    text = pd.DataFrame({"Residual pattern": ["✓ no curve", "⚠ trend"]},
                        index=["Ridge Regression", "GLM (OLS)"])
    status = pd.DataFrame({"Residual pattern": [mv.PASS, mv.WARN]}, index=text.index)
    styler = _matrix_styler(text, status)
    shown = styler.data
    assert list(shown.columns)[0] == MODEL_COLUMN
    assert list(shown[MODEL_COLUMN]) == ["Ridge Regression", "GLM (OLS)"]
    styler._compute()
    model_styles = [v for (r, c), v in styler.ctx.items() if c == 0]
    assert len(model_styles) == 2
    assert all(("color", "#0f172a") in v for v in model_styles), styler.ctx


def test_the_validity_matrix_hides_its_index():
    src = (ROOT / "utils" / "train_results_ui.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "dataframe"
             and any(k.arg == "key" and getattr(k.value, "value", "") == "validity_matrix"
                     for k in n.keywords)]
    assert calls, "the validity matrix is no longer rendered with st.dataframe"
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert getattr(kw.get("hide_index"), "value", None) is True


def _summary():
    from ml.model_coach import compose_coach_summary
    rows = [{"model": "glm", "primary": 4.0, "sd": 0.1, "fold_values": None},
            {"model": "rf", "primary": 4.5, "sd": 0.1, "fold_values": None}]
    matrix = {"glm": {"pattern": {"status": mv.PASS}}, "rf": {"pattern": {"status": mv.PASS}}}
    return compose_coach_summary("regression", "5-fold cross-validation", rows, ["glm"],
                                 matrix, {"pattern": "Residual pattern"})


def test_the_coach_does_not_repeat_the_performance_line():
    from utils.train_results_ui import coach_items
    items = _summary()
    assert "best" in dict(items), "the performance section still needs the line"
    shown = coach_items(items)
    assert "best" not in dict(shown)
    assert not any("Best on unseen rows" in t for _, t in shown)


def test_the_trade_off_line_names_the_model_it_is_about():
    items = dict(_summary())
    assert items["tradeoff"].startswith("**GLM**, first on unseen rows, also has no"), items


def test_the_page_renders_the_coach_through_coach_items():
    src = (ROOT / "utils" / "train_results_ui.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "_render_coach")
    assert "coach_items(items)" in ast.unparse(fn)
