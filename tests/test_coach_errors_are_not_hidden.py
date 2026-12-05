"""A coach error is shown on the page and logged with its traceback.

The Preprocess page caught every Model Coach exception and logged it at
debug level. A NameError in the imbalanced-classification branch therefore
emptied the coach's picks and the model preselection, and the page looked
like a coach with nothing to recommend. The same silent pattern sat around
the Train page's coach calls (fit verdicts per model, the neural-network
recommendation, post-training coaching, the performance spread summary).

Each of those handlers now calls `utils.coaching_ui.report_coach_failure`:
a short `st.warning` that says what could not be computed, plus
`logger.exception`.
"""
import ast
import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.join(os.path.dirname(__file__), "..")

# Coach calls whose result the page shows the user.
COACH_CALLS = {
    "select_top_picks",                # Preprocess: picks, skips, headline, preselection
    "generate_preprocessing_insights", # Preprocess: model-scoped preprocessing advice
    "model_viability",                 # Train: fit verdict under each model card
    "recommend_nn_config",             # Train: recommended NN configuration card
    "run_post_training_diagnostics",   # Train: post-training coaching
    "_get_model_info",                 # Train: spread summary, simplest competitive model
}


def _called_names(nodes):
    names = set()
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                f = sub.func
                names.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
            elif isinstance(sub, ast.ImportFrom):
                names.update(a.asname or a.name for a in sub.names)
                names.update(a.name for a in sub.names)
    return names


def _coach_try_blocks(page):
    path = os.path.join(ROOT, *page.split("/")) if "/" in page else os.path.join(ROOT, "pages", page)
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            hit = _called_names(node.body) & COACH_CALLS
            if hit:
                yield node, hit


# utils/train_results_ui.py builds Train & Compare's results (the test-stage
# coach runs there since the Train page redesign).
@pytest.mark.parametrize("page", ["05_Preprocess.py", "06_Train_and_Compare.py",
                                  "utils/train_results_ui.py"])
def test_every_coach_handler_on_the_page_reports_the_failure(page):
    blocks = list(_coach_try_blocks(page))
    assert blocks, f"no coach calls found on {page}"
    silent = []
    for node, hit in blocks:
        for handler in node.handlers:
            if "report_coach_failure" not in _called_names([handler]):
                silent.append((node.lineno, sorted(hit)))
    assert not silent, f"{page}: coach errors still swallowed at {silent}"


def test_report_coach_failure_warns_and_logs_the_traceback(monkeypatch, caplog):
    from utils import coaching_ui

    shown = []
    monkeypatch.setattr(coaching_ui.st, "warning", lambda msg, *a, **k: shown.append(msg))
    caplog.set_level(logging.ERROR)
    try:
        _undefined_module.advice()  # noqa: F821 - the NameError the picks hit
    except Exception:
        coaching_ui.report_coach_failure("The Model Coach's recommendations could not be computed.")
    assert shown and "could not be computed" in shown[0]
    records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert records, "the failure must be logged at error level, not debug"
    assert records[-1].exc_info and records[-1].exc_info[0] is NameError


def _preprocess_app():
    from streamlit.testing.v1 import AppTest

    from tests.integration.conftest import build_test_dataframe, inject_data_state

    at = AppTest.from_file("pages/05_Preprocess.py", default_timeout=60)
    inject_data_state(at, build_test_dataframe())
    return at


def _warnings(at):
    return [str(w.value) for w in at.warning]


def test_a_coach_error_on_preprocess_is_shown_and_logged(monkeypatch, caplog):
    import ml.model_coach

    def broken(*a, **k):
        raise NameError("name '_imbalance' is not defined")

    monkeypatch.setattr(ml.model_coach, "select_top_picks", broken)
    caplog.set_level(logging.ERROR)
    at = _preprocess_app()
    at.run()
    assert any("Model Coach's recommendations could not be computed" in w
               for w in _warnings(at)), _warnings(at)
    assert any(r.exc_info and r.exc_info[0] is NameError for r in caplog.records)


def test_a_preprocessing_advice_error_is_shown(monkeypatch):
    import ml.model_coach

    def broken(*a, **k):
        raise KeyError("severity")

    monkeypatch.setattr(ml.model_coach, "generate_preprocessing_insights", broken)
    at = _preprocess_app()
    at.session_state["trained_models"] = {"ridge": None}
    at.run()
    assert any("preprocessing advice for the selected models could not be computed" in w
               for w in _warnings(at)), _warnings(at)


def test_a_viability_error_on_train_is_shown(monkeypatch):
    import ml.model_coach
    from streamlit.testing.v1 import AppTest

    from tests.integration.conftest import (build_test_dataframe, inject_data_state,
                                            inject_trained_state)

    def broken(*a, **k):
        raise ValueError("bad profile")

    monkeypatch.setattr(ml.model_coach, "model_viability", broken)
    from ml.pipeline import build_preprocessing_pipeline

    df = build_test_dataframe()
    at = AppTest.from_file("pages/06_Train_and_Compare.py", default_timeout=60)
    inject_data_state(at, df)
    inject_trained_state(at, df)
    numeric = [c for c in df.columns if c != "glucose" and df[c].dtype in ("float64", "int64")]
    categorical = [c for c in df.columns if c != "glucose" and df[c].dtype == "object"]
    at.session_state["preprocessing_pipelines_by_model"] = {"ridge": build_preprocessing_pipeline(
        numeric_features=numeric, categorical_features=categorical,
        numeric_imputation="median", numeric_scaling="standard")}
    at.session_state["preprocessing_config_by_model"] = {
        "ridge": {"numeric_scaling": "standard", "numeric_imputation": "median"}}
    at.run()
    assert any("how well each model suits this data could not be computed" in w
               for w in _warnings(at)), _warnings(at)
