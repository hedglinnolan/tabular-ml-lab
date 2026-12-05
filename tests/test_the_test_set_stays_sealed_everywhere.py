"""The test set stays sealed on Explainability and Sensitivity Analysis (decision D14).

The held-out test set opens only for the models the researcher marks for the
paper, and nothing is chosen on it. Explainability used to compute permutation
importance, SHAP and partial dependence on the test rows for any model, feature
dropout scored the test rows, and the seed sweep pooled the test rows back in
and trained on them.

Now every model is analyzed on the development rows (validation, else
training, labeled as optimistic), the seed sweep re-splits only the development
rows, and the test rows are read only through `utils.paper_marks`, which
refuses any model whose test set has not been opened. Every result names the
rows it used.

The page-level checks put a tripwire where the test partition lives: a count
may be read from it, nothing else. A page that computes on it for an unmarked
model trips the wire.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGES = ROOT / "pages"
PAGE_07 = str(PAGES / "07_Explainability.py")
PAGE_08 = str(PAGES / "08_Sensitivity_Analysis.py")


# ── the tripwire ─────────────────────────────────────────────────────────────

_TOUCHED: list = []


class _Sealed:
    """Stands in for a sealed test partition: its size may be read, nothing else."""

    def __init__(self, n: int, columns=()):
        object.__setattr__(self, "_n", int(n))
        object.__setattr__(self, "columns", pd.Index(list(columns)))

    def __len__(self):
        return self._n

    @property
    def shape(self):
        return (self._n, len(self.columns)) if len(self.columns) else (self._n,)

    def _hit(self, what):
        _TOUCHED.append(what)
        raise AssertionError(f"a sealed test row was read ({what})")

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        self._hit(name)

    def __array__(self, *args, **kwargs):
        self._hit("__array__")

    def __iter__(self):
        self._hit("__iter__")

    def __getitem__(self, key):
        self._hit("__getitem__")


@pytest.fixture
def tripwire(monkeypatch):
    """Clears the record, and records every read of the test rows by label too."""
    _TOUCHED.clear()
    import utils.session_state as ss
    real = ss.get_split_rows

    def watched(part="test", df=None):
        if part == "test":
            _TOUCHED.append("get_split_rows('test')")
        return real(part, df=df)

    monkeypatch.setattr(ss, "get_split_rows", watched)
    yield _TOUCHED
    _TOUCHED.clear()


# ── headless session ─────────────────────────────────────────────────────────

@pytest.fixture
def session():
    import streamlit as st
    st.session_state.clear()
    yield st.session_state
    st.session_state.clear()


def _frames(n_train=60, n_val=20, n_test=20):
    rng = np.random.default_rng(0)
    n = n_train + n_val + n_test
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = X["a"] * 2 + rng.normal(size=n)
    s = [slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n)]
    return [X.iloc[i] for i in s], [y.iloc[i].to_numpy() for i in s]


# ── the guard ────────────────────────────────────────────────────────────────

def test_the_test_rows_are_refused_for_a_model_whose_test_set_is_sealed(session):
    from utils.paper_marks import SealedTestSetError, is_open_for, opened_test_rows
    (X_tr, X_va, X_te), (y_tr, y_va, y_te) = _frames()
    session.update({"X_test": X_te, "y_test": y_te,
                    "model_results": {"rf": {"metrics": {}},
                                      "glm": {"metrics": {"RMSE": 1.0},
                                              "test_opened": {"at": "now"}}}})
    assert not is_open_for("rf") and is_open_for("glm")
    with pytest.raises(SealedTestSetError):
        opened_test_rows("rf")
    X, y, y_orig = opened_test_rows("glm")
    assert X is X_te and y is y_te and y_orig is None


def test_the_development_rows_are_the_validation_rows_when_there_are_some(session):
    from utils.analysis_rows import VAL, development_rows
    (X_tr, X_va, X_te), (y_tr, y_va, y_te) = _frames()
    session.update({"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
                    "X_test": _Sealed(len(X_te)), "y_test": _Sealed(len(y_te))})
    rows = development_rows()
    assert rows.part == VAL and rows.X is X_va and rows.n == 20
    assert rows.caption() == "Computed on the 20 validation rows."
    assert rows.record() == {"part": "val", "n": 20}


def test_without_a_validation_set_the_training_rows_are_used_and_called_optimistic(session):
    from utils.analysis_rows import TRAIN, development_rows
    (X_tr, _, _), (y_tr, _, _) = _frames()
    session.update({"X_train": X_tr, "y_train": y_tr, "X_val": None, "y_val": None})
    rows = development_rows()
    assert rows.part == TRAIN and rows.optimistic
    assert rows.caption().startswith("Computed on the 60 training rows.")
    assert "optimistic" in rows.caption()


def test_the_seed_sweep_pool_holds_no_test_row(session, tripwire):
    from utils.analysis_rows import development_pool
    (X_tr, X_va, X_te), (y_tr, y_va, y_te) = _frames()
    session.update({"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
                    "X_test": _Sealed(len(X_te)), "y_test": _Sealed(len(y_te))})
    X, y, n_train, n_val = development_pool()
    assert (len(X), len(y), n_train, n_val) == (80, 80, 60, 20)
    assert tripwire == []


# ── no page reads the test partition except through the guard ───────────────

_READS = [
    re.compile(r"session_state\s*(?:\.get\(\s*|\[\s*)['\"](X_test|y_test|y_test_original)['\"]"),
    re.compile(r"session_state\.(X_test|y_test|y_test_original)\b"),
    re.compile(r"get_split_rows\(\s*['\"]test['\"]"),
]


def _direct_reads(text: str):
    """Reads of the test partition that are neither a count nor an assignment."""
    out = []
    for rx in _READS:
        for m in rx.finditer(text):
            before = text[max(0, m.start() - 12):m.start()]
            after = text[m.end():m.end() + 40]
            if re.search(r"len\(\s*(st\.)?$", before):
                continue                                    # a count
            if re.match(r"\s*\]\s*=[^=]", after) or re.match(r"\s*=[^=]", after):
                continue                                    # written, not read
            out.append(m.group(0))
    return out


def test_no_page_reads_the_test_rows_except_through_the_guard():
    """The rule for every page, so a new analysis cannot open the test set by accident.

    After training, a page reaches the test rows only through
    `utils.paper_marks.opened_test_rows` / `opened_test_frame` (or
    `utils.analysis_rows.opened_rows`), which refuse any model whose test set
    has not been opened. Counting the rows is allowed; reading them is not.
    """
    offenders = {}
    for page in sorted(PAGES.glob("*.py")):
        found = _direct_reads(page.read_text(encoding="utf-8"))
        if found:
            offenders[page.name] = found
    assert offenders == {}, (
        f"these pages read the test partition directly, so nothing stops them computing "
        f"on it for a model whose test set is sealed: {offenders}")


def test_explainability_and_sensitivity_reach_the_test_rows_only_through_the_guard():
    for path in (PAGE_07, PAGE_08):
        text = Path(path).read_text(encoding="utf-8")
        assert "opened_rows(" in text or "opened_test_rows(" in text
        assert "development_rows()" in text
    assert "record_lockbox_open" not in Path(PAGE_08).read_text(encoding="utf-8"), (
        "the seed sweep re-splits the development rows only, so it opens nothing")


# ── Explainability, driven ───────────────────────────────────────────────────

def _put(at, values):
    for k, v in values.items():
        at.session_state[k] = v


def _clf_study(n=240, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": rng.normal(50, 12, n), "bmi": rng.normal(27, 4, n),
                       "gender": rng.choice(["male", "female"], n)})
    df["condition"] = (df["age"] + (df["gender"] == "female") * 9
                       + rng.normal(0, 4, n) > 55).astype(int)
    return df


def _explain_app(df, *, open_for=(), sealed=True):
    """Page 07 after training two models. `open_for` names the opened ones."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from streamlit.testing.v1 import AppTest
    from ml.pipeline import get_feature_names_after_transform
    from tests.integration.conftest import inject_data_state

    feat = ["age", "bmi", "gender"]
    X, y = df[feat], df["condition"].to_numpy()
    X_tr, X_va, X_te = X.iloc[:150], X.iloc[150:195], X.iloc[195:]
    y_tr, y_va, y_te = y[:150], y[150:195], y[195:]

    def prep():
        return Pipeline([("ct", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]),
             ["age", "bmi"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["gender"])]))])

    at = AppTest.from_file(PAGE_07, default_timeout=240)
    inject_data_state(at, df, target_col="condition", task_type="classification")
    models, pipes, results, names = {}, {}, {}, {}
    for key, est in (("logreg", LogisticRegression(max_iter=500)),
                     ("rf", RandomForestClassifier(n_estimators=25, random_state=0))):
        p = prep()
        est.fit(p.fit_transform(X_tr), y_tr)
        models[key], pipes[key] = est, p
        names[key] = get_feature_names_after_transform(p, feat)
        r = {"metrics": {}, "y_val": y_va, "y_val_pred": est.predict(p.transform(X_va))}
        if key in open_for:
            r.update({"metrics": {"Accuracy": 0.8}, "test_opened": {"at": "2026-12-04T10:00:00"},
                      "y_test": y_te, "y_test_pred": est.predict(p.transform(X_te))})
        results[key] = r
    _put(at, {
        "X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
        "X_test": _Sealed(len(X_te), feat) if sealed else X_te,
        "y_test": _Sealed(len(y_te)) if sealed else y_te,
        "train_row_labels": list(X_tr.index), "val_row_labels": list(X_va.index),
        "test_row_labels": list(X_te.index),
        "feature_names": feat, "selected_features": feat,
        "trained_models": models, "fitted_estimators": dict(models),
        "fitted_preprocessing_pipelines": pipes, "feature_names_by_model": names,
        "model_results": results,
    })
    return at


def _run_explain(at, *, on_test=None):
    at.run()
    at.checkbox(key="run_pdp").set_value(True)
    at.run()
    if on_test is not None:
        at.checkbox(key="explain_on_test").set_value(on_test)
        at.run()
    [b for b in at.button if "Run Selected" in str(b.label)][0].click().run()
    return at


def test_explainability_never_reads_the_test_rows_for_unmarked_models(tripwire):
    at = _run_explain(_explain_app(_clf_study()))
    assert not at.exception, at.exception
    assert tripwire == [], f"the page read the sealed test rows: {tripwire}"
    perm, shap_, pdp = (at.session_state[k] for k in
                        ("permutation_importance", "shap_results", "pdp_results"))
    assert set(perm) == {"logreg", "rf"} and set(shap_) == {"logreg", "rf"} and pdp
    for rec in list(perm.values()) + list(shap_.values()) + list(pdp.values()):
        assert rec["rows"] == {"part": "val", "n": 45}
        assert "test" not in rec
    captions = " ".join(c.value for c in at.caption)
    assert "Computed on the 45 validation rows." in captions
    assert "The test set stays sealed here." in captions


def test_explainability_logs_the_rows_it_used(tripwire):
    at = _run_explain(_explain_app(_clf_study()))
    entry = [e for e in at.session_state["methodology_log"]
             if e.get("step") == "Explainability"][-1]
    assert entry["details"]["rows"] == {"part": "val", "n": 45}
    assert entry["details"]["test_rows_models_by_analysis"] == {}


def test_a_marked_model_with_its_test_set_open_may_also_be_explained_on_it():
    at = _run_explain(_explain_app(_clf_study(), open_for=("logreg",), sealed=False),
                      on_test=True)
    assert not at.exception, at.exception
    perm = at.session_state["permutation_importance"]
    shap_ = at.session_state["shap_results"]
    assert perm["logreg"]["rows"] == {"part": "val", "n": 45}
    assert perm["logreg"]["test"]["rows"] == {"part": "test", "n": 45}
    assert shap_["logreg"]["test"]["rows"] == {"part": "test", "n": 45}
    assert "test" not in perm["rf"] and "test" not in shap_["rf"], (
        "the model whose test set is sealed was explained on it")
    entry = [e for e in at.session_state["methodology_log"]
             if e.get("step") == "Explainability"][-1]
    assert entry["details"]["test_rows_models_by_analysis"]["permutation_importance"] == ["logreg"]


def test_the_test_set_option_is_offered_only_for_opened_models(tripwire):
    at = _explain_app(_clf_study())
    at.run()
    assert not [c for c in at.checkbox if c.key == "explain_on_test"]
    at2 = _explain_app(_clf_study(), open_for=("logreg",), sealed=False)
    at2.run()
    box = [c for c in at2.checkbox if c.key == "explain_on_test"]
    assert box and "LOGREG" in box[0].label and "RF" not in box[0].label


# ── Sensitivity Analysis, driven ─────────────────────────────────────────────

def _sensitivity_app(df, *, sealed=True):
    from sklearn.linear_model import Ridge
    from streamlit.testing.v1 import AppTest
    from ml.pipeline import build_preprocessing_pipeline
    from tests.integration.conftest import inject_data_state

    feat = ["age", "bmi", "cholesterol", "blood_pressure", "exercise_hours"]
    d = df.dropna(subset=["glucose"]).copy()
    d[feat] = d[feat].fillna(d[feat].median())
    X, y = d[feat], d["glucose"].to_numpy()
    X_tr, X_va, X_te = X.iloc[:140], X.iloc[140:170], X.iloc[170:]
    y_tr, y_va, y_te = y[:140], y[140:170], y[170:]
    pipe = build_preprocessing_pipeline(numeric_features=feat, categorical_features=[],
                                        numeric_imputation="median", numeric_scaling="standard")
    model = Ridge(alpha=1.0).fit(pipe.fit_transform(X_tr), y_tr)

    at = AppTest.from_file(PAGE_08, default_timeout=240)
    inject_data_state(at, df)
    _put(at, {
        "X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
        "X_test": _Sealed(len(X_te), feat) if sealed else X_te,
        "y_test": _Sealed(len(y_te)) if sealed else y_te,
        "feature_names": feat, "selected_features": feat,
        "trained_models": {"ridge": model}, "fitted_estimators": {"ridge": model},
        "fitted_preprocessing_pipelines": {"ridge": pipe},
        "model_results": {"ridge": {"metrics": {}}},
    })
    return at, len(X_va), len(X_tr) + len(X_va)


def test_the_seed_sweep_never_trains_on_or_scores_the_test_rows(tripwire):
    from tests.integration.conftest import build_test_dataframe
    at, n_val, n_dev = _sensitivity_app(build_test_dataframe())
    at.run()
    at.slider[0].set_value(3)
    at.run()
    at.button(key="run_seed").click().run()
    assert not at.exception, at.exception
    assert tripwire == [], f"the seed sweep read the sealed test rows: {tripwire}"
    assert at.session_state["sensitivity_seed_results"] is not None
    entry = [e for e in at.session_state["methodology_log"]
             if "seed" in str(e.get("action", "")).lower()][-1]["details"]
    assert entry["rows"] == "development" and entry["pooled_sealed_test_rows"] is False
    assert entry["n_development_rows"] == n_dev and entry["n_validation_rows"] == n_val
    assert entry["n_held_out_per_seed"] == n_val
    captions = " ".join(c.value for c in at.caption)
    assert f"re-split the {n_dev:,} development rows" in captions
    assert "The sealed test rows were never trained on or scored." in captions


def test_feature_dropout_scores_the_validation_rows_and_says_so(tripwire):
    from tests.integration.conftest import build_test_dataframe
    at, n_val, _ = _sensitivity_app(build_test_dataframe())
    at.run()
    at.button(key="run_dropout").click().run()
    assert not at.exception, at.exception
    assert tripwire == [], f"feature dropout read the sealed test rows: {tripwire}"
    df_drop = at.session_state["sensitivity_dropout_results"]
    assert df_drop["impact"].notna().all()
    assert "impact_test" not in df_drop.columns
    entry = [e for e in at.session_state["methodology_log"]
             if "dropout" in str(e.get("action", "")).lower()][-1]["details"]
    assert entry["rows"] == {"part": "val", "n": n_val} and entry["test_rows"] is None
    captions = " ".join(c.value for c in at.caption)
    assert f"Baseline and every refit scored on the {n_val} validation rows." in captions


def test_feature_dropout_baseline_is_the_validation_rmse():
    """The number on screen is the RMSE of the trained model on the validation rows."""
    from tests.integration.conftest import build_test_dataframe
    at, _, _ = _sensitivity_app(build_test_dataframe(), sealed=False)
    at.run()
    at.button(key="run_dropout").click().run()
    model = at.session_state["trained_models"]["ridge"]
    pipe = at.session_state["fitted_preprocessing_pipelines"]["ridge"]
    X_va, y_va = at.session_state["X_val"], at.session_state["y_val"]
    rmse = float(np.sqrt(np.mean((model.predict(pipe.transform(X_va)) - y_va) ** 2)))
    assert at.session_state["sensitivity_dropout_baseline"] == pytest.approx(rmse)


# ── the Theory Reference describes the rows the pages use ────────────────────

def test_the_theory_reference_names_the_rows_explainability_and_sensitivity_use():
    from tests.test_the_theory_reference_says_what_the_code_does import _chapter
    ev = _chapter("render_evaluation")
    se = _chapter("render_sensitivity")
    assert "This app uses the held-out test set, with accuracy" not in ev
    assert "This app uses the validation rows, with accuracy for classifiers" in ev
    assert "SHAP explains a random sample of the validation rows" in ev
    assert "This app uses the validation rows, up to 2,000 of them." in ev
    assert "on the held-out test rows" not in ev
    assert "It pools the training, validation and test rows" not in se
    assert "It pools the development rows (training and validation)" in se
    assert "The sealed test rows are not in the pool" in se
    assert "and the held-out test set is scored" not in se


# ── the Methods section names the rows ───────────────────────────────────────

def _methods(monkeypatch, log, **kw):
    import ml.publication as pub
    monkeypatch.setattr(pub, "generate_methods_from_log", lambda: log)
    return pub.generate_methods_section(
        data_config={"feature_cols": ["a"], "target_col": "y"},
        preprocessing_config={}, model_configs={"rf": {}}, split_config={},
        n_total=1000, n_train=600, n_val=150, n_test=250,
        feature_names=["a"], target_name="y", task_type="regression",
        metrics_used=["RMSE"], selected_model_results={"rf": {"metrics": {"RMSE": 1.0}}},
        **kw)


def test_the_methods_sentence_names_the_validation_rows(monkeypatch):
    text = _methods(monkeypatch, {"Explainability": [{"details": {
        "models": ["rf"],
        "models_by_analysis": {"shap": ["rf"], "permutation_importance": ["rf"]},
        "shap_n_eval_rows": [100], "rows": {"part": "val", "n": 150},
        "test_rows_models_by_analysis": {}}}]},
        explainability_methods=["shap", "permutation_importance"])
    assert "using a random sample of 100 of the 150 validation observations" in text
    # Models are named by their display names, not their session keys.
    assert "for Random Forest using the 150 validation observations." in text
    assert "test observations" not in text


def test_the_methods_sentence_names_the_test_rows_only_for_opened_models(monkeypatch):
    text = _methods(monkeypatch, {"Explainability": [{"details": {
        "models": ["rf", "glm"],
        "models_by_analysis": {"permutation_importance": ["rf", "glm"]},
        "rows": {"part": "val", "n": 150},
        "test_rows_models_by_analysis": {"permutation_importance": ["glm"]},
        "n_test_rows": 250}}]},
        explainability_methods=["permutation_importance"])
    assert "using the 150 validation observations." in text
    assert ("For GLM (OLS/Logistic), marked for the paper, it was also computed after the "
            "test set was opened for that model, using the 250 test observations.") in text


def test_the_methods_sentence_says_the_seed_sweep_left_the_test_set_alone(monkeypatch):
    text = _methods(monkeypatch, {"Sensitivity Analysis": [{
        "action": "Ran seed stability analysis",
        "details": {"model": "rf", "n_seeds": 8, "metric": "rmse", "rows": "development",
                    "n_development_rows": 750, "n_validation_rows": 150,
                    "n_held_out_per_seed": 150}}]})
    assert ("Each seed drew a fresh split of the 750 development observations (training "
            "and validation) into training and held-out parts") in text
    assert "the test set was not used" in text
