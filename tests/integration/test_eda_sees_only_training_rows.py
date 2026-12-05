"""With a lockbox set, every view on the EDA page reads training rows only.

A reader asked whether the EDA views see the held-out test rows. They
did: the page masked the dataset profile and the quick baselines, but its
descriptive views — Features vs Target among them — and every other EDA action
read all rows, and the status line said so.

The data are built so the answer is visible. On the training rows, `a` tracks
the outcome closely and `b` is noise. The 30 sealed rows are extreme (outcome
±100, `b` equal to the outcome, `a` zero), so over ALL rows `b` correlates
better than `a`. The Features vs Target gallery sorts by that correlation, so
its order says which rows it read. The sealed rows' `bmi` is 99, outside the
improbability band, so the plausibility table's maximum says the same. Every
expected value is computed here with pandas from the rows that should be read.
"""
import json

import numpy as np
import pandas as pd
import pytest

from tests.integration.conftest import inject_data_state

N = 200
SEALED = 30


@pytest.fixture
def eda_page():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file("pages/02_EDA.py", default_timeout=240)


def _sealed_labels(df):
    rng = np.random.RandomState(7)
    return sorted(rng.choice(df.index.values, size=SEALED, replace=False).tolist())


def _seal(at, df, labels):
    """Freeze a lockbox exactly as page 01 would — labels are index values."""
    at.session_state["test_lockbox"] = {
        "labels": labels, "fraction": len(labels) / len(df), "seed": 7,
        "n_total": len(df), "n_test": len(labels),
        "signature": "test-fixture", "stratified": False,
    }


def _study():
    rng = np.random.default_rng(5)
    y = rng.normal(0, 1, N)
    df = pd.DataFrame({
        "a": y + rng.normal(0, 0.3, N),
        "b": rng.normal(0, 1, N),
        "bmi": rng.normal(27, 3, N).clip(18, 45),
        "y": y,
    })
    labels = _sealed_labels(df)
    signs = np.where(np.arange(len(labels)) % 2 == 0, 100.0, -100.0)
    df.loc[labels, "y"] = signs
    df.loc[labels, "b"] = signs
    df.loc[labels, "a"] = 0.0
    df.loc[labels, "bmi"] = 99.0
    return df, labels


def _order(frame):
    corr = frame[["a", "b"]].corrwith(frame["y"]).abs()
    return corr.sort_values(ascending=False).index.tolist()


def _gallery_order(at):
    """Titles of the Features vs Target scatters, in page order."""
    order = []
    for el in at.get("plotly_chart"):
        spec = json.loads(el.proto.spec)
        title = ((spec.get("layout") or {}).get("title") or {}).get("text")
        kinds = {t.get("type") for t in spec.get("data") or []}
        if title in ("a", "b") and kinds == {"scatter"} and title not in order:
            order.append(title)
    return order


def _metric(at, label):
    return next((m.value for m in at.metric if m.label == label), None)


def _texts(at):
    parts = []
    for kind in ("caption", "markdown", "info", "warning", "success"):
        parts += [str(getattr(e, "value", "")) for e in getattr(at, kind)]
    return "\n".join(parts)


def _clean(at, where):
    if at.exception:
        pytest.fail(f"{where} raised: " + "; ".join(str(e.value)[:300] for e in at.exception))


def test_the_construction_discriminates():
    df, labels = _study()
    assert _order(df.drop(index=labels)) == ["a", "b"]
    assert _order(df) == ["b", "a"]


def test_with_a_lockbox_the_views_read_training_rows_only(eda_page):
    df, labels = _study()
    train = df.drop(index=labels)
    at = eda_page
    _seal(at, df, labels)
    inject_data_state(at, df, target_col="y", task_type="regression")
    at.run()
    _clean(at, "EDA")

    # The status line says what the page does.
    text = _texts(at)
    assert "Every view on this page uses the training rows only" in text
    assert "cover every row" not in text

    # The tiles count the training rows.
    assert _metric(at, "Rows") == f"{len(train):,}"

    # Features vs Target sorts by the correlation on the training rows.
    assert _gallery_order(at) == _order(train)

    # An EDA action (not a modeling one) also gets the training rows: the
    # plausibility table's maximum is the training maximum, not the sealed 99.
    at.button(key="run_plausibility_check").click().run()
    _clean(at, "plausibility check")
    result = at.session_state["eda_results"]["plausibility_check"]
    tables = [f[1] for f in result["figures"] if f[0] == "table"]
    band = next(t for t in tables if "Max (canonical)" in t.columns)
    row = band.loc[band["Column"] == "bmi"].iloc[0]
    assert row["Max (canonical)"] == f"{train['bmi'].max():.1f}"


def test_without_a_lockbox_the_views_still_read_every_row(eda_page):
    """The guard the other way: nothing is sealed, so nothing is dropped."""
    df, _ = _study()
    at = eda_page
    inject_data_state(at, df, target_col="y", task_type="regression")
    at.run()
    _clean(at, "EDA")
    assert _metric(at, "Rows") == f"{len(df):,}"
    assert _gallery_order(at) == _order(df)
    assert "Every view on this page uses the training rows only" not in _texts(at)
