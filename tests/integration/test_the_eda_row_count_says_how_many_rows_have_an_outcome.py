"""The EDA caption's row count says how many of its rows have an outcome.

With a test set sealed, the caption counted every row outside it and called
them "training rows". Rows with no outcome value are in that count, though no
model can use them, and validation rows are divided off only on Train &
Compare. On a file where most rows lack the outcome, the number matched no
partition the exported report gives. The caption now names the rows for what
they are and says how many have a value for the outcome.
"""
import os
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from tests.integration.conftest import HARNESS_ONLY_EXCEPTIONS, inject_data_state  # noqa: E402

N, SEALED, NO_OUTCOME = 200, 30, 50


def _study():
    rng = np.random.default_rng(11)
    y = rng.normal(0, 1, N)
    df = pd.DataFrame({"a": y + rng.normal(0, 0.3, N), "b": rng.normal(0, 1, N), "y": y})
    sealed = sorted(rng.choice(df.index.values, size=SEALED, replace=False).tolist())
    open_rows = [i for i in df.index if i not in set(sealed)]
    df.loc[open_rows[:NO_OUTCOME], "y"] = np.nan
    return df, sealed


def _run(df, sealed):
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "pages", "02_EDA.py"),
                           default_timeout=240)
    at.session_state["test_lockbox"] = {
        "labels": sealed, "fraction": len(sealed) / len(df), "seed": 7,
        "n_total": len(df), "n_test": len(sealed),
        "signature": "test-fixture", "stratified": False,
    }
    inject_data_state(at, df, target_col="y", task_type="regression")
    at.run()
    errors = [e.value for e in at.exception
              if not any(h in (e.value or "") for h in HARNESS_ONLY_EXCEPTIONS)]
    assert not errors, errors
    return " ".join(c.value for c in at.caption)


def test_the_caption_counts_the_rows_outside_the_test_set_and_those_with_an_outcome():
    df, sealed = _study()
    text = _run(df, sealed)
    n_seen = N - SEALED
    n_with = n_seen - NO_OUTCOME
    assert f"sees the n={n_seen:,} rows outside the test set (training and validation together)" in text, text
    assert f"Of those {n_seen:,} rows, {n_with:,} have a value for y" in text, text
    assert f"n={n_seen} training rows" not in text, text


def test_with_every_outcome_present_no_second_count_is_given():
    df, sealed = _study()
    df["y"] = df["y"].fillna(0.0)
    text = _run(df, sealed)
    assert f"sees the n={N - SEALED:,} rows outside the test set" in text, text
    assert "have a value for y" not in text, text
