"""A text outcome cannot be overridden to regression, so EDA never sees one.

Upload & Audit lets the researcher override the detected task type. Choosing
"regression" for an outcome coded "yes"/"no" was saved, and the EDA page then
stopped on a red TypeError ("Could not convert string ... to numeric") while
profiling the target, with the same assumption waiting further down that page.
The override is now refused for a non-numeric outcome: the configuration stays
classification and the page says why.
"""
import os
import sys

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from tests.integration.conftest import (HARNESS_ONLY_EXCEPTIONS,  # noqa: E402
                                        build_classification_dataframe,
                                        inject_data_state)


def _text_outcome_frame():
    df = build_classification_dataframe()
    df["outcome"] = df.pop("condition").map({0: "no", 1: "yes"})
    return df


def _errors(at):
    return [e.value for e in at.exception
            if not any(h in (e.value or "") for h in HARNESS_ONLY_EXCEPTIONS)]


def _upload_page(df):
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "pages", "01_Upload_and_Audit.py"),
                           default_timeout=180)
    at.session_state["sp_projects"] = {1: {
        "id": 1, "name": "t", "description": "", "active": True,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00", "merge_configs": {},
        "datasets": {1: {
            "id": 1, "project_id": 1, "name": "study", "filename": "study.csv",
            "file_type": "csv", "shape_rows": len(df), "shape_cols": df.shape[1],
            "columns": list(df.columns), "column_types": None,
            "upload_timestamp": "2026-01-01T00:00:00+00:00", "is_transposed": False}},
    }}
    at.session_state["sp_counter_project"] = 1
    at.session_state["sp_counter_dataset"] = 1
    at.session_state["datasets_registry"] = {1: df}
    return at


def test_the_regression_override_is_refused_for_a_text_outcome():
    at = _upload_page(_text_outcome_frame())
    at.run()
    at.checkbox(key="wt_confirm_box").check().run()
    at.button(key="btn_prediction").click().run()
    at.selectbox(key="target_selectbox").set_value("outcome").run()
    at.checkbox(key="task_override").check().run()
    at.radio(key="task_override_radio").set_value("regression").run()

    assert not _errors(at), _errors(at)
    assert at.session_state["data_config"].task_type == "classification"
    assert any("can only be modeled as classification" in e.value for e in at.error)


def test_a_numeric_outcome_can_still_be_overridden_to_regression():
    df = _text_outcome_frame()
    df["score"] = range(len(df))
    df["score"] = df["score"] % 4
    at = _upload_page(df)
    at.run()
    at.checkbox(key="wt_confirm_box").check().run()
    at.button(key="btn_prediction").click().run()
    at.selectbox(key="target_selectbox").set_value("score").run()
    at.checkbox(key="task_override").check().run()
    at.radio(key="task_override_radio").set_value("regression").run()

    assert not _errors(at), _errors(at)
    assert at.session_state["data_config"].task_type == "regression"


def test_eda_renders_for_the_configuration_the_refusal_leaves():
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "pages", "02_EDA.py"), default_timeout=180)
    inject_data_state(at, _text_outcome_frame(), target_col="outcome",
                      task_type="classification")
    at.run()
    assert not _errors(at), _errors(at)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
