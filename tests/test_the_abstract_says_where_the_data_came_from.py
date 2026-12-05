"""The abstract's "Data were drawn from ..." sentence can appear.

`ml.latex_report` writes "Data were drawn from {descriptor}." from the session's
`data_filename` (or `data_source`), but the Classic app never wrote either key,
so the sentence never appeared. Upload & Audit now writes them when it builds
the working table: the uploaded file, the files combined, or the built-in
practice dataset.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_the_descriptor_names_the_files():
    from utils.session_state import describe_data_source
    one = [{"name": "labs", "filename": "labs.csv", "file_type": "csv"}]
    assert describe_data_source(one) == ("the uploaded file labs.csv", "upload")
    two = one + [{"name": "diet", "filename": "diet.xlsx", "file_type": "excel"}]
    assert describe_data_source(two) == (
        "2 uploaded files (labs.csv, diet.xlsx) combined into one table", "upload")
    builtin = [{"name": "diabetes", "filename": "builtin_diabetes", "file_type": "builtin"}]
    assert describe_data_source(builtin) == (
        "the app's built-in practice dataset 'diabetes'", "built-in")
    assert describe_data_source([]) == ("", "")


def test_upload_and_audit_writes_the_keys_for_the_working_table():
    from streamlit.testing.v1 import AppTest
    from tests.integration.test_upload_roster import _app
    frames = {"labs": pd.DataFrame({"SEQN": range(1000, 1100),
                                    "glucose": [90.0 + i * 0.1 for i in range(100)]})}
    at = _app(frames).run()
    assert not at.exception
    assert at.session_state["data_filename"] == "the uploaded file labs.csv"
    assert at.session_state["data_source"] == "upload"


def test_the_abstract_draws_the_sentence_from_it():
    from ml.latex_report import _build_structured_abstract_sections
    sections = _build_structured_abstract_sections(
        task_type="regression", target_name="glucose", n_total=100, n_train=70,
        n_val=15, n_test=15, model_results={}, bootstrap_results={},
        manuscript_context={"dataset_descriptor": "the uploaded file labs.csv"},
        feature_names=["age"])
    assert "Data were drawn from the uploaded file labs.csv." in sections["background_objective"]
