"""The Methods name the software versions the manifest records.

The Software Environment paragraph said "(Python, scikit-learn, Streamlit)" and
the LaTeX Reproducibility section "(Python)", with no version anywhere in the
manuscript although the export's manifest records them. Both now name the app
version, the commit and the package versions.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import generate_latex_report      # noqa: E402
from ml.narrative_engine import NarrativeEngine        # noqa: E402
from ml.publication import software_versions_sentence  # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402

VERSIONS = {"python": "3.12.13", "sklearn": "1.8.0", "numpy": "2.3.1",
            "streamlit": "1.60.0", "shap": "0.49.0"}
CONTEXT = {"software_versions": VERSIONS, "app_version": "1.0.0", "code_commit": "9cbdc852"}


def test_the_sentence_names_app_commit_and_packages():
    said = software_versions_sentence(VERSIONS, "1.0.0", "9cbdc852")
    assert said == ("version 1.0.0, commit 9cbdc852; Python 3.12.13, scikit-learn 1.8.0, "
                    "NumPy 2.3.1, Streamlit 1.60.0, SHAP 0.49.0"), said


def test_a_stamp_that_is_not_a_commit_is_left_out():
    said = software_versions_sentence(VERSIONS, "1.0.0", "not a git checkout")
    assert "commit" not in said and "checkout" not in said, said


def test_the_software_environment_paragraph_carries_the_versions():
    prov = WorkflowProvenance()
    prov.record_upload("y", "regression", ["a"], 100)
    said = NarrativeEngine(prov, manuscript_context=CONTEXT).generate().software_environment
    assert "(version 1.0.0, commit 9cbdc852; Python 3.12.13, scikit-learn 1.8.0" in said, said


def test_the_latex_reproducibility_section_carries_the_versions():
    tex = generate_latex_report(model_results={"ridge": {"metrics": {"RMSE": 1.0}}},
                                task_type="regression", n_total=100, n_train=70,
                                n_val=15, n_test=15, manuscript_context=CONTEXT)
    section = tex.split(r"\subsection{Reproducibility}")[1][:400]
    assert "Tabular ML Lab (version 1.0.0, commit 9cbdc852; Python 3.12.13" in section, section
