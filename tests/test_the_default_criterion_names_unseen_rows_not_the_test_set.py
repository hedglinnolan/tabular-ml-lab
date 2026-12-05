"""A record that names no selection criterion gets one about unseen rows.

`get_methods_context` fills an empty `selection_criteria` with a default. It
said "the held-out F1" (or RMSE): since the test set chooses nothing, the
primary model is ranked on unseen rows on the task's ranking metric, and the
default now says that.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


def _criterion(task):
    prov = WorkflowProvenance()
    prov.record_upload("y", task, ["a", "b"], 200)
    prov.record_training(models_trained=["glm", "rf"], primary_model="glm")
    return prov.get_methods_context()["selection_criteria"]


def test_classification_defaults_to_the_auc_on_unseen_rows():
    said = _criterion("classification")
    assert "held-out" not in said and "F1" not in said, said
    assert said == "the AUC on unseen rows", said


def test_regression_defaults_to_the_rmse_on_unseen_rows():
    assert _criterion("regression") == "the RMSE on unseen rows"
