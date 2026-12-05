"""The draft holds what the TRIPOD+AI checklist ticks for items 11, 12b and 21.

The checklist marks missing data (11), predictor handling (12b) and the
participants and outcome events in each analysis (21) as covered when the app
holds the facts. The draft omitted most of them: missing data read "median
imputation" only, unit harmonization, plausibility gating, missing-value
indicators and cluster features never appeared, and no outcome-event count was
given for any partition. The draft now states them from the same records, so
the ticks describe the draft a reader gets.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.narrative_engine import NarrativeEngine          # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


def _draft():
    prov = WorkflowProvenance()
    prov.record_upload("status", "classification", ["a", "b"], 600)
    prov.record_split(strategy="stratified", train_n=420, val_n=90, test_n=90,
                      random_seed=42)
    prov.record_preprocessing({"glm": {
        "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "numeric_imputation": "median", "categorical_imputation": "most_frequent",
        "numeric_missing_indicators": True, "unit_harmonization": True,
        "plausibility_gating": True, "plausibility_mode": "clip",
        "use_kmeans_features": True, "kmeans_n_clusters": 4}})
    prov.record_training(models_trained=["glm"])
    return NarrativeEngine(prov, manuscript_context={
        "missing_data_by_model": {"glm": {"numeric_imputation": "median",
                                          "categorical_imputation": "most_frequent",
                                          "numeric_missing_indicators": True}},
        "events_by_partition": {"event": "deficient",
                                "counts": {"training": 300, "validation": 64, "test": 64}},
    }).generate()


def test_item_11_missing_data_is_stated_in_full():
    said = _draft().missing_data
    assert "categorical predictors with the most frequent category" in said, said
    assert "indicator column" in said, said


def test_item_12b_every_recorded_handling_step_is_stated():
    said = _draft().data_preprocessing
    for step in ("units harmonized", "values outside their hard limits set to missing",
                 "missing-value indicator columns added", "k-means cluster features added (k=4)",
                 "z-score standardization", "one-hot encoding"):
        assert step in said, (step, said)


def test_item_21_the_events_in_each_partition_are_stated():
    said = _draft().study_design
    assert ("Outcome events (deficient) numbered 300 in the training set, 64 in the "
            "validation set, and 64 in the test set.") in said, said
