"""A group folder with no fitted models is not called "full artifacts".

The report's cohort section said "Full artifacts for each group are in this
bundle: Everyone — cohorts/everyone/" when the Everyone branch had been opened
and never trained, so its folder held only a manifest.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.cohort_export import branch_has_models, cohort_report_section  # noqa: E402


def _runs():
    return [SimpleNamespace(label=g, n_train=255, n_test=45, metrics={"AUC": 0.7},
                            dropped_features=[], seal_opens=1) for g in ("F", "M")]


def test_an_empty_branch_is_listed_as_holding_its_manifest_only():
    section = "\n".join(cohort_report_section(
        _runs(), [], [("Everyone", "cohorts/everyone", False),
                      ("sex = F", "cohorts/sex=F", True)]))
    assert "Full artifacts for each group" not in section, section
    assert ("- **Everyone** — `cohorts/everyone/` (no models were fitted in this group; "
            "the folder holds its manifest only)") in section, section
    assert "- **sex = F** — `cohorts/sex=F/`\n" in section + "\n", section


def test_a_branch_has_models_only_when_it_holds_some():
    assert branch_has_models(SimpleNamespace(keys={"trained_models": {"glm": object()}}))
    assert not branch_has_models(SimpleNamespace(keys={"trained_models": {}}))
    assert not branch_has_models(SimpleNamespace(keys={}))
