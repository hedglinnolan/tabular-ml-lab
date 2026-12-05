"""The TRIPOD+AI reporting checklist, and the record behind every tick.

SOURCE. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated
guidance for reporting clinical prediction models that use regression or
machine learning methods. BMJ 2024;385:e078378 (doi:10.1136/bmj-2023-078378),
Table 2 (the checklist: 27 items, 52 sub-items) and Table 3 (TRIPOD+AI for
Abstracts: 13 items); the same items as the official checklist dated
11 January 2024 at https://www.tripod-statement.org/. TRIPOD+AI replaced the
2015 TRIPOD checklist, which its authors ask no longer be used.

The item numbers below are the official ones. The wording is a short
paraphrase, not the checklist's text: check the official checklist for the
exact wording.

WHO SUPPLIES EACH ITEM (`Item.owner`):

  APP         the app records the whole content once the step that produces it
              has run (only 11, 12a and 12b);
  SHARED      the app records part of it and the researcher adds the rest;
  RESEARCHER  the app cannot know it (funding, ethics approval, data sharing,
              patient involvement, the setting, the dates, ...).

THE MAPPING. `EVIDENCE` maps every item the app can help with to the records
that cover it: a session-state key, a field of the workflow record
(`utils.workflow_provenance`), a decision-log entry, or an output the app
writes. `Evidence.check` reads ONLY those records and returns what it found,
in words a reader can verify, or None. An item is ticked only by its own
check, never by the page bucket a log entry happens to sit in.
`tests/test_the_reporting_checklist_is_tripod_ai.py` holds the mapping to the
code that writes each record, and builds sessions both ways: with the record
the item is covered, without it the item is not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

# ── the source ───────────────────────────────────────────────────────────────

SOURCE_CITATION = (
    "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance "
    "for reporting clinical prediction models that use regression or machine "
    "learning methods. BMJ 2024;385:e078378."
)
SOURCE_DOI_URL = "https://doi.org/10.1136/bmj-2023-078378"
CHECKLIST_URL = "https://www.tripod-statement.org/"
CHECKLIST_VERSION = "11 January 2024"

MAIN = "TRIPOD+AI"
ABSTRACT = "TRIPOD+AI for Abstracts"

APP = "app"
SHARED = "shared"
RESEARCHER = "researcher"

# Row statuses.
COVERED = "covered"
PARTLY = "partly"
NOT_YET = "not_yet"
YOURS = "researcher"

STATUS_LABELS = {
    COVERED: "✅ Covered by the app",
    PARTLY: "◐ Partly: you add the rest",
    NOT_YET: "⬜ Not recorded yet",
    YOURS: "✍️ For you to complete",
}
OWNER_LABELS = {APP: "The app", SHARED: "The app and you", RESEARCHER: "You"}


@dataclass(frozen=True)
class Item:
    checklist: str
    id: str
    section: str
    topic: str
    applies: str      # "D" development, "E" evaluation, "D;E" both; "" abstract
    text: str         # a short paraphrase, not the checklist's wording
    key: str          # stable identifier; 2015 keys kept where the item continues
    owner: str


def _m(id_, section, topic, applies, text, key, owner=RESEARCHER) -> Item:
    return Item(MAIN, id_, section, topic, applies, text, key, owner)


def _a(id_, section, text, key, owner=RESEARCHER) -> Item:
    return Item(ABSTRACT, id_, section, section, "", text, key, owner)


ITEMS: Tuple[Item, ...] = (
    # ── Title and abstract ──
    _m("1", "Title", "Title", "D;E",
       "Say in the title that the study develops or evaluates a multivariable "
       "prediction model, and name the target population and the outcome.", "title"),
    _m("2", "Abstract", "Abstract", "D;E",
       "Write the abstract to the TRIPOD+AI for Abstracts checklist (its 13 items "
       "are listed separately).", "abstract", SHARED),
    # ── Introduction ──
    _m("3a", "Introduction", "Background", "D;E",
       "Explain the healthcare context (diagnostic or prognostic), why the model is "
       "being developed or evaluated, and cite existing models.", "background"),
    _m("3b", "Introduction", "Background", "D;E",
       "Describe the target population and the model's intended purpose in the care "
       "pathway, including who is meant to use it.", "target_population"),
    _m("3c", "Introduction", "Background", "D;E",
       "Describe any known health inequalities between sociodemographic groups.",
       "health_inequalities"),
    _m("4", "Introduction", "Objectives", "D;E",
       "State the study objectives, including whether the study develops a model, "
       "validates one, or both.", "objectives"),
    # ── Methods ──
    _m("5a", "Methods", "Data", "D;E",
       "Describe the data sources for development and for evaluation (for example a "
       "trial, cohort, routine care or registry data), why these data were used, and "
       "how representative they are.", "study_design", SHARED),
    _m("5b", "Methods", "Data", "D;E",
       "Give the dates of the data: start and end of participant accrual and, if "
       "relevant, end of follow-up.", "study_dates"),
    _m("6a", "Methods", "Participants", "D;E",
       "Describe the study setting (for example primary care, hospital care, the "
       "general population), with the number and location of centers.", "setting"),
    _m("6b", "Methods", "Participants", "D;E",
       "Describe the eligibility criteria for participants.", "eligibility", SHARED),
    _m("6c", "Methods", "Participants", "D;E",
       "Describe any treatments participants received and how they were handled in "
       "development or evaluation, if relevant.", "treatments"),
    _m("7", "Methods", "Data preparation", "D;E",
       "Describe data preprocessing and quality checks, and whether they were similar "
       "across sociodemographic groups.", "data_preparation", SHARED),
    _m("8a", "Methods", "Outcome", "D;E",
       "Define the outcome being predicted and its time horizon: how and when it was "
       "assessed, why it was chosen, and whether it was assessed the same way across "
       "sociodemographic groups.", "outcome_defined", SHARED),
    _m("8b", "Methods", "Outcome", "D;E",
       "If assessing the outcome needs judgment, describe the assessors' "
       "qualifications and demographic characteristics.", "outcome_assessors"),
    _m("8c", "Methods", "Outcome", "D;E",
       "Report any steps taken to blind the assessment of the outcome.",
       "outcome_blinding"),
    _m("9a", "Methods", "Predictors", "D",
       "Describe how the initial predictors were chosen (for example from the "
       "literature, earlier models, or all available variables) and any selection "
       "made before model building.", "initial_predictors", SHARED),
    _m("9b", "Methods", "Predictors", "D;E",
       "Define every predictor, including how and when it was measured, and any "
       "blinding of predictor assessment.", "predictors_defined", SHARED),
    _m("9c", "Methods", "Predictors", "D;E",
       "If measuring a predictor needs judgment, describe the assessors' "
       "qualifications and demographic characteristics.", "predictor_assessors"),
    _m("10", "Methods", "Sample size", "D;E",
       "Explain how the study size was arrived at, separately for development and "
       "evaluation, and justify that it was large enough; give any sample size "
       "calculation.", "sample_size", SHARED),
    _m("11", "Methods", "Missing data", "D;E",
       "Describe how missing data were handled, and give reasons for leaving out any "
       "data.", "missing_data", APP),
    _m("12a", "Methods", "Analytical methods", "D",
       "Describe how the data were used for development and for evaluating "
       "performance, including any partitioning, with sample size in mind.",
       "data_partitioning", APP),
    _m("12b", "Methods", "Analytical methods", "D",
       "Depending on the model, describe how predictors were handled: functional "
       "form, rescaling, transformation, standardization.", "predictor_handling", APP),
    _m("12c", "Methods", "Analytical methods", "D",
       "Name the type of each model and the reason for it, every model-building step "
       "including hyperparameter tuning, and the internal validation method.",
       "model_building", SHARED),
    _m("12d", "Methods", "Analytical methods", "D;E",
       "Describe whether and how differences in model estimates and performance "
       "across clusters (for example hospitals or countries) were handled and "
       "measured.", "cluster_heterogeneity"),
    _m("12e", "Methods", "Analytical methods", "D;E",
       "List every measure and plot used to evaluate performance (for example "
       "discrimination, calibration, clinical utility) and why, and how models were "
       "compared.", "performance_measures", SHARED),
    _m("12f", "Methods", "Analytical methods", "E",
       "Describe any model updating (for example recalibration) that followed the "
       "evaluation, overall or for particular groups or settings.",
       "model_updating_methods"),
    _m("12g", "Methods", "Analytical methods", "E",
       "For an evaluation, describe how the model's predictions were calculated (for "
       "example a formula, code, an object or an API).", "prediction_calculation"),
    _m("13", "Methods", "Class imbalance", "D;E",
       "If class imbalance methods were used, say why and how, and how the model or "
       "its predictions were recalibrated afterwards.", "class_imbalance", SHARED),
    _m("14", "Methods", "Fairness", "D;E",
       "Describe any approaches used to address model fairness, and why.", "fairness"),
    _m("15", "Methods", "Model output", "D",
       "State what the model outputs (for example probabilities or classes); for any "
       "classification, give the details and how and why thresholds were chosen.",
       "model_output", SHARED),
    _m("16", "Methods", "Training versus evaluation", "D;E",
       "Identify any differences between the development and evaluation data in "
       "setting, eligibility, outcome and predictors.", "training_vs_evaluation", SHARED),
    _m("17", "Methods", "Ethical approval", "D;E",
       "Name the ethics committee or review board that approved the study, and "
       "describe participant consent or the waiver of consent.", "ethics"),
    # ── Open science ──
    _m("18a", "Open science", "Funding", "D;E",
       "Give the source of funding and the funders' role in the study.", "funding"),
    _m("18b", "Open science", "Conflicts of interest", "D;E",
       "Declare all authors' conflicts of interest and financial disclosures.",
       "conflicts"),
    _m("18c", "Open science", "Protocol", "D;E",
       "Say where the study protocol can be found, or that none was prepared.",
       "protocol"),
    _m("18d", "Open science", "Registration", "D;E",
       "Give the registry name and registration number, or say the study was not "
       "registered.", "registration"),
    _m("18e", "Open science", "Data sharing", "D;E",
       "Say whether and how the study data are available.", "data_sharing"),
    _m("18f", "Open science", "Code sharing", "D;E",
       "Say whether and how the analysis code is available.", "code_sharing"),
    # ── Patient and public involvement ──
    _m("19", "Patient and public involvement", "Patient and public involvement", "D;E",
       "Describe any patient and public involvement in the design, conduct, reporting, "
       "interpretation or dissemination of the study, or say there was none.",
       "patient_involvement"),
    # ── Results ──
    _m("20a", "Results", "Participants", "D;E",
       "Describe the flow of participants, with the numbers with and without the "
       "outcome and, if relevant, a summary of follow-up time; a diagram helps.",
       "participant_flow", SHARED),
    _m("20b", "Results", "Participants", "D;E",
       "Report participant characteristics overall and for each data source or "
       "setting: key dates, key predictors including demographics, treatments, sample "
       "size, outcome events, follow-up and missing data (a table helps), and any "
       "differences across key demographic groups.", "table1", SHARED),
    _m("20c", "Results", "Participants", "E",
       "For an evaluation, compare the distribution of important predictors, "
       "demographics and the outcome with the development data.",
       "evaluation_comparison"),
    _m("21", "Results", "Model development", "D;E",
       "Give the number of participants and outcome events in each analysis (for "
       "example development, hyperparameter tuning, evaluation).", "sample_counts",
       SHARED),
    _m("22", "Results", "Model specification", "D",
       "Give the full model (for example a formula, code, an object or an API) so "
       "others can make predictions for new individuals and evaluate or implement it, "
       "with any limits on access or reuse.", "full_model", SHARED),
    _m("23a", "Results", "Model performance", "D;E",
       "Report performance estimates with confidence intervals, including for key "
       "subgroups (for example sociodemographic); plots help.", "performance_ci",
       SHARED),
    _m("23b", "Results", "Model performance", "D;E",
       "If examined, report how performance varied across clusters.",
       "heterogeneity_results"),
    _m("24", "Results", "Model updating", "E",
       "Report the results of any model updating, including the updated model and its "
       "performance.", "model_updating_results"),
    # ── Discussion ──
    _m("25", "Discussion", "Interpretation", "D;E",
       "Give an overall interpretation of the main results, including fairness, in "
       "light of the objectives and earlier studies.", "interpretation"),
    _m("26", "Discussion", "Limitations", "D;E",
       "Discuss the study's limitations (for example an unrepresentative sample, "
       "sample size, overfitting, missing data) and their effects on bias, "
       "statistical uncertainty and generalizability.", "limitations", SHARED),
    _m("27a", "Discussion", "Usability of the model in current care", "D",
       "Describe how poor-quality or unavailable input data (for example predictor "
       "values) should be assessed and handled when the model is used.",
       "input_data_handling"),
    _m("27b", "Discussion", "Usability of the model in current care", "D",
       "Say whether users will need to handle the input data or interact with the "
       "model, and what expertise they need.", "user_interaction"),
    _m("27c", "Discussion", "Usability of the model in current care", "D;E",
       "Discuss next steps for research, especially the model's applicability and "
       "generalizability.", "next_steps"),
    # ── TRIPOD+AI for Abstracts ──
    _a("1", "Title",
       "Say the study develops or evaluates a multivariable prediction model, and name "
       "the target population and the outcome.", "abs_title"),
    _a("2", "Background",
       "Briefly explain the healthcare context and why the models were developed or "
       "evaluated.", "abs_background"),
    _a("3", "Objectives",
       "State the objectives, including whether the study develops a model, evaluates "
       "one, or both.", "abs_objectives"),
    _a("4", "Methods", "Describe the data sources.", "abs_data_sources", SHARED),
    _a("5", "Methods",
       "Describe the eligibility criteria and the setting where the data were "
       "collected.", "abs_eligibility"),
    _a("6", "Methods",
       "State the outcome the model predicts, with the time horizon for a prognostic "
       "model.", "abs_outcome", SHARED),
    _a("7", "Methods",
       "Name the type of model, summarize the model-building steps, and name the "
       "internal validation method (development studies).", "abs_model", SHARED),
    _a("8", "Methods",
       "Name the measures used to assess performance (for example discrimination, "
       "calibration, clinical utility).", "abs_measures", SHARED),
    _a("9", "Results", "Give the number of participants and outcome events.",
       "abs_counts", SHARED),
    _a("10", "Results",
       "Summarize the predictors in the final model (development studies).",
       "abs_predictors", SHARED),
    _a("11", "Results", "Report performance estimates with confidence intervals.",
       "abs_performance", SHARED),
    _a("12", "Discussion", "Give an overall interpretation of the main results.",
       "abs_interpretation"),
    _a("13", "Registration",
       "Give the registration number and the name of the registry or repository.",
       "abs_registration"),
)

ITEMS_BY_KEY: Dict[str, Item] = {i.key: i for i in ITEMS}

#: The item list in the dict shape the rest of the app has always read
#: (`utils.insight_ledger` iterates `auto_key`).
TRIPOD_ITEMS: List[Dict[str, str]] = [
    {"id": i.id, "checklist": i.checklist, "section": i.section, "topic": i.topic,
     "applies": i.applies, "item": i.text, "auto_key": i.key, "owner": i.owner}
    for i in ITEMS
]


# ── reading the session ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class Found:
    """What a check found: the sentence beside the tick, and whether it is all."""
    note: str
    complete: bool = False
    page: str = ""
    you_add: str = ""     # overrides Evidence.you_add when the session changes it


@dataclass(frozen=True)
class Record:
    """One place an item's content lives.

    kind:
      "session"       a session-state key, written by `producer`;
      "provenance"    `section.field` of `utils.workflow_provenance.WorkflowProvenance`,
                      written by the `record_<section>` call in `producer`;
      "decision_log"  a predicate in `utils.insight_ledger.TRIPOD_EVIDENCE`,
                      read over the resolved decision-log entries;
      "output"        `module:function` whose output carries the content.
    """
    kind: str
    name: str
    producer: str


@dataclass(frozen=True)
class Evidence:
    records: Tuple[Record, ...]
    app_part: str        # what the app supplies, in general
    you_add: str         # what the researcher adds ("" when the app has it all)
    where: str           # the step that writes the record, for "not recorded yet"
    check: Callable[[Mapping[str, Any]], Optional[Found]]
    #: When the check finds nothing: NOT_YET means "the app writes this once you
    #: run the step"; YOURS means the app only sometimes has anything to add
    #: (a restriction it applied, limitations it noticed) and otherwise the
    #: item is simply the researcher's.
    when_absent: str = NOT_YET


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _prov(state: Mapping[str, Any], section: str) -> Any:
    return _get(state.get("workflow_provenance"), section)


def _task(state: Mapping[str, Any]) -> str:
    task = _get(state.get("data_config"), "task_type") or _get(_prov(state, "upload"), "task_type")
    return str(task or "")


def _opened(state: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Results that carry test-set metrics: the test set was opened for them."""
    from utils.paper_marks import opened_results
    return opened_results(state.get("model_results") or {})


def _model_label(key: str, state: Mapping[str, Any]) -> str:
    try:
        from utils.insight_ledger import model_display_name
        return model_display_name(key)
    except Exception:
        return str(key).upper()


def _join(items: Sequence[str]) -> str:
    items = [str(i) for i in items if str(i)]
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _table_steps(state: Mapping[str, Any]) -> List[Any]:
    return [s for s in (state.get("working_table_ledger") or []) if _get(s, "action")]


def _class_counts(state: Mapping[str, Any]) -> Optional[Dict[Any, int]]:
    target = _get(state.get("dataset_profile"), "target_profile")
    counts = _get(target, "class_counts")
    return dict(counts) if counts else None


def _counts_phrase(counts: Dict[Any, int]) -> str:
    return ", ".join(f"{k}: {int(v):,}" for k, v in counts.items())


# ── the checks, one per item the app can help with ───────────────────────────

def _check_abstract(state):
    latex = state.get("latex_report") or ""
    if isinstance(latex, str) and "Background/Objective:" in latex:
        return Found("The LaTeX draft opens with a structured abstract built from the "
                     "workflow (Background/Objective, Methods, Results, Conclusions), "
                     "with [INVESTIGATOR] gaps.", page="Report Export")
    return None


def _check_data_sources(state):
    parts = []
    origin = next(iter(_table_steps(state)), None)
    if origin is not None:
        parts.append(f"Working table: {_get(origin, 'action')}")
        joined = [str(_get(s, "action")) for s in _table_steps(state)[1:]
                  if _get(s, "kind") == "combine"]
        if joined:
            parts.append("combined: " + "; ".join(joined))
    ext = _prov(state, "external_validation")
    if ext is not None and _get(ext, "dataset_name"):
        parts.append(f"external evaluation data: {_get(ext, 'dataset_name')} "
                     f"(n={int(_get(ext, 'n_rows', 0)):,})")
    if not parts:
        return None
    return Found("; ".join(parts) + ".", page="Upload & Audit")


def _check_eligibility(state):
    parts = []
    up = _prov(state, "upload")
    if up is not None and _get(up, "cohort_column"):
        parts.append(f"The analysis was restricted to {_get(up, 'cohort_column')} = "
                     f"{_get(up, 'cohort_value')} ({int(_get(up, 'cohort_n', 0)):,} of "
                     f"{int(_get(up, 'study_n', 0)):,} rows)")
    removed = [s for s in _table_steps(state)
               if int(_get(s, "rows_after", 0) or 0) < int(_get(s, "rows_before", 0) or 0)]
    if removed:
        parts.append("rows were removed by " + "; ".join(
            f"{_get(s, 'action')} (−{int(_get(s, 'rows_before')) - int(_get(s, 'rows_after')):,})"
            for s in removed))
    if not parts:
        return None
    return Found("; ".join(parts) + ".", page="Upload & Audit")


def _check_data_preparation(state):
    prep = _prov(state, "preprocessing")
    if prep is None or not _get(prep, "per_model"):
        return None
    parts = [f"preprocessing recorded for {len(_get(prep, 'per_model'))} model(s)"]
    if state.get("data_audit"):
        parts.insert(0, "the upload audit ran")
    n_steps = len(_table_steps(state)[1:])
    up = _prov(state, "upload")
    n_clean = len(_get(up, "cleaning_actions") or []) if up is not None else 0
    if n_steps or n_clean:
        parts.append(f"{max(n_steps, n_clean)} cleaning or repair step(s) recorded")
    text = "; ".join(parts)
    return Found(text[0].upper() + text[1:] + ".", page="Preprocess")


def _check_outcome(state):
    target = _get(state.get("data_config"), "target_col")
    if not target:
        return None
    task = _task(state) or "task not set"
    note = f"Outcome column '{target}' ({task})"
    counts = _class_counts(state) if task == "classification" else None
    if counts:
        note += f"; classes {_counts_phrase(counts)}"
    return Found(note + ".", page="Upload & Audit")


def _check_initial_predictors(state):
    up = _prov(state, "upload")
    if up is None or not _get(up, "feature_cols"):
        return None
    parts = [f"{len(_get(up, 'feature_cols'))} candidate predictors chosen at upload"]
    fe = _prov(state, "feature_engineering")
    if fe is not None and _get(fe, "n_features_created"):
        parts.append(f"{int(_get(fe, 'n_features_created'))} engineered")
    fs = _prov(state, "feature_selection")
    if fs is not None and _get(fs, "method"):
        parts.append(f"selection by {_get(fs, 'method')} kept "
                     f"{int(_get(fs, 'n_features_after', 0))} of "
                     f"{int(_get(fs, 'n_features_before', 0))}")
    return Found("; ".join(parts) + ".", page="Upload & Audit")


def _final_predictors(state) -> List[str]:
    return list(state.get("selected_features")
                or _get(state.get("data_config"), "feature_cols") or [])


def _check_predictors(state):
    names = _final_predictors(state)
    if not names:
        return None
    shown = _join(names[:8]) + (f", and {len(names) - 8} more" if len(names) > 8 else "")
    return Found(f"{len(names)} predictors in the final set, by name: {shown}.",
                 page="Feature Selection")


def _profile_rows(state) -> str:
    """Which rows the dataset profile describes (`dataset_profile_scope`).

    With a sealed test set the profile is computed on the training rows only
    (pages/02, `CONTRACT-017`), so its counts are not the study's.
    """
    scope = state.get("dataset_profile_scope")
    rows = _get(scope, "rows")
    n = _get(scope, "n_rows")
    if rows == "training" and n:
        return f"counted on the {int(n):,} training rows; the sealed test rows are not profiled"
    if rows == "all" and n:
        return f"counted on all {int(n):,} rows"
    return "the rows the profile describes were not recorded"


def _check_sample_size(state):
    profile = state.get("dataset_profile")
    if profile is None:
        return None
    n = _get(profile, "n_analysis_rows") or _get(profile, "n_rows")
    parts = [f"{int(n):,} rows with an outcome value ({_profile_rows(state)})"]
    epv = _get(profile, "events_per_variable")
    if epv is not None:
        parts.append(f"{float(epv):.1f} minority-class events per candidate parameter")
    level = _get(_get(profile, "data_sufficiency"), "value")
    if level:
        parts.append(f"the app's data-sufficiency rating is '{level}'")
    return Found("; ".join(parts) + ".", page="Upload & Audit")


def _missing_summary(state) -> str:
    profile = state.get("dataset_profile")
    if profile is None:
        return ""
    bits = []
    rate = _get(profile, "total_missing_rate")
    if rate is not None:
        bits.append(f"{float(rate):.1%} of predictor values were missing "
                    f"({_profile_rows(state)})")
    n_rows, n_an = _get(profile, "n_rows"), _get(profile, "n_analysis_rows")
    if n_rows is not None and n_an is not None and int(n_rows) > int(n_an):
        bits.append(f"{int(n_rows) - int(n_an):,} rows had no outcome value and were "
                    "left out")
    return "; ".join(bits)


def _check_missing_data(state):
    configs = state.get("preprocessing_config_by_model") or {}
    strategies = set()
    for cfg in configs.values():
        if not isinstance(cfg, Mapping):
            continue
        for key, what in (("numeric_imputation", "numeric"),
                          ("categorical_imputation", "categorical")):
            value = str(cfg.get(key, "none") or "none").lower()
            if value != "none":
                strategies.add(f"{what} {value} imputation")
        if cfg.get("numeric_missing_indicators"):
            strategies.add("missing-value indicators")
    summary = _missing_summary(state)
    if strategies:
        note = "Per-model preprocessing: " + _join(sorted(strategies))
        return Found(note + (f"; {summary}" if summary else "") + ".",
                     complete=True, page="Preprocess")
    profile = state.get("dataset_profile")
    if (profile is not None and _get(profile, "total_missing_rate") == 0
            and not (_get(profile, "n_analysis_rows") is not None
                     and int(_get(profile, "n_rows")) > int(_get(profile, "n_analysis_rows")))):
        return Found("No predictor or outcome values were missing.", complete=True,
                     page="Upload & Audit")
    return None


def _check_partitioning(state):
    split = _prov(state, "split")
    lockbox = state.get("test_lockbox")
    parts = []
    if split is not None and (_get(split, "train_n") or _get(split, "test_n")):
        parts.append(f"training n={int(_get(split, 'train_n')):,}, validation "
                     f"n={int(_get(split, 'val_n')):,}, test n={int(_get(split, 'test_n')):,} "
                     f"({_get(split, 'strategy')} split, seed {_get(split, 'random_seed')})")
    elif isinstance(lockbox, Mapping) and lockbox.get("n_test"):
        parts.append(f"a {float(lockbox.get('fraction', 0)):.0%} test set "
                     f"(n={int(lockbox['n_test']):,}) held out at upload, seed "
                     f"{lockbox.get('seed')}")
    if not parts:
        return None
    training = _prov(state, "training")
    cv_run = list(_get(training, "cv_models_run") or [])
    if cv_run and _get(training, "cv_folds"):
        parts.append(f"{int(_get(training, 'cv_folds'))}-fold cross-validation on the "
                     f"training rows for {len(cv_run)} model(s)")
    text = "; ".join(parts)
    return Found(text[0].upper() + text[1:] + ".", complete=True, page="Train & Compare")


def _describe_prep(cfg: Any) -> str:
    bits = []
    scaling = _get(cfg, "scaling")
    if scaling and scaling != "none":
        bits.append(f"{scaling} scaling")
    if _get(cfg, "encoding"):
        bits.append(f"{_get(cfg, 'encoding')} encoding")
    if _get(cfg, "log_transform"):
        bits.append("log transform")
    power = _get(cfg, "power_transform")
    if power and power != "none":
        bits.append(f"{power} transform")
    outliers = _get(cfg, "outlier_treatment")
    if outliers and outliers != "none":
        bits.append(f"{outliers} outlier treatment")
    if _get(cfg, "use_pca"):
        bits.append("PCA")
    return ", ".join(bits) or "no rescaling or transformation"


def _check_predictor_handling(state):
    prep = _prov(state, "preprocessing")
    per_model = _get(prep, "per_model") or {}
    if not per_model:
        return None
    lines = [f"{_model_label(k, state)}: {_describe_prep(c)}" for k, c in per_model.items()]
    fe = _prov(state, "feature_engineering")
    transforms = list(_get(fe, "transforms_applied") or [])
    note = "Per model: " + "; ".join(lines)
    if transforms:
        note += "; engineered features: " + "; ".join(transforms[:4])
    return Found(note + ".", complete=True, page="Preprocess")


def _check_model_building(state):
    training = _prov(state, "training")
    models = list(_get(training, "models_trained") or [])
    if not models:
        return None
    parts = ["Models: " + _join([_model_label(m, state) for m in models])]
    if _get(training, "use_hyperopt"):
        trials = _get(training, "hyperopt_trials")
        parts.append("hyperparameters tuned with Optuna"
                     + (f" ({int(trials)} trials per model)" if trials else ""))
    else:
        parts.append("hyperparameters as set on Train & Compare (no automated tuning)")
    if _get(training, "class_weight_balanced"):
        parts.append("balanced class weights")
    validation = ["a held-out test set"]
    cv_run = list(_get(training, "cv_models_run") or [])
    if cv_run and _get(training, "cv_folds"):
        validation.append(f"{int(_get(training, 'cv_folds'))}-fold cross-validation")
    parts.append("internal validation by " + " and ".join(validation))
    return Found("; ".join(parts) + ".", page="Train & Compare")


def _check_measures(state):
    opened = _opened(state)
    if not opened:
        return None
    names: List[str] = []
    for r in opened.values():
        for k in (r.get("metrics") or {}):
            if k not in names:
                names.append(str(k))
    note = f"Test-set measures for {len(opened)} model(s): {', '.join(names)}"
    cal = {k for k in (state.get("calibration_results") or {}) if k in opened}
    you_add = "Why each measure and plot was chosen."
    if cal:
        note += f"; calibration assessed for {len(cal)} model(s)"
    else:
        you_add += (" The app has no calibration result for these models: assess "
                    "calibration, or say it was not assessed.")
    if state.get("baseline_results"):
        note += "; compared against simple baselines"
    return Found(note + ".", page="Train & Compare", you_add=you_add)


def _check_class_imbalance(state):
    training = _prov(state, "training")
    if not _get(training, "models_trained"):
        return None
    if _task(state) == "regression":
        return Found("Not applicable: the outcome is continuous.", complete=True,
                     page="Train & Compare")
    if _get(training, "class_weight_balanced"):
        return Found("Balanced class weights were used for the models that support them; "
                     "the app does not recalibrate predictions afterwards.",
                     page="Train & Compare")
    return Found("No class-imbalance method was used.", complete=True,
                 page="Train & Compare")


def _check_model_output(state):
    training = _prov(state, "training")
    if not _get(training, "models_trained"):
        return None
    if _task(state) == "regression":
        return Found("The models output a continuous predicted value.", complete=True,
                     page="Train & Compare")
    from ml.eval import CLASSIFICATION_THRESHOLD
    counts = _class_counts(state)
    if counts is not None and len(counts) > 2:
        rule = "class labels are the most probable class"
    else:
        rule = (f"class labels use a fixed probability threshold of "
                f"{CLASSIFICATION_THRESHOLD:g}")
    return Found(f"The models output class probabilities; {rule}.",
                 page="Train & Compare")


def _check_training_vs_evaluation(state):
    ext = _prov(state, "external_validation")
    if ext is not None and _get(ext, "dataset_name"):
        note = (f"External evaluation data {_get(ext, 'dataset_name')} "
                f"(n={int(_get(ext, 'n_rows', 0)):,}) were scored")
        repairs = list(_get(ext, "import_repairs") or [])
        if repairs:
            note += "; repairs on import: " + "; ".join(repairs[:3])
        if _get(ext, "structural_findings"):
            note += f"; {_get(ext, 'structural_findings')}"
        return Found(note + ".", page="Explainability")
    split = _prov(state, "split")
    if split is not None and _get(split, "test_n"):
        return Found(f"The evaluation data are a held-out part of the same dataset "
                     f"({_get(split, 'strategy')} split), so setting, eligibility, "
                     "outcome and predictors are defined the same way.",
                     page="Train & Compare")
    return None


def _check_flow(state):
    if not state.get("flow_diagram"):
        return None
    note = ("Flow diagram generated: total records, exclusions, missing outcome and "
            "the training, validation and test sets")
    counts = _class_counts(state) if _task(state) == "classification" else None
    if counts:
        note += f"; outcome classes {_counts_phrase(counts)} (dataset profile)"
    return Found(note + ".", page="Report Export")


def _check_table1(state):
    t1 = state.get("manuscript_table1_df")
    if isinstance(t1, pd.DataFrame) and not t1.empty:
        return Found("Table 1 built from the analysis cohort the models were fitted and "
                     "evaluated on.", page="Report Export")
    t1 = state.get("table1_df")
    if isinstance(t1, pd.DataFrame) and not t1.empty:
        return Found("Table 1 built on Exploratory Data Analysis.", page="EDA")
    return None


def _events_by_split(state) -> Optional[Tuple[Any, Dict[str, int]]]:
    """Outcome events in each split, for a binary outcome, from the split itself.

    The event class is the larger of the two labels, the rule the app's
    calibration uses (`utils.train_results_ui._after_opening`). None when the
    split's outcome arrays are not in the session (a restored session does not
    carry them) or the outcome is not binary.
    """
    import numpy as np
    arrays = {}
    for name, key in (("training", "y_train"), ("validation", "y_val"), ("test", "y_test")):
        y = state.get(key)
        if y is None:
            if name == "validation":
                arrays[name] = np.asarray([])
                continue
            return None
        arrays[name] = np.asarray(y).ravel()
    try:
        labels = np.unique(np.concatenate([a for a in arrays.values() if a.size]))
    except Exception:
        return None
    if len(labels) != 2:
        return None
    positive = labels[-1]
    return positive, {k: int((a == positive).sum()) for k, a in arrays.items()}


def _check_counts(state):
    split = _prov(state, "split")
    if split is None or not _get(split, "test_n"):
        return None
    sizes = {"training": _get(split, "train_n"), "validation": _get(split, "val_n"),
             "test": _get(split, "test_n")}
    note = "Participants: " + ", ".join(f"{k} {int(v):,}" for k, v in sizes.items())
    if _task(state) != "classification":
        return Found(note + ".", complete=True, page="Train & Compare")
    events = _events_by_split(state)
    if events is not None:
        positive, by_split = events
        note += f"; outcome events ({positive}): " + ", ".join(
            f"{k} {v:,}" for k, v in by_split.items())
        return Found(note + ".", complete=True, page="Train & Compare")
    return Found(note + ".", page="Train & Compare",
                 you_add="The number of outcome events in each analysis.")


#: The models whose coefficients the markdown report prints
#: (`pages/10_Report_Export.py`, `extract_model_coefficients`).
_LINEAR_MODELS = ("ridge", "lasso", "elasticnet", "glm", "huber", "logreg")


def _check_full_model(state):
    trained = state.get("trained_models") or {}
    if not trained:
        return None
    note = (f"The export ZIP can hold the {len(trained)} fitted model(s), each with its "
            "preprocessing pipeline, as joblib objects (Export Configuration, on by "
            "default)")
    linear = sorted(k for k in trained if k in _LINEAR_MODELS)
    if linear:
        note += "; the markdown report lists the coefficients of " + _join(
            [_model_label(k, state) for k in linear])
    return Found(note + ".", page="Report Export")


def _check_performance_ci(state):
    opened = _opened(state)
    boots = [k for k in (state.get("bootstrap_results") or {}) if k in opened]
    if not boots:
        return None
    return Found(f"Bootstrap 95% confidence intervals on the test set for "
                 f"{_join([_model_label(k, state) for k in boots])}.",
                 page="Train & Compare")


def _check_limitations(state):
    ledger = state.get("insight_ledger")
    if ledger is None or not hasattr(ledger, "discussion_points_for_manuscript"):
        return None
    points = ledger.discussion_points_for_manuscript()
    limitations = list(points.get("limitations") or [])
    if not limitations:
        return None
    return Found(f"The draft Discussion lists {len(limitations)} limitation(s) the app "
                 "recorded.", page="Report Export")


# ── the mapping ──────────────────────────────────────────────────────────────

def _S(name, producer):
    return Record("session", name, producer)


def _P(name, producer):
    return Record("provenance", name, producer)


_P01, _P03, _P04 = "pages/01_Upload_and_Audit.py", "pages/03_Feature_Engineering.py", "pages/04_Feature_Selection.py"
_P05, _P06, _P07 = "pages/05_Preprocess.py", "pages/06_Train_and_Compare.py", "pages/07_Explainability.py"
_P10 = "pages/10_Report_Export.py"
_RESULTS_UI = "utils/train_results_ui.py"
_MARKS = "utils/paper_marks.py"

_EV_DATA_SOURCES = Evidence(
    (_S("working_table_ledger", "utils/table_ledger.py"),
     _P("external_validation.dataset_name", _P07)),
    "The file the working table started from, any files combined into it, and any "
    "external evaluation file.",
    "What kind of source each file is, why it was used, and how representative it is.",
    "Upload & Audit", _check_data_sources)
_EV_OUTCOME = Evidence(
    (_S("data_config", _P01), _S("dataset_profile", "utils/session_state.py")),
    "The outcome column, the task type and, for a classification, the class counts.",
    "The outcome's definition and time horizon, how and when it was assessed, why it "
    "was chosen, and whether it was assessed the same way across groups.",
    "Upload & Audit", _check_outcome)
_EV_MODEL = Evidence(
    (_P("training.models_trained", _P06), _P("training.hyperparameters", _P06),
     _P("training.cv_models_run", _P06)),
    "The models trained, how hyperparameters were set or tuned, class weighting, and "
    "the internal validation method.",
    "The reason for choosing each type of model.",
    "Train & Compare", _check_model_building)
_EV_MEASURES = Evidence(
    (_S("model_results", _P06), Record("output", "utils.paper_marks:open_test_set", _MARKS),
     _S("calibration_results", _RESULTS_UI), _S("baseline_results", _RESULTS_UI)),
    "The test-set measures of the models the test set was opened for, calibration "
    "where computed, and the baseline comparison.",
    "Why each measure and plot was chosen.",
    "Train & Compare (open the test set)", _check_measures)
_EV_COUNTS = Evidence(
    (_P("split.train_n", _P06), _P("split.test_n", _P06), _S("y_test", _P06)),
    "The participants in the training, validation and test sets and, for a binary "
    "outcome, the events in each.",
    "The number of outcome events in each analysis, where the app could not count "
    "them.",
    "Train & Compare", _check_counts)
_EV_PREDICTORS = Evidence(
    (_S("selected_features", _P04), _S("data_config", _P01)),
    "The names of the predictors in the final set.",
    "Each predictor's definition, how and when it was measured (with units), and any "
    "blinding.",
    "Upload & Audit", _check_predictors)
_EV_PERFORMANCE = Evidence(
    (_S("bootstrap_results", _RESULTS_UI), _S("model_results", _P06),
     Record("output", "utils.paper_marks:open_test_set", _MARKS)),
    "Bootstrap 95% confidence intervals on the test set for the models it was opened "
    "for.",
    "Performance in key subgroups (for example sociodemographic).",
    "Train & Compare (open the test set)", _check_performance_ci)

EVIDENCE: Dict[str, Evidence] = {
    "abstract": Evidence(
        (_S("latex_report", _P10), Record("output", "ml.latex_report:generate_latex_report", _P10)),
        "A structured abstract scaffold in the LaTeX draft, filled from the workflow.",
        "The abstract itself; the abstract table shows which facts the app holds.",
        "Report Export", _check_abstract),
    "study_design": _EV_DATA_SOURCES,
    "eligibility": Evidence(
        (_P("upload.cohort_column", _P01), _S("working_table_ledger", "utils/table_ledger.py")),
        "A restriction to one group, and the steps that removed rows, when the app "
        "applied them.",
        "The study's eligibility criteria.",
        "Upload & Audit", _check_eligibility, when_absent=YOURS),
    "data_preparation": Evidence(
        (_P("preprocessing.per_model", _P05), _S("data_audit", _P01),
         _S("working_table_ledger", "utils/table_ledger.py"), _P("upload.cleaning_actions", _P01)),
        "The upload audit, the cleaning and repair steps, and each model's preprocessing.",
        "Whether the checks and preprocessing were similar across sociodemographic groups.",
        "Preprocess (Build Pipelines)", _check_data_preparation),
    "outcome_defined": _EV_OUTCOME,
    "initial_predictors": Evidence(
        (_P("upload.feature_cols", _P01), _P("feature_engineering.n_features_created", _P03),
         _P("feature_selection.method", _P04)),
        "How many candidate predictors were chosen at upload, what was engineered, and "
        "any selection the app ran.",
        "Why those candidates (for example the literature, earlier models, or all "
        "available variables).",
        "Upload & Audit", _check_initial_predictors),
    "predictors_defined": _EV_PREDICTORS,
    "sample_size": Evidence(
        (_S("dataset_profile", "utils/session_state.py"),),
        "The number of rows with an outcome, events per candidate parameter for a "
        "classification, and the app's sufficiency rating.",
        "How the study size was arrived at, and any sample size calculation.",
        "Upload & Audit", _check_sample_size),
    "missing_data": Evidence(
        (_S("preprocessing_config_by_model", _P05), _S("dataset_profile", "utils/session_state.py"),
         Record("decision_log", "missing_data", "utils/session_state.py")),
        "Each model's imputation, missing-value indicators, how much was missing, and "
        "rows left out for having no outcome value.",
        "",
        "Preprocess (Build Pipelines)", _check_missing_data),
    "data_partitioning": Evidence(
        (_P("split.train_n", _P06), _S("test_lockbox", "utils/test_lockbox.py"),
         _P("training.cv_folds", _P06)),
        "The training, validation and test sets, how and with which seed they were "
        "drawn, and any cross-validation.",
        "",
        "Train & Compare", _check_partitioning),
    "predictor_handling": Evidence(
        (_P("preprocessing.per_model", _P05), _P("feature_engineering.transforms_applied", _P03)),
        "Each model's scaling, encoding, transformations, outlier treatment and PCA, and "
        "any engineered features.",
        "",
        "Preprocess (Build Pipelines)", _check_predictor_handling),
    "model_building": _EV_MODEL,
    "performance_measures": _EV_MEASURES,
    "class_imbalance": Evidence(
        (_P("training.class_weight_balanced", _P06), _S("data_config", _P01)),
        "Whether balanced class weights were used.",
        "Why, if a class-imbalance method was used.",
        "Train & Compare", _check_class_imbalance),
    "model_output": Evidence(
        (_P("training.models_trained", _P06), Record("output", "ml.eval:_threshold_labels", "ml/eval.py")),
        "What the models output and the threshold the app uses for class labels.",
        "Why this threshold, or the one you will use in practice.",
        "Train & Compare", _check_model_output),
    "training_vs_evaluation": Evidence(
        (_P("split.strategy", _P06), _P("external_validation.dataset_name", _P07)),
        "How the evaluation data were drawn, and what the import of any external data "
        "had to repair.",
        "Any differences in setting, eligibility, outcome or predictor definitions.",
        "Train & Compare", _check_training_vs_evaluation),
    "participant_flow": Evidence(
        (_S("flow_diagram", _P10), _S("dataset_profile", "utils/session_state.py")),
        "A flow diagram of records, exclusions, missing outcomes and the split.",
        "Follow-up time if relevant, and the numbers with and without the outcome in the "
        "diagram.",
        "Report Export (Generate Flow Diagram)", _check_flow),
    "table1": Evidence(
        (_S("manuscript_table1_df", _P10), _S("table1_df", "pages/02_EDA.py")),
        "Table 1: participant characteristics, sample size and missing values.",
        "Key dates, treatments, follow-up, and differences across key demographic groups.",
        "Report Export", _check_table1),
    "sample_counts": _EV_COUNTS,
    "full_model": Evidence(
        (_S("trained_models", _P06), Record("output", "pages/10_Report_Export.py:export_model_artifact", _P10),
         Record("decision_log", "full_model", "utils/insight_ledger.py")),
        "Each fitted model and its preprocessing pipeline as joblib objects in the export "
        "ZIP, and linear-model coefficients in the report.",
        "Where the model is available, any limits on access or reuse, and the formula of a "
        "regression model.",
        "Train & Compare", _check_full_model),
    "performance_ci": _EV_PERFORMANCE,
    "limitations": Evidence(
        (_S("insight_ledger", "utils/insight_ledger.py"),
         Record("output", "utils.insight_ledger:InsightLedger.discussion_points_for_manuscript",
                "utils/insight_ledger.py")),
        "The limitations the app recorded, as listed in the draft Discussion.",
        "Their effects on bias, statistical uncertainty and generalizability, and any "
        "others.",
        "Report Export", _check_limitations, when_absent=YOURS),
    # TRIPOD+AI for Abstracts: the same records; the abstract text is the researcher's.
    "abs_data_sources": _EV_DATA_SOURCES,
    "abs_outcome": _EV_OUTCOME,
    "abs_model": _EV_MODEL,
    "abs_measures": _EV_MEASURES,
    "abs_counts": _EV_COUNTS,
    "abs_predictors": _EV_PREDICTORS,
    "abs_performance": _EV_PERFORMANCE,
}

#: Items the decision log can certify, by a predicate over the entry's own record
#: (`utils.insight_ledger.TRIPOD_EVIDENCE`), when the session record is absent.
DECISION_LOG_KEYS = ("missing_data", "full_model")


# ── the checklist ────────────────────────────────────────────────────────────

@dataclass
class Row:
    item: Item
    status: str
    from_app: str = ""
    you_add: str = ""
    page: str = ""

    @property
    def counts_for_app(self) -> bool:
        return self.status in (COVERED, PARTLY, NOT_YET)


#: The abstract is the researcher's text even where every fact in it is recorded.
_ABSTRACT_YOU_ADD = "The abstract sentence, written from the facts the app holds."


def _status_for(item: Item, found: Optional[Found], ev: Optional[Evidence]) -> Row:
    if item.owner == RESEARCHER or ev is None:
        return Row(item, YOURS, you_add="All of it: the app cannot know this.")
    if found is None:
        if ev.when_absent == YOURS:
            return Row(item, YOURS, you_add="All of it: the app recorded nothing for "
                                            "this item in this session.")
        return Row(item, NOT_YET, from_app=f"Not recorded yet: {ev.where}.",
                   you_add=_ABSTRACT_YOU_ADD if item.checklist == ABSTRACT else ev.you_add)
    complete = item.owner == APP or (found.complete and item.checklist == MAIN)
    you_add = "" if complete else (found.you_add or ev.you_add
                                   or "Write it into your text.")
    if item.checklist == ABSTRACT:
        you_add = _ABSTRACT_YOU_ADD
    return Row(item, COVERED if complete else PARTLY, from_app=found.note,
               you_add=you_add, page=found.page)


def _from_decision_log(key: str, ledger: Any) -> Optional[Found]:
    if ledger is None or not hasattr(ledger, "get_tripod_evidence"):
        return None
    entry = ledger.get_tripod_evidence().get(key)
    if entry is None:
        return None
    from utils.insight_ledger import _page_to_step_name, name_empty_slots
    note = name_empty_slots(getattr(entry, "resolved_by", "") or "") or "Recorded in the decision log"
    page = _page_to_step_name(getattr(entry, "resolved_on_page", "")
                              or getattr(entry, "source_page", "")) or "Decision log"
    return Found(f"Decision log: {note}", complete=True, page=page)


class TRIPODTracker:
    """The TRIPOD+AI checklist for one session: what the app has, and what it lacks.

    Built from the session by `from_session`. `mark_complete` is kept for code
    that records an item by hand; it accepts only items the app can help with,
    because an item the app cannot know cannot be ticked by the app.
    """

    def __init__(self) -> None:
        self.found: Dict[str, Found] = {}

    @classmethod
    def from_session(cls, state: Mapping[str, Any], ledger: Any = None) -> "TRIPODTracker":
        tracker = cls()
        if ledger is None:
            ledger = state.get("insight_ledger")
        for key, ev in EVIDENCE.items():
            found = ev.check(state)
            if found is None and key in DECISION_LOG_KEYS:
                found = _from_decision_log(key, ledger)
            if found is not None:
                tracker.found[key] = found
        return tracker

    def mark_complete(self, auto_key: str, note: str = "", page_ref: str = "",
                      complete: bool = False) -> None:
        item = ITEMS_BY_KEY.get(auto_key)
        if item is None or item.owner == RESEARCHER:
            return
        self.found[auto_key] = Found(note or "Recorded by the app", complete, page_ref)

    def rows(self, checklist: Optional[str] = None) -> List[Row]:
        return [_status_for(i, self.found.get(i.key), EVIDENCE.get(i.key))
                for i in ITEMS if checklist is None or i.checklist == checklist]

    def status(self, auto_key: str) -> str:
        item = ITEMS_BY_KEY[auto_key]
        return _status_for(item, self.found.get(auto_key), EVIDENCE.get(auto_key)).status

    def get_progress(self) -> Tuple[int, int]:
        """(items with the app's part recorded, items the app can help with now).

        Items the app cannot know are not in either number: a percentage over
        all 65 items would score the app on funding statements and ethics
        approvals, and one over the app's items alone is what a tick means.
        """
        rows = [r for r in self.rows() if r.counts_for_app]
        return sum(1 for r in rows if r.status in (COVERED, PARTLY)), len(rows)

    def summary(self) -> Dict[str, int]:
        rows = self.rows()
        return {s: sum(1 for r in rows if r.status == s)
                for s in (COVERED, PARTLY, NOT_YET, YOURS)}

    def get_checklist_df(self, checklist: Optional[str] = None) -> pd.DataFrame:
        out = []
        for r in self.rows(checklist):
            out.append({
                "Checklist": r.item.checklist,
                "Item": r.item.id,
                "Section": r.item.section,
                "Topic": r.item.topic,
                "D/E": r.item.applies,
                "What to report": r.item.text,
                "Status": STATUS_LABELS[r.status],
                "From the app": r.from_app,
                "You add": r.you_add,
                "Page": r.page,
            })
        return pd.DataFrame(out)
