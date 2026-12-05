"""NarrativeEngine — End-to-end manuscript narrative pipeline.

Single entry point that reads from WorkflowProvenance + InsightLedger
and produces a complete, internally consistent manuscript draft.

Architecture:
    WorkflowProvenance (what happened) + InsightLedger (what was considered)
        ↓
    NarrativeEngine.generate() → ManuscriptDraft
        ↓
    ManuscriptDraft.to_markdown() / .to_latex()

This replaces the stitched-together approach where Report Export assembled
prose from 100+ scattered session_state reads.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from utils.workflow_provenance import WorkflowProvenance
from utils.insight_ledger import (
    InsightLedger, MODEL_DISPLAY_NAMES, _clean_for_manuscript,
    feature_selection_method_label,
)


#: How many ledger strengths / limitations the Discussion prints inline.
#:
#: These were bare `[:3]` and `[:5]` slices inside `_gen_discussion`. They are
#: named here because they are the app's own editorial caps and not a property
#: of the ledger — and because whatever is cut off is now COUNTED and disclosed
#: in the manuscript rather than dropped (`AUDIT-032`'s sibling).
_MAX_LEDGER_STRENGTHS = 3
_MAX_LEDGER_LIMITATIONS = 5


# ---------------------------------------------------------------------------
# Manuscript draft
# ---------------------------------------------------------------------------

@dataclass
class ManuscriptDraft:
    """Structured manuscript output with typed sections."""

    # Methods subsections (keyed by IMRAD convention)
    study_design: str = ""
    data_source_setting: str = ""
    fairness: str = ""
    ethical_approval: str = ""
    predictor_variables: str = ""
    missing_data: str = ""
    data_preprocessing: str = ""
    model_development: str = ""
    model_evaluation: str = ""
    explainability: str = ""
    sensitivity_analysis: str = ""
    statistical_validation: str = ""

    # Results section (IMRAD)
    results: str = ""

    # Discussion section (IMRAD)
    discussion: str = ""

    # Declarations: TRIPOD+AI items only the authors can supply.
    declarations: str = ""

    # Cross-cutting
    data_observations: str = ""  # from InsightLedger (resolved + acknowledged + strengths)
    software_environment: str = ""

    # Metadata
    warnings: List[str] = field(default_factory=list)
    completeness: Dict[str, bool] = field(default_factory=dict)

    @property
    def sections(self) -> Dict[str, str]:
        """All non-empty sections as an ordered dict."""
        ordered = [
            # Methods subsections
            ("Study Design", self.study_design),
            ("Data Source and Setting", self.data_source_setting),
            ("Predictor Variables", self.predictor_variables),
            ("Missing Data", self.missing_data),
            ("Data Preprocessing", self.data_preprocessing),
            ("Model Development", self.model_development),
            ("Model Evaluation", self.model_evaluation),
            ("Explainability", self.explainability),
            ("Fairness", self.fairness),
            ("Sensitivity Analysis", self.sensitivity_analysis),
            ("Statistical Validation", self.statistical_validation),
            ("Ethical Approval", self.ethical_approval),
            ("Data Observations", self.data_observations),
            ("Software Environment", self.software_environment),
        ]
        return {k: v for k, v in ordered if v.strip()}

    @property
    def all_sections(self) -> Dict[str, str]:
        """All sections including Results and Discussion, for full manuscript export."""
        ordered = [
            # Methods subsections
            ("Study Design", self.study_design),
            ("Data Source and Setting", self.data_source_setting),
            ("Predictor Variables", self.predictor_variables),
            ("Missing Data", self.missing_data),
            ("Data Preprocessing", self.data_preprocessing),
            ("Model Development", self.model_development),
            ("Model Evaluation", self.model_evaluation),
            ("Explainability", self.explainability),
            ("Fairness", self.fairness),
            ("Sensitivity Analysis", self.sensitivity_analysis),
            ("Statistical Validation", self.statistical_validation),
            ("Ethical Approval", self.ethical_approval),
            ("Data Observations", self.data_observations),
            ("Software Environment", self.software_environment),
            # Results and Discussion
            ("Results", self.results),
            ("Discussion", self.discussion),
            ("Declarations", self.declarations),
        ]
        return {k: v for k, v in ordered if v.strip()}

    #: The ownership contract shipped inside every draft. Methods/Results are
    #: compiled from recorded events; interpretation belongs to the authors.
    OWNERSHIP_PREAMBLE = (
        "> **How to read this draft.** The Methods and Results below are "
        "compiled from the recorded analysis workflow: every quantitative "
        "statement traces to a logged event (see the evidence map), and "
        "nothing is asserted that the pipeline did not record. Passages "
        "marked **[AUTHOR REQUIRED — …]** belong to the authors: "
        "interpretation, literature context, and claims of adequacy are "
        "yours, not the software's. Verify all compiled text before "
        "submission.\n"
    )

    def count_author_inputs(self) -> int:
        """Number of [AUTHOR REQUIRED — …] scaffolds awaiting the author.

        Counts section content only (not the ownership preamble, which
        mentions the marker while explaining it).
        """
        return sum(v.count("[AUTHOR REQUIRED") for v in self.all_sections.values())

    def to_markdown(self) -> str:
        """Render as markdown with subsection headers."""
        lines = [self.OWNERSHIP_PREAMBLE]

        # Methods section with subsections
        lines.append("## Methods\n")
        for title, content in self.sections.items():
            lines.append(f"### {title}\n")
            lines.append(content)
            lines.append("")

        # Results section (top-level)
        if self.results.strip():
            lines.append("## Results\n")
            lines.append(self.results)
            lines.append("")
        
        # Discussion section (top-level)
        if self.discussion.strip():
            lines.append("## Discussion\n")
            lines.append(self.discussion)
            lines.append("")

        # Declarations (top-level): the items only the authors can supply.
        if self.declarations.strip():
            lines.append("## Declarations\n")
            lines.append(self.declarations)
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _md_to_latex(text: str) -> str:
        """Convert markdown formatting to LaTeX equivalents.

        LaTeX specials are escaped FIRST, while the text is still plain prose
        with no commands in it — feature names like ``feat_0042`` and values
        like ``15%`` would otherwise break compilation (underscore = math
        mode, percent = comment). The bold/italic conversion runs after, so
        the commands it inserts stay intact.
        """
        import re
        for ch, rep in (('&', '\\&'), ('%', '\\%'), ('#', '\\#'), ('_', '\\_')):
            text = text.replace(ch, rep)
        # Bold **text** → \textbf{text}
        text = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', text)
        # Italic *text* → \textit{text}  (single asterisk, not inside bold)
        text = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'\\textit{\1}', text)
        text = text.replace('²', '$^2$')
        text = text.replace('×', '$\\times$')
        text = text.replace('−', '--')
        text = text.replace('–', '--')
        text = text.replace('—', '---')
        return text

    def to_latex(self) -> str:
        """Render as LaTeX subsections."""
        import re

        lines = [
            "% How to read this draft: Methods and Results are compiled from",
            "% the recorded analysis workflow — every quantitative statement",
            "% traces to a logged event. Passages marked [AUTHOR REQUIRED - ...]",
            "% belong to the authors. Verify all compiled text before submission.",
            "",
        ]

        # Methods section with subsections
        lines.append("\\section{Methods}\n")
        for title, content in self.sections.items():
            latex_title = title.replace("&", "\\&")
            lines.append(f"\\subsection{{{latex_title}}}")
            lines.append("")
            # Strip markdown headers from content (##, ###, etc.)
            content_cleaned = re.sub(r'^#+\s+.*$', '', content, flags=re.MULTILINE)
            content_cleaned = re.sub(r'\n\n\n+', '\n\n', content_cleaned).strip()
            lines.append(self._md_to_latex(content_cleaned))
            lines.append("")
        
        if self.warnings:
            lines.append("% Completeness warnings:")
            for w in self.warnings:
                lines.append(f"% NOTE: {w}")
            lines.append("")
        
        # Results section (top-level)
        if self.results.strip():
            lines.append("\\section{Results}\n")
            content_cleaned = re.sub(r'^#+\s+.*$', '', self.results, flags=re.MULTILINE)
            content_cleaned = re.sub(r'\n\n\n+', '\n\n', content_cleaned).strip()
            lines.append(self._md_to_latex(content_cleaned))
            lines.append("")
        
        # Discussion section (top-level)
        if self.discussion.strip():
            lines.append("\\section{Discussion}\n")
            # Convert ### headings to \subsection instead of stripping
            content_cleaned = self.discussion
            content_cleaned = re.sub(
                r'^###\s+(.+)$',
                lambda m: f"\\subsection{{{m.group(1).replace('&', chr(92) + '&')}}}",
                content_cleaned, flags=re.MULTILINE
            )
            content_cleaned = re.sub(r'^##\s+(.+)$',
                lambda m: f"\\subsection{{{m.group(1)}}}",
                content_cleaned, flags=re.MULTILINE
            )
            content_cleaned = re.sub(r'\n\n\n+', '\n\n', content_cleaned).strip()
            lines.append(self._md_to_latex(content_cleaned))
            lines.append("")
        
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Human-readable name mappings
# ---------------------------------------------------------------------------

_MODEL_NAMES: dict = {
    # `MODEL_DISPLAY_NAMES` now DERIVES from `ml.model_registry` (`GUIDED-124`),
    # so the aliases below must not re-override a key the registry carries —
    # `"lasso": "LASSO"` sat here and put this table back into disagreement
    # with the shelf for one model after the other twelve were reconciled.
    **MODEL_DISPLAY_NAMES,
    "xgb": "XGBoost (Gradient Boosting)",
    "lgbm": "LightGBM",
    "svm": "Support Vector Machine",
    "knn": "K-Nearest Neighbors",
    "logistic": "Logistic Regression",
    "dt": "Decision Tree",
}

_METRIC_NAMES: dict = {
    "RMSE": "root mean squared error (RMSE)",
    "MAE": "mean absolute error (MAE)",
    "R2": "coefficient of determination (R²)",
    "MedianAE": "median absolute error (MedAE)",
    "Accuracy": "accuracy",
    "F1": "F1 score",
    "AUC": "area under the ROC curve (AUC)",
    "Precision": "precision",
    "Recall": "recall",
}


# ---------------------------------------------------------------------------
# Scale/encoding label maps
# ---------------------------------------------------------------------------

_SCALE_LABELS = {
    "standard": "z-score standardization",
    "robust": "robust scaling (median/IQR)",
    "minmax": "min-max normalization",
    "none": None,
}

_ENC_LABELS = {
    "onehot": "one-hot encoding",
    "target": "target encoding",
    "ordinal": "ordinal encoding",
}

_TRANSFORM_LABELS = {
    "yeo-johnson": "Yeo-Johnson power transform",
    "box-cox": "Box-Cox power transform",
    "log1p": "log(1+x) transform",
    "none": None,
}


#: TRIPOD+AI items only the authors can supply, as clearly marked gaps. The
#: draft held no place for them, so a reader could take their absence for an
#: item the study had nothing to report on. Numbers follow the official
#: checklist (`ml.tripod_ai`).
AUTHOR_ONLY_ITEMS = {
    "data_source_setting": (
        "[INVESTIGATOR: for the Introduction, describe any known health inequalities "
        "between sociodemographic groups relevant to this outcome or its care (TRIPOD+AI "
        "3c).] [INVESTIGATOR: give the dates of the data: the start and end of participant "
        "accrual and, where relevant, of follow-up (TRIPOD+AI 5b).] [INVESTIGATOR: "
        "describe the setting: the type of care, the location and the number of centers "
        "(TRIPOD+AI 6a).] [INVESTIGATOR: describe any treatments the participants "
        "received and how they were handled in the analysis (TRIPOD+AI 6c).]"),
    "fairness": (
        "[INVESTIGATOR: describe any methods used to assess model fairness across "
        "sociodemographic groups, and why (TRIPOD+AI 14).]"),
    "ethical_approval": (
        "[INVESTIGATOR: name the ethics committee or review board, the approval number, "
        "and how informed consent was obtained or waived (TRIPOD+AI 17).]"),
    "declarations": (
        "**Funding.** [INVESTIGATOR: sources of funding and the funders' role (TRIPOD+AI "
        "18a).]\n\n"
        "**Conflicts of interest.** [INVESTIGATOR: declare any conflicts of interest and "
        "financial disclosures for all authors (TRIPOD+AI 18b).]\n\n"
        "**Protocol.** [INVESTIGATOR: where the study protocol can be accessed, or that "
        "none was prepared (TRIPOD+AI 18c).]\n\n"
        "**Registration.** [INVESTIGATOR: the study's registry and registration number, "
        "or that it was not registered (TRIPOD+AI 18d).]\n\n"
        "**Data sharing.** [INVESTIGATOR: the availability of the study data and how to "
        "request them (TRIPOD+AI 18e).]\n\n"
        "**Patient and public involvement.** [INVESTIGATOR: describe any involvement of "
        "patients or the public in the design, conduct, reporting, interpretation or "
        "dissemination of the study, or state that there was none (TRIPOD+AI 19).]"),
}


#: Said when no test set was sealed at upload (`test_set_sealed` False). "Any
#: ... run": the export does not know which target-aware steps the session ran,
#: so it names none as having happened.
_NO_SEAL_SENTENCE = (
    "No test set was sealed at upload: the test partition was drawn at Train & "
    "Compare, so any target-aware step run before it (exploratory target views, "
    "feature engineering, feature selection) saw the test rows, and the test-set "
    "results reported here cannot be called held-out performance.")
_NO_SEAL_LIMITATION = (
    "no test set was sealed at upload, so any target-aware step run before "
    "training saw the test rows; the test-set results cannot be called held-out "
    "performance and may be optimistically biased")


def _count_phrase(count: int, singular: str, plural: Optional[str] = None) -> str:
    """Return a count-aware noun phrase."""
    noun = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {noun}"


def _lockbox_open_count(ctx: Dict[str, Any]) -> Optional[int]:
    """How many times the sealed test set was scored against — or None.

    None means the question could not be answered here (a draft regenerated
    outside the session that produced it). None is not zero and is not one: a
    sentence claiming a single access must not be written from an absence.
    """
    value = ctx.get("lockbox_open_count")
    if value is None:
        try:
            from utils.test_lockbox import get_lockbox
            lb = get_lockbox()
            value = lb.get("opened_count") if lb else None
        except Exception:
            return None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _lockbox_cohort_access() -> Optional[str]:
    """How the sealed set was opened PER GROUP, or None when only one was.

    One seal is drawn on the whole study before any cohort exists, so two
    cohort runs open two disjoint halves of it. A bare "accessed 2 times" is
    the one reading that is wrong — it says the same rows were scored twice —
    and it is the reading a reviewer will take.
    """
    try:
        from utils.test_lockbox import (cohort_open_breakdown,
                                        opens_are_disjoint, opens_per_cohort)
    except Exception:
        return None
    per = opens_per_cohort()
    groups = list(per)
    # `opens_are_disjoint` is False as soon as the whole study was scored once.
    # That opening covers every sealed row, so it overlaps each group's slice
    # and this sentence — whose whole point is that the slices do not overlap —
    # would be false. The honest description of a mixed history is the plain
    # "accessed N times" warning, so fall through to it.
    if len(per) < 2 or not opens_are_disjoint():
        return None
    breakdown = cohort_open_breakdown()
    column = groups[0].split("=", 1)[0] if "=" in groups[0] else ""
    by = f" by {column}" if column else ""
    return (
        f"A single held-out set was drawn on the full study before it was "
        f"split{by}; each group was evaluated against its own disjoint slice "
        f"of that set, accessed {breakdown} time(s) respectively. Because the "
        f"groups were analyzed sequentially rather than declared in advance, "
        f"choices made for a later group could have followed an earlier "
        f"group's held-out results."
    )


def _retired_seal_clause() -> Optional[str]:
    """A previous held-out set existed and was opened, then replaced.

    Redrawing the seal resets its counter to zero, so without this the Methods
    would go back to claiming a single final evaluation of a study in which the
    first held-out set had already been scored against several times.
    """
    try:
        from utils.test_lockbox import retired_seals
    except Exception:
        return None
    retired = retired_seals()
    if not retired:
        return None
    prior = sum(int(r.get("opened_count") or 0) for r in retired)
    if prior <= 0:
        return None
    n = len(retired)
    return (
        f"{n} earlier held-out set{'' if n == 1 else 's'} "
        f"{'was' if n == 1 else 'were'} drawn and accessed {prior} "
        f"time{'' if prior == 1 else 's'} before being replaced during this "
        f"analysis, so the current set is not the only one these data have "
        f"been evaluated against."
    )


#: Keys a hypothesis-test record carries when the parametric/non-parametric
#: choice was made for it. Their presence is what marks two records of one
#: comparison — the assumption check's run and the author's override re-run.
_ASSUMPTION_CHOICE_KEYS = ("assumption_overridden", "assumption_basis", "parametric")


def _distinct_comparisons(tests: Any) -> List[Dict[str, Any]]:
    """One record per COMPARISON, not per test record written.

    `DRIVE8-20`. Page 09 records a test each time one is run, and re-running
    the same comparison under an author override writes a second record. The
    multiplicity sentence counted records, so *"No correction for multiple
    comparisons was applied across the 2 tests reported here"* described one
    comparison — glucose by gender — run two ways as if it were two findings.
    A multiplicity burden is the number of questions asked of the data; asking
    the same question with a different estimator does not add one.

    A record that carries the assumption-choice keys is identified by the
    comparison it is about, and the LAST such record wins — that is the one the
    page reports and the one whose p-value the author sees. Records without
    them keep their own identity: Shapiro-Wilk and Breusch-Pagan on the same
    residuals are two different nulls, not one comparison run twice.
    """
    if not tests:
        return []
    by_identity: Dict[Any, Dict[str, Any]] = {}
    for test in tests:
        if not isinstance(test, dict):
            continue
        variable = str(test.get("variable", "") or "")
        if variable and any(key in test for key in _ASSUMPTION_CHOICE_KEYS):
            identity: Any = ("comparison", variable)
        else:
            identity = ("test", str(test.get("test_name", "") or ""), variable)
        by_identity[identity] = test
    return list(by_identity.values())


def _oxford_join(items: List[str]) -> str:
    """Join a list for manuscript prose."""
    cleaned = [str(item).strip() for item in items if str(item).strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"


def _feature_selection_method_label(method: str) -> str:
    """Render feature-selection methods with manuscript-friendly names.

    One naming rule, held in `utils.insight_ledger` beside the model-key rule
    that used to overwrite it (`DRIVE-075`).
    """
    return feature_selection_method_label(method)


def _polish_data_observations_text(text: str) -> str:
    """Convert ledger-derived workflow notes into smoother manuscript prose."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    replacements = {
        "Workflow Observations: ": "",
        "Preprocessing Rationale: ": "",
        "Missing Data: ": "",
        "Model Development: ": "",
        "Explainability: ": "",
        "Sensitivity Analysis: ": "",
        "Statistical Validation: ": "",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)

    cleaned = re.sub(
        r"Large sample-to-feature ratio \(([^)]+)\) — plenty of data relative to complexity\.",
        r"The sample-to-feature ratio was \1, supporting model estimation relative to predictor dimensionality.",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"Pipelines built for (\d+) model\(s\): ([^.]+)\.",
        r"Preprocessing was tailored across \1 model families (\2).",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"Per-model preprocessing pipelines were configured for \d+ model\(s\)\.\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"Target is skewed \(([^)]+)\)\.",
        r"The outcome distribution was skewed (\1), which informed preprocessing choices.",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"Power transform \((.+?)\)\.",
        r"Power transformation was applied selectively by model family (\1).",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"Missing values were imputed with column medians in the \d+ model pipelines\.",
        "Missing values were handled with median imputation across model pipelines.",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"Missing values were imputed with column medians\.",
        "Missing values were handled with median imputation.",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"(?<!\.)\.\.(?!\.)", ".", cleaned)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# NarrativeEngine
# ---------------------------------------------------------------------------

class NarrativeEngine:
    """Generates manuscript narrative from WorkflowProvenance + InsightLedger.

    Usage:
        engine = NarrativeEngine(provenance, ledger)
        draft = engine.generate()
        print(draft.to_markdown())
    """

    def __init__(
        self,
        provenance: WorkflowProvenance,
        ledger: Optional[InsightLedger] = None,
        manuscript_context: Optional[Dict[str, Any]] = None,
    ):
        self.prov = provenance
        self.ledger = ledger
        self.ctx = provenance.get_methods_context()
        self.manuscript_context = dict(manuscript_context or {})
        self._apply_manuscript_context()
        # Normalize metric keys to title-case (e.g. "rmse" → "RMSE", "r2" → "R2")
        self._normalize_metrics()

    def generate(self) -> ManuscriptDraft:
        """Generate a complete manuscript draft from provenance + ledger."""
        draft = ManuscriptDraft()
        draft.completeness = self.prov.get_completeness()

        # Generate Methods subsections
        draft.study_design = self._gen_study_design()
        draft.predictor_variables = self._gen_predictor_variables()
        draft.missing_data = self._gen_missing_data()
        draft.data_preprocessing = self._gen_data_preprocessing()
        draft.model_development = self._gen_model_development()
        draft.model_evaluation = self._gen_model_evaluation()
        draft.explainability = self._gen_explainability()
        draft.sensitivity_analysis = self._gen_sensitivity_analysis()
        draft.statistical_validation = self._gen_statistical_validation()
        draft.data_observations = self._gen_data_observations()
        draft.software_environment = self._gen_software_environment()

        # TRIPOD+AI items only the authors know, as marked gaps
        draft.data_source_setting = AUTHOR_ONLY_ITEMS["data_source_setting"]
        draft.fairness = AUTHOR_ONLY_ITEMS["fairness"]
        draft.ethical_approval = AUTHOR_ONLY_ITEMS["ethical_approval"]
        draft.declarations = AUTHOR_ONLY_ITEMS["declarations"]

        # Generate Results and Discussion sections
        draft.results = self._gen_results()
        draft.discussion = self._gen_discussion()

        # Completeness warnings
        draft.warnings = self._check_completeness()

        return draft

    def generate_evidence_map(self) -> str:
        """Markdown table tracing each compiled draft section to its recorded
        sources.

        This is the artifact that makes 'compiled from the audit trail'
        checkable rather than a slogan: for every section, which workflow
        events supplied its facts and the key recorded values. Sections whose
        sources were never recorded say so — the draft omits them rather
        than inventing content.
        """
        ctx = self.ctx
        comp = self.prov.get_completeness()

        def _n(key):
            v = ctx.get(key)
            return v if v is not None else "—"

        rows: List[tuple] = []

        if comp.get("upload") or comp.get("split"):
            vals = (f"{_n('n_total')} observations; target `{ctx.get('target_name', '—')}` "
                    f"({ctx.get('task_type', '—')})")
            if comp.get("split"):
                vals += (f"; split {_n('n_train')}/{_n('n_val')}/{_n('n_test')} "
                         f"(strategy: {ctx.get('split_strategy', '—')}, "
                         f"seed {_n('random_seed')})")
            rows.append(("Study Design", "upload + split records", vals))
        else:
            rows.append(("Study Design", "NOT RECORDED", "section omitted or generic"))

        # The draft's own preamble points a reader HERE as the proof that every
        # quantitative statement traces to a logged event. An evidence map that
        # prints one group's N as the study's, with no row naming the filter, is
        # the one artifact that must not omit it.
        _up = getattr(self.prov, "upload", None)
        if _up is not None and getattr(_up, "cohort_column", ""):
            rows.append((
                "Sample Restriction", "cohort run record",
                f"analysis restricted to `{_up.cohort_column}` = "
                f"{_up.cohort_value} — {_up.cohort_n:,} of "
                f"{_up.study_n:,} in the study; every N above is this group's",
            ))

        if comp.get("feature_selection"):
            rows.append(("Predictor Variables", "feature-selection record",
                         f"{ctx.get('fs_method', '—')}: "
                         f"{_n('n_features_before_selection')} → "
                         f"{_n('n_features_after_selection')} predictors"))
        elif comp.get("upload"):
            rows.append(("Predictor Variables", "upload record",
                         f"{_n('n_features_original')} predictors (no selection recorded)"))
        else:
            rows.append(("Predictor Variables", "NOT RECORDED", "section omitted or generic"))

        if comp.get("preprocessing"):
            models_cfg = ctx.get("models_configured") or []
            rows.append(("Missing Data / Preprocessing", "per-model preprocessing configs",
                         f"{len(models_cfg)} model pipeline(s): "
                         f"{', '.join(models_cfg) if models_cfg else '—'}"))
        else:
            rows.append(("Missing Data / Preprocessing", "NOT RECORDED",
                         "section omitted or generic"))

        if ctx.get("coach_headline") or ctx.get("coach_picks"):
            _n_picks = len(ctx.get("coach_picks") or [])
            rows.append(("Model Development — shortlist rationale", "coach record",
                         f"{_n_picks} shortlisted pick(s); "
                         f"{'probe: ' + ctx.get('coach_probe_summary') if ctx.get('coach_probe_summary') else 'shape-based rationale'}"))

        if comp.get("training"):
            models = ctx.get("models_trained") or []
            rows.append(("Model Development / Evaluation", "training record",
                         f"{len(models)} model(s): {', '.join(models) if models else '—'}; "
                         f"primary: {ctx.get('primary_model') or '—'}; "
                         f"CV: {'yes' if ctx.get('use_cv') else 'no'}"))
            rows.append(("Results", "recorded per-model metrics",
                         f"metrics for {len(ctx.get('metrics_by_model') or {})} model(s)"))
        else:
            rows.append(("Model Development / Evaluation", "NOT RECORDED",
                         "section omitted or generic"))
            rows.append(("Results", "NOT RECORDED", "section omitted"))

        if comp.get("sensitivity"):
            rows.append(("Sensitivity Analysis", "sensitivity record",
                         "seed stability / feature dropout as recorded"))
        if comp.get("statistical_validation"):
            # `DRIVE-074` / D9-05. TWO UNIVERSES, BOTH NAMED. The multiplicity
            # sentence counts distinct COMPARISONS (`_distinct_comparisons`) —
            # a comparison re-run under an author override is one question asked
            # once — while this row counted RECORDS, so the draft said "the 1
            # test reported here" beside an evidence row reading "2 test(s)" and
            # neither said which it meant.
            _recorded_tests = ctx.get('statistical_tests') or []
            _comparisons = _distinct_comparisons(_recorded_tests)
            rows.append(("Statistical Validation", "statistical-test record",
                         f"{_count_phrase(len(_recorded_tests), 'recorded test run')} over "
                         f"{_count_phrase(len(_comparisons), 'distinct comparison')}"))

        if self.ledger is not None and len(self.ledger) > 0:
            contributing = sorted(
                i.id for i in self.ledger.insights
                if i.id.startswith("eda_opportunity_") or i.acknowledged or not i.resolved
            )
            rows.append(("Data Observations & Strengths/Limitations", "insight ledger",
                         f"{len(contributing)} contributing insight(s): "
                         f"{', '.join(contributing[:8])}"
                         f"{' …' if len(contributing) > 8 else ''}"))

        rows.append(("Discussion — interpretation, prior work, implications",
                     "AUTHOR", "author-owned; evidence-citing scaffolds only"))

        lines = [
            "# Evidence Map",
            "",
            "Every compiled section of the draft traces to recorded workflow "
            "events. \"NOT RECORDED\" means the pipeline holds no evidence for "
            "that section — the draft omits it rather than inventing it.",
            "",
            "| Draft section | Compiled from | Recorded values |",
            "|---|---|---|",
        ]
        for section, source, vals in rows:
            lines.append(f"| {section} | {source} | {vals} |")
        return "\n".join(lines) + "\n"

    # -- Section generators --------------------------------------------------

    def _apply_manuscript_context(self) -> None:
        """Overlay frozen export facts onto provenance-derived context when provided."""
        if not self.manuscript_context:
            return

        selected_results = self.manuscript_context.get("selected_model_results") or {}
        if selected_results:
            frozen_metrics = {}
            for model_key, payload in selected_results.items():
                if isinstance(payload, dict) and isinstance(payload.get("metrics"), dict):
                    frozen_metrics[model_key] = dict(payload["metrics"])
                elif isinstance(payload, dict):
                    frozen_metrics[model_key] = dict(payload)
            # The bootstrap intervals the LaTeX table prints, attached as the
            # `<metric>_ci_lower/_ci_upper` keys Model Evaluation and Results
            # look for. Those keys were never written, so the Markdown draft
            # reported every test-set number without its interval.
            _boot_all = self.manuscript_context.get("selected_bootstrap_results") or {}
            for model_key, mdict in frozen_metrics.items():
                boot = _boot_all.get(model_key) or {}
                for metric in [k for k in list(mdict) if not k.endswith(("_ci_lower", "_ci_upper"))]:
                    b = boot.get(metric) or boot.get({"ROC-AUC": "AUC"}.get(metric, metric))
                    lo = getattr(b, "ci_lower", None) if b is not None else None
                    hi = getattr(b, "ci_upper", None) if b is not None else None
                    if isinstance(b, dict):
                        lo, hi = b.get("ci_lower"), b.get("ci_upper")
                    if lo is not None and hi is not None:
                        mdict[f"{metric}_ci_lower"] = float(lo)
                        mdict[f"{metric}_ci_upper"] = float(hi)
            if frozen_metrics:
                # Scores only for the models the test set was opened for
                # (`MINE-027` below); the list of models TRAINED is not this
                # dict's keys. Overwriting it here made "the following model
                # candidates were trained" name one of four.
                self.ctx["metrics_by_model"] = frozen_metrics
                if not self.ctx.get("models_trained"):
                    self.ctx["models_trained"] = list(frozen_metrics.keys())
            # `MINE-027`: kept OUT of metrics_by_model on purpose — that dict is
            # iterated as scores. The N the metrics were computed on travels in
            # its own slot and is stated in prose.
            _disclosures = {
                key: payload["test_scoring"]
                for key, payload in selected_results.items()
                if isinstance(payload, dict) and payload.get("test_scoring")
            }
            if _disclosures:
                self.ctx["scoring_disclosure_by_model"] = _disclosures
            # `AUDIT-026`, the primary export path's second source of the same
            # fact. `record_training` carries `cv_models_run` only for runs
            # trained after that field existed; every other run reaches this
            # composer with the CHECKBOX (`use_cv`, `cv_folds`) and nothing
            # else, and the Methods section then either asserts a fold loop
            # that may never have run or declines to say anything about it.
            #
            # The frozen export results answer it: `pages/06:1502` writes
            # `cv_results` for every trained model — the scores when a fold
            # loop ran, `None` when it did not (`:1455` excludes the neural
            # network; `:1489` swallows a CV exception) — and `pages/10:484`
            # hands those same dicts here as `selected_model_results`.
            #
            # KEY PRESENCE, not truthiness, is the gate. A payload that never
            # mentions `cv_results` has said nothing about cross-validation,
            # and reading "no model was cross-validated" out of that would be
            # the row's own mistake pointed the other way — an assertion built
            # from a silence. `None` survives instead, and the composer's
            # unknown branch states the silence.
            _spoke_about_cv = [
                key for key, payload in selected_results.items()
                if isinstance(payload, dict) and "cv_results" in payload
            ]
            if self.ctx.get("cv_models_run") is None and _spoke_about_cv:
                self.ctx["cv_models_run"] = [
                    key for key in _spoke_about_cv
                    if selected_results[key].get("cv_results")
                ]

        # Every model trained, as the export recorded it. Preferred to the
        # provenance list only because it is the same session's later word.
        _trained = self.manuscript_context.get("models_trained")
        if _trained:
            self.ctx["models_trained"] = list(_trained)

        manuscript_primary = (
            self.manuscript_context.get("manuscript_primary_model")
        )
        if manuscript_primary:
            self.ctx["primary_model"] = manuscript_primary
        elif "manuscript_primary_model" in self.manuscript_context:
            self.ctx["primary_model"] = ""

        best_model_by_metric = self.manuscript_context.get("best_model_by_metric")
        if best_model_by_metric:
            self.ctx["best_model_by_metric"] = best_model_by_metric

        # The test-set headline each reported model gets, composed by the export
        # from the full result (`ml.headline_metrics`): for classification the
        # AUC with its interval and the calibration pair first, then F1 and
        # accuracy at the 0.5 threshold, as Train & Compare shows them.
        if self.manuscript_context.get("test_headline_by_model"):
            self.ctx["test_headline_by_model"] = dict(
                self.manuscript_context["test_headline_by_model"])

        # Why no primary model was named, when none was: the export knows which
        # models were marked for the paper and whether the marked ones tied on
        # the metric that ranks them. Absent keys stay absent, so a caller that
        # says nothing about marks gets no claim about them.
        if "models_marked" in self.manuscript_context:
            self.ctx["models_marked"] = list(
                self.manuscript_context.get("models_marked") or [])
        if self.manuscript_context.get("primary_tied"):
            self.ctx["primary_tied"] = list(self.manuscript_context["primary_tied"])
            self.ctx["primary_tie_criterion"] = str(
                self.manuscript_context.get("primary_tie_criterion") or "")

        best_metric_name = self.manuscript_context.get("best_metric_name")
        if best_metric_name:
            from ml.holdout_selection import criterion_phrase

            self.ctx["best_metric_name"] = best_metric_name
            primary_criteria = self.manuscript_context.get("primary_selection_criteria")
            if primary_criteria or "selected_on_holdout" in self.manuscript_context:
                # K7 (D14). Classic's export names a model marked for the paper
                # as primary, ranked on the unseen rows when several were marked
                # (`utils.paper_marks.export_primary`), and says why. The test
                # set chose nothing, and the context says so.
                if primary_criteria:
                    self.ctx["selection_criteria"] = primary_criteria
                self.ctx["selected_on_holdout"] = bool(
                    self.manuscript_context.get("selected_on_holdout", False))
            else:
                # `AUDIT-030`. A caller that ranked the models on the held-out
                # set itself and says only on which metric: the criterion names
                # that set, and the selection is the argmax over held-out scores.
                self.ctx["selection_criteria"] = criterion_phrase(best_metric_name)
                self.ctx["selected_on_holdout"] = True

        population_counts = self.manuscript_context.get("population_counts") or {}
        if population_counts:
            upload_total = population_counts.get("upload_total")
            analysis_total = population_counts.get("analysis_total")
            if upload_total is not None:
                self.ctx["n_upload_total"] = upload_total
            if analysis_total is not None:
                self.ctx["n_analysis_total"] = analysis_total
                self.ctx["n_total"] = analysis_total

        feature_counts = self.manuscript_context.get("feature_counts") or {}
        if feature_counts:
            if feature_counts.get("original") is not None:
                self.ctx["n_features_original"] = feature_counts.get("original")
            if feature_counts.get("candidate") is not None:
                self.ctx["n_features_before_selection"] = feature_counts.get("candidate")
            if feature_counts.get("selected") is not None:
                self.ctx["n_features_after_selection"] = feature_counts.get("selected")
            if feature_counts.get("engineered") is not None:
                self.ctx["n_engineered"] = feature_counts.get("engineered")
            # `DRIVE-072`. The screening step's own denominator and its result,
            # which are NOT the modeling set: the methods ranked `n_ranked`
            # columns, agreed on `n_ranked_kept`, and `n_carried_unranked`
            # predictors reached the model without being ranked at all.
            for _key, _ctx_key in (("ranked", "n_ranked"),
                                   ("ranked_kept", "n_ranked_kept"),
                                   ("carried_unranked", "n_carried_unranked")):
                if feature_counts.get(_key) is not None:
                    self.ctx[_ctx_key] = feature_counts.get(_key)

        frozen_feature_names = self.manuscript_context.get("feature_names_for_manuscript") or []
        if frozen_feature_names:
            self.ctx["feature_cols"] = list(frozen_feature_names)
            self.ctx["features_kept"] = list(frozen_feature_names)

        target_stats = self.manuscript_context.get("target_stats") or {}
        if target_stats:
            self.ctx["target_stats"] = dict(target_stats)

        top_features = self.manuscript_context.get("top_features") or []
        if top_features:
            self.ctx["top_features"] = list(top_features)

        if self.manuscript_context.get("exploratory_mode"):
            self.ctx["exploratory_mode"] = True

        # Whether a test set was sealed at upload. Without one, the test rows
        # were drawn at Train & Compare, so any target-aware step run before
        # that saw them, and nothing scored on them can be called held-out.
        if "test_set_sealed" in self.manuscript_context:
            self.ctx["test_set_sealed"] = bool(self.manuscript_context["test_set_sealed"])

    def _gen_study_design(self) -> str:
        """Study design: task type, sample size, split strategy."""
        parts = []

        task_type = self.ctx.get("task_type", "")
        n_total = self.ctx.get("n_analysis_total") or self.ctx.get("n_total", 0)
        n_upload_total = self.ctx.get("n_upload_total", 0)
        target = self.ctx.get("target_name", "")

        if task_type and n_total:
            # The cohort with its partition (owner decision, Dec 2026). The
            # split is quoted only when its three counts add up to this N.
            from ml.sample_size_claim import cohort_partition_phrase
            _split_n = self.prov.split
            _cohort_phrase = cohort_partition_phrase(
                n_total,
                test_n=getattr(_split_n, "test_n", None),
                train_n=getattr(_split_n, "train_n", None),
                val_n=getattr(_split_n, "val_n", None))
            parts.append(
                f"A {task_type} analysis was performed on {_cohort_phrase}."
            )
            # Immediately, not in a footnote: without it this N reads as the
            # study population when it is one group's.
            from utils.workflow_provenance import cohort_restriction_sentence
            _restriction = cohort_restriction_sentence()
            if _restriction:
                parts.append(_restriction)
        if target:
            parts.append(f"The outcome variable was {target}.")
            if task_type == "classification":
                from ml.event_class import event_sentence
                _event = event_sentence(target)
                if _event:
                    parts.append(_event)

        # Split strategy
        split_prov = self.prov.split
        if split_prov:
            strategy = split_prov.strategy
            n_train = split_prov.train_n
            n_val = split_prov.val_n
            n_test = split_prov.test_n
            seed = split_prov.random_seed
            n_analysis_total = n_train + n_val + n_test
            counts_reconciled = False

            # Reconcile upload-vs-analysis population before describing the split.
            if n_upload_total and n_analysis_total and n_upload_total > n_analysis_total:
                lo_pct = round(split_prov.target_trim_lower * 100)
                hi_pct = round((1.0 - split_prov.target_trim_upper) * 100)
                if split_prov.target_trim_enabled and (lo_pct > 0 or hi_pct > 0):
                    trim_parts = []
                    if lo_pct > 0:
                        trim_parts.append(f"the lower {lo_pct}%")
                    if hi_pct > 0:
                        trim_parts.append(f"the upper {hi_pct}%")
                    parts.append(
                        f"Of {n_upload_total:,} available observations, "
                        f"{n_analysis_total:,} remained for analysis after trimming "
                        f"{' and '.join(trim_parts)} of the target distribution prior to splitting."
                    )
                elif split_prov.target_trim_enabled:
                    parts.append(
                        f"Of {n_upload_total:,} available observations, "
                        f"{n_analysis_total:,} remained for analysis after target trimming "
                        f"was applied prior to splitting."
                    )
                else:
                    parts.append(
                        f"Of {n_upload_total:,} available observations, "
                        f"{n_analysis_total:,} remained for analysis after exclusion criteria "
                        f"were applied prior to splitting."
                    )
                counts_reconciled = True

            # Target trimming — mention BEFORE the split description when counts are unchanged.
            if split_prov.target_trim_enabled and not counts_reconciled:
                lo_pct = round(split_prov.target_trim_lower * 100)
                hi_pct = round((1.0 - split_prov.target_trim_upper) * 100)
                if lo_pct > 0 or hi_pct > 0:
                    trim_parts = []
                    if lo_pct > 0:
                        trim_parts.append(f"lower {lo_pct}%")
                    if hi_pct > 0:
                        trim_parts.append(f"upper {hi_pct}%")
                    parts.append(
                        f"Extreme target values were removed prior to splitting "
                        f"(trimmed {' and '.join(trim_parts)} of the target distribution)."
                    )
                else:
                    parts.append(
                        "Target variable trimming was applied prior to splitting."
                    )
            # Split description
            if n_train > 0 and n_test > 0:
                # Recompute percentages from actual n values (not stored pct fields)
                total = n_train + n_val + n_test
                train_pct = round(n_train / total * 100)
                val_pct = round(n_val / total * 100) if n_val else 0
                test_pct = round(n_test / total * 100)

                split_desc = f"{strategy} " if strategy else ""
                if n_val > 0:
                    parts.append(
                        f"Data were partitioned using a {split_desc}split into training "
                        f"(n={n_train:,}, {train_pct}%), validation (n={n_val:,}, {val_pct}%), "
                        f"and test (n={n_test:,}, {test_pct}%) sets (random seed={seed})."
                    )
                else:
                    parts.append(
                        f"Data were partitioned using a {split_desc}split into training "
                        f"(n={n_train:,}, {train_pct}%) and test (n={n_test:,}, {test_pct}%) "
                        f"sets (random seed={seed})."
                    )

            # The outcome events in each partition (TRIPOD+AI 21), as the export
            # counted them for a two-class outcome. The checklist reported them
            # from the same arrays and the draft never did.
            events = self.manuscript_context.get("events_by_partition") or {}
            if events.get("counts"):
                _ev = events["counts"]
                parts.append(
                    f"Outcome events ({events.get('event') or 'the event class'}) numbered "
                    + _oxford_join([f"{int(n):,} in the {k} set" for k, n in _ev.items()])
                    + ".")

            # Target transform
            target_transform = split_prov.target_transform
            if target_transform and target_transform != "none":
                label = _TRANSFORM_LABELS.get(target_transform, target_transform)
                parts.append(
                    f"The target variable was transformed using {label} "
                    f"prior to model training; predictions were back-transformed for evaluation."
                )

        # Data cleaning
        cleaning = self.ctx.get("cleaning_actions", [])
        if cleaning:
            total_removed = sum(
                a.get("rows_before", 0) - a.get("rows_after", 0)
                for a in cleaning
            )
            parts.append(
                f"Prior to analysis, {len(cleaning)} data cleaning operations were performed"
                f"{f', removing {total_removed:,} observations' if total_removed > 0 else ''}."
            )

        if self.ctx.get("test_set_sealed") is False and not self.ctx.get("exploratory_mode"):
            parts.append(_NO_SEAL_SENTENCE)

        # The quarantine timing is the study design's strongest methodological
        # guarantee — state it explicitly when the lockbox governed the run.
        if not self.ctx.get("exploratory_mode") and self.ledger is not None:
            try:
                _lb_ins = self.ledger.get("upload_test_lockbox")
            except Exception:
                _lb_ins = None
            if _lb_ins is not None and _lb_ins.resolved:
                _p = (_lb_ins.resolution_details or {}).get("params", {})
                _frac = _p.get("fraction")
                _frozen = (
                    "The held-out test set"
                    + (f" ({_frac:.0%} of eligible observations)" if _frac else "")
                    + " was frozen at data upload, before any feature engineering "
                    "or feature selection"
                )
                # "Accessed only for the final evaluation" is a claim about a
                # COUNT, and it was generated from a resolution recorded at
                # upload — before anything had been accessed at all. The count
                # is now measured; the sentence may only make the claim the
                # count supports (`SWEEP-008`).
                _opens = _lockbox_open_count(self.ctx)
                _per_group = _lockbox_cohort_access()
                if _per_group is not None:
                    # Cohort runs open disjoint slices. The count is stated per
                    # group, because the study total describes no single
                    # evaluation and reads as repeated scoring of one set.
                    parts.append(_frozen + ". " + _per_group)
                elif _opens is not None and _opens > 1:
                    parts.append(
                        _frozen + f", and was accessed {_opens} times during "
                        "model development. Because model, preprocessing or "
                        "feature choices could follow each access, the reported "
                        "held-out performance is not a single untouched "
                        "evaluation and may be optimistically biased."
                    )
                elif _opens == 1:
                    parts.append(_frozen + ", and was accessed only for the "
                                           "final evaluation.")
                else:
                    # No count available (a draft regenerated outside the
                    # session that produced it), or nothing scored yet. State
                    # the freeze, which is recorded, and claim nothing about
                    # how often it was opened.
                    parts.append(_frozen + ".")

                # A seal that was replaced took its counter to zero with it.
                # Whatever the sentence above claims about the CURRENT set, it
                # is not the whole access history unless this is said too.
                _retired = _retired_seal_clause()
                if _retired is not None:
                    parts.append(_retired)

        return " ".join(parts)

    def _gen_predictor_variables(self) -> str:
        """Predictor variables: feature counts, engineering, selection."""
        parts = []

        n_original = self.ctx.get("n_features_original", 0)
        features = self.ctx.get("features_kept") or self.ctx.get("feature_cols", [])
        n_final = len(features) if features else 0
        n_before_sel = self.ctx.get("n_features_before_selection", 0)
        # ZERO IS A REAL COUNT; ABSENCE IS None. `n_features_after_selection`
        # was read with a `0` default and then `n_after_sel or n_final` — so a
        # selection that retained NOTHING fell through to the pre-selection list
        # and the paragraph drafted "All 27 candidate predictors were retained
        # for final modeling", the false-consensus sentence by a second route.
        # Same discipline as `_lockbox_open_count` above (`DRIVE8-21`).
        n_after_sel = self.ctx.get("n_features_after_selection")
        n_engineered = self.ctx.get("n_engineered", 0)
        engineered_candidate_count = (n_original + n_engineered) if n_original else 0
        candidate_count = max(n_before_sel or 0, engineered_candidate_count or 0)
        if not candidate_count:
            candidate_count = engineered_candidate_count or n_before_sel or 0
        final_count = n_after_sel if n_after_sel is not None else n_final

        # Feature engineering
        transforms = self.ctx.get("engineering_transforms", [])
        if transforms:
            creation_verb = "was" if n_engineered == 1 else "were"
            parts.append(
                f"Feature engineering was performed: {', '.join(transforms)}. "
                f"{_count_phrase(n_engineered, 'engineered feature')} {creation_verb} created."
            )

        fs_method = self.ctx.get("fs_method", "")
        consensus_methods = [
            _feature_selection_method_label(method)
            for method in (self.ctx.get("fs_consensus_methods") or [])
        ]
        consensus_phrase = _oxford_join(consensus_methods)

        # A RECORDED ZERO IS A RESULT, and it is stated rather than routed
        # around. Every sentence below describes a predictor set that exists;
        # with none, the funnel, the selection detail and the final list would
        # all be about a set the run never produced.
        if n_after_sel == 0:
            # The denominator is the SELECTION step's own — the columns it
            # screened — not the study-wide candidate count.
            _screened = n_before_sel or candidate_count or n_original
            parts.append(
                f"Feature selection retained none of the "
                f"{_count_phrase(_screened, 'candidate predictor')} it screened, "
                f"so no selected predictor set was produced."
            )
            return " ".join(parts)

        # Feature funnel narrative
        #
        # `DRIVE8-21`. The two FE branches used to fire on `candidate_count !=
        # n_original`, and `candidate_count` comes from the SELECTION record's
        # `n_features_before` — the columns selection could rank, not columns
        # engineering made. On a run where page 03 was skipped that asserted a
        # stage the provenance has no record of. An engineered count is the
        # only evidence of one.
        from ml.publication import feature_engineering_ran
        _fe_ran = (bool(transforms) or (n_engineered or 0) > 0
                   or feature_engineering_ran(
                       self.manuscript_context.get("feature_counts")))
        if n_original and final_count:
            if (candidate_count and candidate_count != n_original
                    and final_count != candidate_count and _fe_ran):
                added_count = max(candidate_count - n_original, 0)
                parts.append(
                    f"The raw dataset contained {n_original} predictor variables. "
                    f"Feature engineering added {added_count} predictor variables, yielding {candidate_count} candidate predictors."
                )
            elif candidate_count and candidate_count != n_original and _fe_ran:
                parts.append(
                    f"The raw dataset contained {n_original} predictor variables. "
                    f"Feature engineering yielded {candidate_count} candidate predictors, "
                    f"all of which were retained for final modeling."
                )
            elif final_count != n_original:
                parts.append(
                    f"The workflow began with {n_original} predictor variables and retained "
                    f"{final_count} predictors for final modeling."
                )
            else:
                parts.append(f"All {final_count} candidate predictors were retained for final modeling.")

        # Feature selection detail
        #
        # `DRIVE-072`. THE SCREENING AND THE APPLY ARE TWO FACTS. The methods
        # rank the columns they can rank — on a classification run the numeric
        # ones — and the applied set is that agreement plus whatever was carried
        # through unranked. Where the record holds both, the sentence states
        # both, so the reduction it reports is the one a reader can reconcile
        # against the selection page and the Evidence Map.
        _ranked = self.ctx.get("n_ranked")
        _ranked_kept = self.ctx.get("n_ranked_kept")
        _carried = self.ctx.get("n_carried_unranked")
        _screening_reconciles = (
            _ranked is not None and _ranked_kept is not None
            and _carried is not None
            and (_ranked_kept + _carried) == final_count
        )
        if fs_method and final_count:
            if _screening_reconciles and candidate_count and candidate_count != final_count:
                _lead = (f"Consensus feature selection across {consensus_phrase}"
                         if fs_method == "consensus" and consensus_phrase
                         else f"Feature selection using {fs_method}")
                parts.append(
                    f"{_lead} ranked "
                    f"{_count_phrase(_ranked, 'candidate predictor')} and retained "
                    f"{_ranked_kept}; with "
                    f"{_count_phrase(_carried, 'non-ranked predictor')} carried "
                    f"through, the predictor set was reduced from "
                    f"{candidate_count} to {final_count} for final modeling."
                )
            elif candidate_count == final_count:
                parts.append(
                    (
                        f"Consensus feature selection across {consensus_phrase} retained all {final_count} candidate predictors."
                        if fs_method == "consensus" and consensus_phrase
                        else f"Feature selection was performed using {fs_method}, and all {final_count} candidate predictors were retained."
                    )
                )
            elif candidate_count:
                parts.append(
                    (
                        f"Consensus feature selection across {consensus_phrase} reduced the candidate set from {candidate_count} to {final_count} predictors for final modeling."
                        if fs_method == "consensus" and consensus_phrase
                        else f"Feature selection was performed using {fs_method}, reducing the feature set from {candidate_count} to {final_count} predictors for final modeling."
                    )
                )

        # Stability selection as what it is: Meinshausen-Bühlmann, with q, the
        # cutoff and the error bound the run used (`ml.publication`). The
        # paragraph named it among the consensus methods and said nothing more.
        # Exact method keys, compared as a set (not a substring test).
        _raw_methods = {str(m).strip().lower() for m in
                        (self.ctx.get("fs_consensus_methods") or [])}
        if fs_method and _raw_methods & {"stability", "stability_selection"}:
            from ml.publication import stability_methods_sentence
            _params = None
            for _entry in (self._logged_steps().get("Feature Selection") or []):
                if (_entry.get("details") or {}).get("stability"):
                    _params = _entry["details"]["stability"]
            parts.append(stability_methods_sentence(_params).strip())
        # With three or more outcome classes the LASSO has one coefficient row
        # per class, and a predictor any class uses is kept.
        if (fs_method and self.manuscript_context.get("lasso_any_class")
                and "lasso" in _raw_methods):
            parts.append("With three or more outcome classes, LASSO kept a predictor "
                         "when any class's coefficient for it was non-zero.")

        # Final feature count
        if n_final and n_final <= 15 and features:
            feat_list = ", ".join(features)
            parts.append(f"The final set of predictor variables included: {feat_list}.")
        elif n_final:
            parts.append("The full final predictor list is provided in Supplementary Table S1.")
        elif n_original:
            parts.append(f"The analysis began with {n_original} candidate predictors.")

        return " ".join(parts)

    def _borrowed_pipeline_note(self) -> str:
        """Models trained with another model's preprocessing, named.

        Training resolves `get_preprocessing_pipeline(key) or pipeline`, and
        that fallback is the FIRST prepared model's pipeline — so a model
        selected on Train & Compare but never prepared really is trained
        through another model's PCA or power transform. The methods section
        described only the prepared models, leaving a reader no way to know.
        """
        try:
            import streamlit as st
            by_model = st.session_state.get("preprocessing_pipelines_by_model") or {}
            built = set(st.session_state.get("preprocess_built_model_keys") or [])
            trained = set((st.session_state.get("model_results") or {}).keys())
            borrowers = sorted(m for m in trained if m not in built)
            if not borrowers or not by_model:
                return ""
            owner = "default" if "default" in by_model else next(iter(by_model))
            names = ", ".join(m.upper() for m in borrowers)
            if owner == "default":
                return f"{names} used the shared preprocessing pipeline."
            # One borrower is the common case, and the plural verb read as a
            # typo in an exported manuscript.
            was = "was" if len(borrowers) == 1 else "were"
            return (f"{names} had no preprocessing configured and {was} "
                    f"trained using the pipeline built for {owner.upper()}, "
                    f"including any transform chosen specifically for that "
                    f"model.")
        except Exception:
            return ""

    def _gen_missing_data(self) -> str:
        """Missing data handling."""
        pp = self.ctx.get("preprocessing_per_model", {})
        recorded = self.manuscript_context.get("missing_data_by_model") or {}
        if recorded:
            said = self._missing_data_from_pipelines(recorded)
            if said:
                return said
        if not pp:
            return ""

        # Get imputation method (should be shared across models)
        methods = set()
        for cfg in pp.values():
            imp = cfg.get("imputation", "")
            if imp:
                methods.add(imp)

        if not methods:
            return ""

        # Include feature-level missing data counts if available from provenance
        n_missing_features = self.ctx.get("n_features_with_missing", 0)
        n_total_features = self.ctx.get("n_features_original", 0) or len(
            self.ctx.get("feature_cols", [])
        )
        missing_pct_str = ""
        if n_missing_features and n_total_features:
            pct = round(n_missing_features / n_total_features * 100)
            missing_pct_str = (
                f" {n_missing_features} of {n_total_features} features "
                f"({pct}%) contained missing values."
            )
        elif n_missing_features:
            missing_pct_str = f" {n_missing_features} features contained missing values."

        if len(methods) == 1:
            method = next(iter(methods))
            return f"Missing values were handled using {method} imputation.{missing_pct_str}"
        else:
            method_list = ", ".join(sorted(methods))
            return (
                f"Missing values were handled using model-specific imputation strategies: "
                f"{method_list}.{missing_pct_str}"
            )

    def _missing_data_from_pipelines(self, recorded: Dict[str, Any]) -> str:
        """Imputation as each model's pipeline was built: numeric and categorical
        strategies and missing-value indicators. Read only `imputation`, the
        draft said "median imputation" and nothing about categorical columns or
        indicators."""
        _label = {"median": "the median", "mean": "the mean",
                  "constant": "a constant (0)", "iterative": "iterative imputation",
                  "most_frequent": "the most frequent category"}
        groups: Dict[tuple, List[str]] = {}
        for model_key, cfg in recorded.items():
            if not isinstance(cfg, dict):
                continue
            key = (str(cfg.get("numeric_imputation") or ""),
                   str(cfg.get("categorical_imputation") or ""),
                   bool(cfg.get("numeric_missing_indicators")))
            groups.setdefault(key, []).append(model_key)
        if not groups:
            return ""

        def _one(key) -> str:
            num, cat, ind = key
            bits = []
            if num:
                bits.append(f"numeric predictors with {_label.get(num, num)}")
            if cat:
                bits.append(f"categorical predictors with {_label.get(cat, cat)}")
            text = ("missing values were imputed within each model's preprocessing "
                    "pipeline, " + " and ".join(bits)) if bits else ""
            if ind:
                text += ("; an indicator column marking which values were missing "
                         "was added for each numeric predictor with missing values")
            return text

        parts = []
        if len(groups) == 1:
            said = _one(next(iter(groups)))
            if said:
                parts.append(said[0].upper() + said[1:] + ".")
        else:
            for key, models in groups.items():
                said = _one(key)
                if said:
                    names = _oxford_join([self._model_name(m) for m in models])
                    parts.append(f"For {names}, {said}.")
        n_missing = self.ctx.get("n_features_with_missing", 0)
        if n_missing:
            parts.append(f"{n_missing} features contained missing values.")
        return " ".join(parts)

    def _gen_data_preprocessing(self) -> str:
        """Data preprocessing: per-model pipeline description.

        This is the core differentiator — different models may get
        different preprocessing pipelines.
        """
        pp = self.ctx.get("preprocessing_per_model", {})
        differs = self.ctx.get("preprocessing_differs", False)

        if not pp:
            return ""

        parts = []

        # "All models" is a claim about every model TRAINED, but `pp` holds only
        # the models that were PREPARED. With a borrower in the run the sentence
        # was contradicted by the very next one, which named a model that had
        # none.
        _borrowed = self._borrowed_pipeline_note()
        _all = "The prepared models shared" if _borrowed else "All models shared"

        if not differs:
            # All models share preprocessing
            cfg = next(iter(pp.values()))
            sents = self._describe_preprocessing(cfg)
            if sents:
                parts.append(f"{_all} identical preprocessing: {'; '.join(sents)}.")
            else:
                parts.append(
                    "No additional preprocessing transformations were applied beyond imputation."
                )
        else:
            # Per-model preprocessing — the key differentiator
            parts.append(
                "Preprocessing was configured independently for each model family "
                "to respect different algorithmic assumptions:"
            )
            for model_key, cfg in pp.items():
                sents = self._describe_preprocessing(cfg)
                model_label = self._model_name(model_key)
                if sents:
                    parts.append(f"**{model_label}**: {'; '.join(sents)}.")
                else:
                    parts.append(
                        f"**{model_label}**: default preprocessing (no additional transformations)."
                    )

        # A model trained through ANOTHER model's pipeline is described here or
        # nowhere. Leaving it out let a methods section name every prepared
        # model's transforms while saying nothing about the model that borrowed
        # them — including a PCA a reader would need to know about to interpret
        # the explainability at all.
        if _borrowed:
            parts.append(_borrowed)

        return " ".join(parts)

    def _gen_model_development(self) -> str:
        """Model development: models trained, CV, hyperparameters."""
        parts = []

        models = self.ctx.get("models_trained", [])
        if not models:
            return ""

        models_str = ", ".join(self._model_name(m) for m in models)
        parts.append(
            f"The following model candidates were trained and compared: {models_str}."
        )
        _marked_sentence = self._marked_models_sentence()
        if _marked_sentence:
            parts.append(_marked_sentence)

        # Model-selection rationale (a TRIPOD reporting item) — compiled from
        # the coach's recorded reasoning rather than reconstructed from memory.
        # Only cited when the trained lineup actually overlaps the shortlist:
        # if the user ignored the coach, the Methods must not claim a
        # rationale that the model list visibly contradicts.
        coach_picks = self.ctx.get("coach_picks") or []
        _pick_keys = {p.get("model_key") for p in coach_picks if isinstance(p, dict)}
        _followed = bool(_pick_keys & set(models))
        coach_headline = (self.ctx.get("coach_headline") or "").strip()
        if coach_headline and _followed:
            _rationale = coach_headline.rstrip(".")
            # strip advisory emoji/prefixes from the UI register
            _rationale = _rationale.replace("⚠️ ", "").replace("Dominant constraint: ", "")
            parts.append(
                f"Candidate models were shortlisted from the dataset's "
                f"characteristics: {_rationale[0].lower() + _rationale[1:]}."
            )
        coach_probe = (self.ctx.get("coach_probe_summary") or "").strip()
        if coach_probe and _followed:
            parts.append(
                f"A preliminary cross-validated screen on the training data "
                f"informed this shortlist ({coach_probe}); screen scores were "
                f"advisory and are not reported as results."
            )

        # The GLM has no penalty, and the draft never said so beside a
        # "Logistic Regression" that has one (`models/glm.py`).
        if "glm" in models:
            parts.append(
                f"{self._model_name('glm')} was fitted without a penalty: "
                + ("unpenalized maximum-likelihood logistic regression."
                   if self.ctx.get("task_type") == "classification"
                   else "ordinary least squares."))

        # Hyperparameters — describe per model with human-readable prose
        hyperparams = self.ctx.get("hyperparameters", {})
        if hyperparams:
            hp_sentences = []
            for model_key, params in hyperparams.items():
                if not params:
                    continue
                model_label = self._model_name(model_key)
                hp_desc = self._describe_hyperparameters(model_key, params)
                if hp_desc:
                    hp_sentences.append(f"{model_label} was trained with {hp_desc}.")
            if hp_sentences:
                parts.extend(hp_sentences)

        # Cross-validation. `AUDIT-026`.
        #
        # This read the CHECKBOX — `use_cv and cv_folds` — and asserted that
        # k-fold cross-validation was the internal validation. The checkbox is
        # not the event: pages/06:1455 excludes the neural network from CV
        # outright, and :1489 catches a CV failure, warns, and continues with
        # `cv_results=None`. Train only the neural network with the box ticked
        # and this sentence claimed a design the run never performed — §A5.5
        # calls repeated k-fold acceptable and a single split "the weakest
        # option ... discouraged", so the false sentence described the
        # acceptable design and shipped the discouraged one.
        #
        # `cv_models_run` is recorded by `record_training` from the per-model
        # `cv_results`. `None` means the provenance predates that record and the
        # answer is genuinely unknown; it is NOT the same as the empty list,
        # which is a positive record that nothing was cross-validated.
        use_cv = self.ctx.get("use_cv", False)
        cv_folds = self.ctx.get("cv_folds")
        cv_models_run = self.ctx.get("cv_models_run")
        if use_cv and cv_folds:
            if cv_models_run is None:
                parts.append(
                    f"{cv_folds}-fold cross-validation was enabled in the "
                    f"training configuration; this record does not state "
                    f"whether it produced scores, so the internal validation "
                    f"reported here is the train/validation/test split above."
                )
            elif not cv_models_run:
                parts.append(
                    f"{cv_folds}-fold cross-validation was requested but "
                    f"produced results for no model, so model evaluation rests "
                    f"on the held-out split alone."
                )
            else:
                _ran = _oxford_join(
                    [self._model_name(m) for m in cv_models_run])
                parts.append(
                    f"{cv_folds}-fold cross-validation was used for evaluation "
                    f"of {_ran}."
                )
                _skipped = [m for m in models if m not in set(cv_models_run)]
                if _skipped:
                    parts.append(
                        f"It was not run for "
                        f"{_oxford_join([self._model_name(m) for m in _skipped])}, "
                        f"whose reported performance comes from the held-out "
                        f"split alone."
                    )
                # `MINE-027`, one level below `AUDIT-026`. `cv_models_run` is
                # built from the truthiness of `cv_results`, and a fold loop
                # that lost a fold leaves a truthy dict behind — so the sentence
                # above asserted a complete k-fold design for a run that did not
                # complete one. ml/publication.py states this too, but that
                # generator is the fallback; this is the one page 10 reaches
                # first and therefore the one a reader of the exported draft
                # actually sees.
                _cv_incomplete = self.ctx.get("cv_incomplete") or {}
                _partial = [(m, v) for m, v in _cv_incomplete.items()
                            if m in set(cv_models_run) and v and len(v) == 2]
                if _partial:
                    _txt = _oxford_join([
                        f"{self._model_name(m)} ({v[0]} of {v[1]} folds)"
                        for m, v in _partial
                    ])
                    _one = len(_partial) == 1
                    parts.append(
                        f"The fold loop did not complete for {_txt}: the "
                        f"remaining folds produced no score, so no "
                        f"cross-validated estimate is reported for "
                        f"{'that model' if _one else 'those models'} and "
                        f"{'its' if _one else 'their'} reported performance "
                        f"rests on the held-out split. A mean over the folds "
                        f"that did complete is not a {cv_folds}-fold "
                        f"cross-validated estimate and is not substituted for "
                        f"one."
                    )

        # Hyperparameter optimization.
        #
        # This said "using grid search", and the app has never run one: page 06
        # builds an Optuna study whose default sampler is a tree-structured
        # Parzen estimator, and its objective is a single fit scored on the
        # held-out validation split rather than a fold loop. The sentence named
        # a method the run did not use, which is the same class of fault as
        # `AUDIT-026` — Methods asserting a design nobody performed — and this
        # generator is the one page 10 reaches first, so it is the one a reader
        # of the exported draft actually sees.
        #
        # The trial count comes from the record, never from a literal: it is a
        # user control now, so a hardcoded number would go stale the first time
        # someone moved the slider. Absent from the record, the method is named
        # without a budget rather than given an invented one.
        if self.ctx.get("use_hyperopt"):
            _hyperopt_trials = self.ctx.get("hyperopt_trials")
            if _hyperopt_trials:
                parts.append(
                    f"Hyperparameter optimization was performed with Optuna "
                    f"(tree-structured Parzen estimator sampler, "
                    f"{_hyperopt_trials} trials per tunable model), with each "
                    f"trial scored on the held-out validation split."
                )
            else:
                parts.append(
                    "Hyperparameter optimization was performed with Optuna "
                    "(tree-structured Parzen estimator sampler), with each trial "
                    "scored on the held-out validation split."
                )

        # NN config rationale (#95)
        nn_config_source = self.ctx.get("nn_config_source", "")
        if nn_config_source == "recommended":
            parts.append(
                "Neural network hyperparameters were configured using data-driven "
                "recommendations based on dataset characteristics (sample-to-feature "
                "ratio, target distribution, and data sufficiency)."
            )
        elif nn_config_source == "recommended+modified":
            mods = self.ctx.get("nn_config_modifications", {})
            if mods:
                mod_names = ", ".join(mods.keys())
                parts.append(
                    "Neural network hyperparameters were initialized from data-driven "
                    f"recommendations, with manual adjustments to: {mod_names}."
                )

        # Class weighting. `GUIDED-049`.
        #
        # This said "To address class imbalance, class_weight='balanced' was
        # applied…" — unconditionally, and approvingly, in the artifact that IS
        # the product. Van den Goorbergh et al. (JAMIA 2022;29:1525) and
        # Carriero et al. (Stat Med 2025) show rebalancing overestimates
        # minority-class probability without improving discrimination.
        #
        # What was done is still reported — a reader has to know — but it is no
        # longer reported as a remedy, and it carries the limitation.
        if self.ctx.get("class_weight_balanced"):
            from ml.imbalance_advice import manuscript_sentence
            parts.append(manuscript_sentence(self.ctx.get("model_purpose")))

        # PRIMARY MODEL SELECTION, AND WHAT SELECTING ON THE HELD-OUT SET COSTS.
        #
        # `AUDIT-030`, ruled at L45. This said "based on validation <metric>"
        # while no per-model validation score is stored anywhere: the ranking
        # that names the primary model reads the TEST dict. So the section now
        # says two things — what was compared, and what that comparison costs —
        # and `ml/holdout_selection.py` owns both sentences because the false
        # word was composed in five places and the row named two.
        from ml.holdout_selection import optimism_sentence

        primary = self.ctx.get("primary_model", "")
        best_by_metric = self.ctx.get("best_model_by_metric", "")
        criteria = self.ctx.get("selection_criteria", "")
        if primary:
            parts.append(
                f"{self._model_name(primary)} was selected as the primary model"
                f"{f', based on {criteria}' if criteria else ''}."
            )
        elif best_by_metric and not self.ctx.get("selected_on_holdout"):
            # K7: the marked model that ranks first on unseen rows.
            parts.append(
                f"{self._model_name(best_by_metric)} was the primary model"
                f"{f', based on {criteria}' if criteria else ''}."
            )
        elif best_by_metric:
            # The bare metric name here, not `criterion_phrase`: this branch
            # already names the held-out set in its own words, and "scored best
            # on the held-out set by the held-out RMSE" is the surface saying it
            # twice.
            metric = str(self.ctx.get("best_metric_name") or "").strip()
            parts.append(
                f"{self._model_name(best_by_metric)} scored best on the held-out "
                f"set{f' by {metric}' if metric else ''}, "
                "but no manuscript-primary model was explicitly selected."
            )
        elif models:
            # No model was named primary, and the draft says so and why. It used
            # to say the best model on the primary metric "was selected for
            # reporting", which no step of the run did.
            parts.append(self._no_primary_sentence())

        # WHAT THE COMPARISON COSTS. Fired off a RECORDED fact rather than off a
        # substring of the criterion prose — `selected_on_holdout` defaults to
        # False, so a run that selected some other way never has this attached.
        # `optimism_sentence` returns "" below two models, because one model is
        # not a selection and a caveat that fires on every manuscript is the
        # uncalibrated second layer of caution this project forbids.
        if self.ctx.get("selected_on_holdout"):
            said = optimism_sentence(len(models) if models else 0)
            if said:
                parts.append(said)

        return " ".join(parts)

    def _gen_model_evaluation(self) -> str:
        """Model evaluation: metrics by model, including confidence intervals when available."""
        metrics = self.ctx.get("metrics_by_model", {})
        if not metrics and not self.ctx.get("external_validation"):
            return ""

        parts = []
        if metrics:
            parts.append("Model performance was evaluated using the following metrics:")

        for model_name, model_metrics in metrics.items():
            if not model_metrics:
                continue
            
            metric_strs = []
            for k, v in model_metrics.items():
                # Skip CI keys (they're handled with their base metric)
                if k.endswith("_ci_lower") or k.endswith("_ci_upper"):
                    continue
                
                if isinstance(v, (int, float)):
                    # Check for corresponding CI bounds
                    ci_lower_key = f"{k}_ci_lower"
                    ci_upper_key = f"{k}_ci_upper"
                    ci_lower = model_metrics.get(ci_lower_key)
                    ci_upper = model_metrics.get(ci_upper_key)
                    
                    if ci_lower is not None and ci_upper is not None:
                        # Format with CI
                        metric_strs.append(
                            f"{self._metric_name(k)}={self._fmt_param(v)} "
                            f"(95% CI: {self._fmt_param(ci_lower)}–{self._fmt_param(ci_upper)})"
                        )
                    else:
                        # Format without CI
                        metric_strs.append(f"{self._metric_name(k)}={self._fmt_param(v)}")
            
            if metric_strs:
                parts.append(f"**{self._model_name(model_name)}**: {', '.join(metric_strs)}.")

        # `MINE-027`: how many held-out pairs the numbers above could NOT be
        # computed on. It used to ride the metrics dict, so the loop above
        # printed `n_dropped_nonfinite=30` as if it were a model score. A
        # disclosure is a sentence, not a metric.
        for model_name, disclosure in (
                self.ctx.get("scoring_disclosure_by_model") or {}).items():
            if not disclosure or not disclosure.get("n_dropped_nonfinite"):
                continue
            parts.append(
                f"For {self._model_name(model_name)}, "
                f"{disclosure['n_dropped_nonfinite']} of "
                f"{disclosure.get('n_pairs', '?')} held-out prediction pairs "
                f"were non-finite and could not be scored; the metrics above "
                f"are computed on the remaining {disclosure['n_scored']}, not "
                f"on the full held-out set."
            )

        # External validation is a Methods claim of its own, and the record now
        # exists to make it. The sentence is composed where the fallback path
        # composes it so the two drafts cannot disagree.
        if self.ctx.get("external_validation"):
            from ml.publication import external_validation_sentence
            parts.append(external_validation_sentence({
                "dataset_name": self.ctx.get("external_validation_dataset", ""),
                "n_rows": self.ctx.get("external_validation_n", 0),
                "models": self.ctx.get("external_validation_models", []),
                "n_bootstrap": self.ctx.get("external_validation_bootstrap", 0),
                "repairs": self.ctx.get("external_validation_repairs", []),
                "metrics": self.ctx.get("external_validation_metrics", {}),
            }).strip())

        return " ".join(parts)

    def _logged_steps(self) -> Dict[str, Any]:
        """The methodology log by step: the export's copy, else the session's."""
        steps = self.manuscript_context.get("logged_steps")
        if isinstance(steps, dict):
            return steps
        try:
            from ml.publication import generate_methods_from_log
            return generate_methods_from_log() or {}
        except Exception:
            return {}

    def _gen_explainability(self) -> str:
        """What each explainability analysis measured, for which models, on
        which rows (the development rows; the test rows too for models whose
        test set was opened). The draft never said."""
        from ml.publication import interpretability_methods_text
        methods = (self.manuscript_context.get("explainability_methods")
                   or self.ctx.get("explainability_methods") or [])
        if not methods:
            return ""
        n_test = getattr(self.prov.split, "test_n", 0) if self.prov.split else 0
        try:
            return interpretability_methods_text(
                self._logged_steps(), list(methods),
                self.ctx.get("task_type", "") or "", int(n_test or 0))
        except Exception:
            return ""

    def _gen_sensitivity_analysis(self) -> str:
        """Sensitivity analysis: what was re-run, on which rows."""
        if not self.ctx.get("seed_stability") and not self.ctx.get("feature_dropout"):
            return ""

        # The recorded procedure and its rows (`ml.publication.
        # sensitivity_methods_text`). The two generic sentences below said what
        # the analyses are for and nothing about the rows they used.
        try:
            from ml.publication import sensitivity_methods_text
            said = sensitivity_methods_text(self._logged_steps())
        except Exception:
            said = ""
        if said:
            return said

        parts = []
        if self.ctx.get("seed_stability"):
            parts.append(
                "Seed stability analysis was performed to assess reproducibility of results "
                "across random initializations."
            )
        if self.ctx.get("feature_dropout"):
            parts.append(
                "Feature dropout analysis was conducted to evaluate the robustness of model "
                "performance to individual predictor removal."
            )
        return " ".join(parts)

    def _gen_statistical_validation(self) -> str:
        """Statistical validation tests, and what may be said about how many hit.

        `AUDIT-001`. This paragraph used to end with *"N of M tests yielded
        statistically significant results (p < 0.05)"* — an uncorrected count,
        with no correction named and none applied, written into the artifact
        that is the product. `research/METABOLOMICS_PACK.md` §06.3: *plotting
        raw p-values with a line at p = 0.05 on a 3,000-feature untargeted
        dataset is an anti-pattern and would be flagged in review*, and §10
        lists *asterisks without the test or correction*.

        Two branches now, and the second is the one that matters:

        * **A correction was recorded** — report the corrected count, naming
          the method and the threshold, because that IS a result.
        * **No correction was recorded** — report NO count. The number of tests
          reaching a raw p < 0.05 is the quantity the anti-pattern is made of,
          and printing it beside the word "significant" is the assertion.

        Silence was the other option offered and it is the weaker one: a
        paragraph that simply stops is indistinguishable from a family in which
        nothing was significant, and `DESIGN_LANGUAGE.md` §09's recorded-absence
        rule is exactly about that confusion. So the absence is stated — the
        tests are uncorrected, the count is not interpretable, and here is how
        many would be expected to clear the line with nothing going on. That
        last number is the pack's own coaching, and it is the sentence that
        turns an omission into information a reviewer can use.
        """
        from ml import multiplicity

        tests = self.ctx.get("statistical_tests", [])
        if not tests:
            return ""
        # The names are every test that was performed; the multiplicity burden
        # is the number of distinct comparisons those tests asked (`DRIVE8-20`).
        comparisons = _distinct_comparisons(tests)

        parts = []
        # SORTED, not `list(set(...))`. Set iteration order is not stable
        # across runs, so the same analysis produced a manuscript whose test
        # list was in a different order each time it was drafted. A record that
        # changes when nothing changed is not a record.
        test_names = sorted({t.get("test_name", "") for t in tests
                             if t.get("test_name")})
        if test_names:
            parts.append(
                f"Statistical validation was performed using: {', '.join(test_names)}."
            )

        with_p = [t for t in comparisons
                  if isinstance(t.get("p_value"), (int, float))
                  and t.get("p_value") is not None]
        correction = multiplicity.correction_of(tests)

        # NAMED UNIVERSE (`DRIVE-074` / D9-05). The count below is DISTINCT
        # COMPARISONS; the Evidence Map row beside it counts recorded test runs,
        # and with two records of one comparison the draft's "1 test" read as a
        # miscount of the map's "2". Where the two universes differ the sentence
        # says which one it is counting and why the other is larger.
        _universe_note = ""
        if with_p and len(tests) != len(comparisons):
            _universe_note = (
                f" ({_count_phrase(len(tests), 'test run')} recorded: a "
                f"comparison re-run under an author override is one comparison, "
                f"not two)"
            )

        if correction and with_p:
            alpha = next((float(t.get("correction_alpha")) for t in tests
                          if t.get("correction_alpha") is not None), 0.05)
            corrected = [t for t in with_p
                         if t.get("significant_after_correction")]
            parts.append(
                f"P-values were adjusted for multiple comparisons using the "
                f"{multiplicity.method_label(correction)} method across the "
                f"{_count_phrase(len(with_p), 'test')} reported here"
                f"{_universe_note}; "
                f"{len(corrected)} remained significant at q < {alpha:g}."
            )
        elif with_p:
            expected = multiplicity.expected_by_chance(len(with_p))
            parts.append(
                f"No correction for multiple comparisons was applied across "
                f"the {_count_phrase(len(with_p), 'test')} reported here"
                f"{_universe_note}, so the number reaching "
                f"p < 0.05 is not interpretable as a count of findings: at "
                f"alpha = 0.05 roughly {expected:.0f} of {len(with_p)} would be "
                f"expected to do so by chance alone."
            )

        return " ".join(parts)

    def _gen_data_observations(self) -> str:
        """Methods-facing data observations from resolved InsightLedger actions."""
        if not self.ledger:
            return ""

        narratives = self.ledger.to_manuscript_narrative()
        if not narratives:
            return ""

        parts = []
        for phase, text in narratives.items():
            if text.strip():
                polished = _polish_data_observations_text(text)
                if polished:
                    parts.append(polished)

        return " ".join(parts)

    def _gen_software_environment(self) -> str:
        """The software the analysis ran on, with the versions the manifest records."""
        from ml.publication import software_versions_sentence
        versions = software_versions_sentence(
            self.manuscript_context.get("software_versions"),
            self.manuscript_context.get("app_version"),
            self.manuscript_context.get("code_commit"))
        return (
            "All analyses were conducted using the Tabular ML Lab, "
            "an open-source research workbench for reproducible machine learning "
            "on tabular data"
            + (f" ({versions})" if versions else " (Python, scikit-learn, Streamlit)")
            + ". The complete analysis workflow, including all preprocessing configurations, "
            "model hyperparameters, and evaluation metrics, was automatically documented "
            "by the platform's provenance tracking system."
        )

    def _gen_results(self) -> str:
        """Results section: best model, performance comparison, feature importance.
        
        Reports what happened. Does NOT interpret why.
        """
        parts = []
        
        models = self.ctx.get("models_trained", [])
        if not models:
            return ""
        
        metrics = self.ctx.get("metrics_by_model", {})
        task_type = self.ctx.get("task_type", "")
        # The primary model is named, never inferred from these numbers: they
        # are TEST metrics, and K7 (decision D14) lets the test set choose
        # nothing. It is the model named primary, else the marked model that
        # ranked first on unseen rows (`_resolve_primary_model`). The ranking
        # on test metrics that used to fill the gap, and the sentences calling
        # a model "the best" on them, are gone.
        primary_model = self._resolve_primary_model(metrics, task_type,
                                                    self.ctx.get("primary_model", ""))

        # Report the primary model and its key test metrics
        if primary_model and metrics.get(primary_model):
            best_metrics = metrics[primary_model]
            model_label = self._model_name(primary_model)

            if task_type == "regression":
                r2 = best_metrics.get("R2")
                rmse = best_metrics.get("RMSE")
                r2_ci_lo = best_metrics.get("R2_ci_lower")
                r2_ci_hi = best_metrics.get("R2_ci_upper")
                rmse_ci_lo = best_metrics.get("RMSE_ci_lower")
                rmse_ci_hi = best_metrics.get("RMSE_ci_upper")

                lead = f"On the test set, the primary model, {model_label}, had "
                
                metric_strs = []
                if r2 is not None:
                    if r2_ci_lo is not None and r2_ci_hi is not None:
                        metric_strs.append(
                            f"R² = {self._fmt_param(r2)} "
                            f"(95% CI: {self._fmt_param(r2_ci_lo)}–{self._fmt_param(r2_ci_hi)})"
                        )
                    else:
                        metric_strs.append(f"R² = {self._fmt_param(r2)}")
                
                if rmse is not None:
                    if rmse_ci_lo is not None and rmse_ci_hi is not None:
                        metric_strs.append(
                            f"RMSE = {self._fmt_param(rmse)} "
                            f"(95% CI: {self._fmt_param(rmse_ci_lo)}–{self._fmt_param(rmse_ci_hi)})"
                        )
                    else:
                        metric_strs.append(f"RMSE = {self._fmt_param(rmse)}")
                
                parts.append(lead + ", ".join(metric_strs) + "." if metric_strs
                             else f"{model_label} was the primary model.")
            
            elif task_type == "classification":
                # Discrimination and calibration lead, then F1 and accuracy at
                # the 0.5 threshold — the order and names Train & Compare uses.
                # This led with accuracy and an unlabeled F1.
                from ml.headline_metrics import prose
                lead = f"On the test set, the primary model, {model_label}, had "
                said = prose(self._classification_headline(primary_model))
                parts.append(lead + said + "." if said
                             else f"{model_label} was the primary model.")
        
        # Where each model's numbers are. No ranking sentence: ordering the
        # models on their test metrics is the comparison D14 keeps the test
        # set out of. This pointed at "Table 1", which in the .tex is the
        # population table and in this Markdown draft does not exist; the
        # numbers are in Model Evaluation, above.
        if len(metrics) > 1:
            parts.append("The test-set performance of each model scored on it is "
                         "given under Model Evaluation above.")

        # Feature importance findings — from the explainability context when
        # available; omitted entirely otherwise (never a placeholder in a
        # reader-facing Results section).
        top_features = self.ctx.get("top_features") or []
        if top_features:
            parts.append(
                f"Feature importance analysis identified "
                f"{self._human_join([str(f) for f in top_features[:5]])} "
                f"as the strongest predictors."
            )
        
        # No 'simple models performed comparably' sentence: it compared model
        # families on test metrics within a 5% tolerance, the rule the coach
        # retired with K7, and on the set D14 keeps out of every comparison.
        
        return " ".join(parts)

    def _gen_discussion(self) -> str:
        """Discussion section: results-aware scaffold plus investigator-required placeholders."""
        parts = []
        
        # Principal Findings — auto-generated summary
        parts.append("### Principal Findings\n")
        
        models = self.ctx.get("models_trained", [])
        primary_model = self.ctx.get("primary_model", "")
        task_type = self.ctx.get("task_type", "")
        metrics = self.ctx.get("metrics_by_model", {})
        top_features = self.ctx.get("top_features", [])
        target_stats = self.ctx.get("target_stats", {})

        primary_model = self._resolve_primary_model(metrics, task_type, primary_model)
        target_name = self.ctx.get("target_name") or "the outcome"

        # The primary model is not called the "strongest": that is a ranking on
        # the test metrics, which choose nothing (K7, D14). It is named as the
        # primary model when there were others.
        _comparative = len(models) > 1
        headline = ""  # e.g. "R² = 0.62"; reused by the author scaffolds below

        if primary_model and metrics.get(primary_model):
            model_label = self._model_name(primary_model)
            best_metrics = metrics[primary_model]
            _named = (f"{model_label}, the primary model," if _comparative else model_label)

            if task_type == "regression":
                r2 = best_metrics.get("R2")
                if r2 is not None:
                    headline = f"R² = {self._fmt_param(r2)}"
                    lead = f"{_named} achieved {headline} on the {self._held()}test set"
                    if r2 >= 0:
                        lead += (f", accounting for {int(r2*100)}% of variance "
                                 f"in {target_name}. ")
                    else:
                        # A negative R² is worse than predicting the mean — say so
                        # rather than dressing it up.
                        lead += (", which is below a mean-only baseline: the model "
                                 f"did not explain outcome variance in "
                                 f"{'held-out' if self._held() else 'test-set'} data. ")
                    parts.append(lead)
                else:
                    parts.append(f"{model_label} was selected as the primary model. ")
            elif task_type == "classification":
                # The headline is discrimination and calibration (AUC with its
                # interval, calibration slope, calibration-in-the-large), not
                # accuracy, which depends on the 0.5 threshold and the event
                # rate. F1 and accuracy stay in Results and Model Evaluation.
                from ml.headline_metrics import prose
                _parts = [p for p in self._classification_headline(primary_model)
                          if p[0] == "AUC" or p[0].startswith("Calibration")]
                headline = prose(_parts)
                if headline:
                    parts.append(f"{_named} achieved {headline} on the {self._held()}test set. ")
                else:
                    parts.append(f"{model_label} was selected as the primary model. ")
        
        # Note if multiple models were compared: every model trained, then the
        # ones marked for the paper, which are the only ones with test results.
        if len(models) > 1:
            parts.append(
                f"Performance was compared across {len(models)} candidate models "
                f"({', '.join(self._model_name(m) for m in models)}). "
            )
            _marked_sentence = self._marked_models_sentence()
            if _marked_sentence:
                parts.append(_marked_sentence + " ")

        # No sentence reads a pattern off the models' scores here: the family
        # comparison ranked TEST metrics within a 5% tolerance, and the
        # prefer-simpler card it could quote was retired with K7 (a restored
        # older session may still hold one; the Discussion does not repeat it).

        regression_context_sentence = self._discussion_regression_context(
            best_metrics=metrics.get(primary_model, {}) if primary_model else {},
            target_stats=target_stats,
        )
        if regression_context_sentence:
            parts.append(regression_context_sentence + " ")

        if top_features:
            feature_phrase = self._human_join(top_features[:3])
            parts.append(
                f"The strongest predictors in the explainability analyses were {feature_phrase}. "
            )
        
        parts.append("\n")
        
        # Comparison with Prior Work — author-owned, scaffolded with the
        # study's own evidence so the author starts from facts, not a blank.
        parts.append("### Comparison with Prior Work\n")
        _headline_clause = (
            f" This analysis achieved {headline} for predicting {target_name}."
            if headline else ""
        )
        parts.append(
            "[AUTHOR REQUIRED — Situate these results in the literature."
            f"{_headline_clause} Compare against published models of the same or "
            "a similar outcome, and discuss agreement, discrepancies, and "
            "plausible reasons (population, predictors, validation design).]\n\n"
        )
        
        # Strengths and Limitations — auto-populate from InsightLedger
        parts.append("### Strengths and Limitations\n")
        
        if self.ledger:
            discussion_points = self.ledger.discussion_points_for_manuscript()
            strengths = discussion_points.get("strengths", [])
            limitations = discussion_points.get("limitations", [])

            # `AUDIT-032`'s sibling, found one surface over and living here.
            #
            # These two lists used to be printed as `strengths[:3]` and
            # `limitations[:5]` with no mark of any kind, under headings that
            # say the list came from the analysis ledger. On a busy ledger the
            # manuscript therefore asserted a COMPLETE set of limitations and
            # printed five of them, and the reader had no way to know. A caveat
            # the app authored and then dropped in the export is the same
            # failure `AUDIT-032` names, one module downstream.
            #
            # The cap stays — a Discussion is not a log — and the omission is
            # STATED instead, with the count, as an author gap rather than as a
            # note the app writes in the researcher's name.
            if strengths:
                parts.append("**Strengths (auto-generated from analysis ledger):** ")
                strength_strs = strengths[:_MAX_LEDGER_STRENGTHS]
                parts.append("; ".join(strength_strs) + ". ")
                if len(strengths) > len(strength_strs):
                    parts.append(
                        f"[AUTHOR REQUIRED — {len(strengths) - len(strength_strs)} "
                        f"further ledger strength(s) are not printed here; the "
                        f"analysis ledger records {len(strengths)} in total.] "
                    )

            # THE EXPLORATORY CAVEAT GOES FIRST, and that is the load-bearing
            # half of this correction. Appended last, it was the first thing
            # `[:5]` removed — so the one limitation that is about the whole
            # study rather than about a single column disappeared from exactly
            # the manuscripts that had the most to disclose.
            if self.ctx.get("test_set_sealed") is False and not self.ctx.get("exploratory_mode"):
                limitations = [_NO_SEAL_LIMITATION] + list(limitations)
            if self.ctx.get("exploratory_mode"):
                limitations = [
                    "the analysis was run in exploratory mode: the held-out test "
                    "set was not quarantined from feature engineering and "
                    "selection, so reported performance may be optimistically "
                    "biased and should not be presented as validated held-out "
                    "performance"
                ] + list(limitations)
            else:
                # Same shape, same reason: a study-wide caveat goes first
                # because `[:5]` removes the last one, and this one is about
                # the whole evaluation rather than one column (`SWEEP-008`).
                _opens = _lockbox_open_count(self.ctx)
                _per_group = _lockbox_cohort_access()
                if _per_group is not None:
                    # Disjoint ACROSS groups is not the same as once EACH. A
                    # group whose own slice was scored twice has the ordinary
                    # repeated-evaluation problem inside it, and the sentence
                    # that ends "no row was scored twice" would deny it.
                    try:
                        from utils.test_lockbox import opens_per_cohort
                        _repeated = sorted(t for t, n in opens_per_cohort().items()
                                           if n > 1)
                    except Exception:
                        _repeated = []
                    _lim = ("the groups were analyzed one after another rather "
                            "than declared in advance, so a modeling choice "
                            "made for a later group could have followed an "
                            "earlier group's held-out result")
                    if _repeated:
                        _lim += ("; the slices are disjoint across groups, but "
                                 "at least one group's slice was scored against "
                                 "more than once, so that group's held-out "
                                 "performance is not a single untouched "
                                 "evaluation and may be optimistically biased")
                    else:
                        _lim += ("; the slices themselves are disjoint and no "
                                 "row was scored twice")
                    limitations = [_lim] + list(limitations)
                elif _opens is not None and _opens > 1:
                    limitations = [
                        f"the held-out test set was accessed {_opens} times "
                        f"during model development rather than once at the end, "
                        f"so the reported held-out performance is not a single "
                        f"untouched evaluation and may be optimistically biased"
                    ] + list(limitations)
                _retired_lim = _retired_seal_clause()
                if _retired_lim is not None:
                    limitations = [
                        "the held-out set reported here is not the first one "
                        "drawn for these data; an earlier one was accessed and "
                        "then replaced"
                    ] + list(limitations)

            if limitations:
                parts.append("**Limitations (auto-generated from analysis ledger):** ")
                limitation_strs = limitations[:_MAX_LEDGER_LIMITATIONS]
                parts.append("; ".join(limitation_strs) + ". ")
                if len(limitations) > len(limitation_strs):
                    parts.append(
                        f"[AUTHOR REQUIRED — "
                        f"{len(limitations) - len(limitation_strs)} further "
                        f"limitation(s) recorded in the analysis ledger are not "
                        f"printed here; the ledger records {len(limitations)} in "
                        f"total. Review them and state the ones that bear on the "
                        f"interpretation.] "
                    )

            if not strengths and not limitations:
                parts.append(
                    "[AUTHOR REQUIRED — No acknowledged strengths or limitations "
                    "were captured in the analysis ledger. Document any "
                    "study-specific considerations here.] "
                )

            parts.append("\n")
        else:
            # The study-wide caveat stands without a ledger to draw from.
            if self.ctx.get("test_set_sealed") is False and not self.ctx.get("exploratory_mode"):
                parts.append(f"**Limitations:** {_NO_SEAL_LIMITATION}. ")
            parts.append(
                "[AUTHOR REQUIRED — Discuss methodological strengths "
                "(e.g., sample size, data quality, validation approach) and limitations "
                "(e.g., generalizability, unmeasured confounders, missing data).]\n\n"
            )

        # Clinical/Practical Implications — author-owned, scaffolded with the
        # explainability evidence when available.
        parts.append("### Clinical and Practical Implications\n")
        if top_features:
            _feats_clause = self._human_join(top_features[:3])
            parts.append(
                f"[AUTHOR REQUIRED — The leading predictors in the explainability "
                f"analyses were {_feats_clause}. Discuss whether these associations "
                "are plausible and actionable in your domain, and what use "
                "(screening, triage, hypothesis generation) the observed "
                "performance would support. These are predictive associations, "
                "not causal effects — do not present them as drivers of the "
                "outcome.]\n\n"
            )
        else:
            parts.append(
                "[AUTHOR REQUIRED — Discuss how findings could inform practice, "
                "policy, or future research. Consider clinical significance "
                "beyond statistical significance.]\n\n"
            )

        # Conclusions — state the recorded facts; the claim they support
        # belongs to the author. "Effectively predicts" is not something the
        # software can certify, at any metric value.
        parts.append("### Conclusions\n")
        if primary_model and headline:
            parts.append(
                f"In this dataset, {self._model_name(primary_model)} predicted "
                f"{target_name} with {headline} on the {self._held()}test set. "
            )
        elif primary_model:
            parts.append(
                f"In this dataset, {self._model_name(primary_model)} was selected "
                f"as the primary model. "
            )
        parts.append(
            "[AUTHOR REQUIRED — State the conclusion this level of performance "
            "supports in your domain: whether it is adequate for the intended "
            "application, and what it does not establish.] "
        )
        parts.append(
            "Further validation in independent cohorts and exploration of causal mechanisms "
            "are warranted before clinical or policy implementation.\n"
        )

        return "".join(parts)

    # -- Helpers --------------------------------------------------------------

    def _describe_preprocessing(self, cfg: Dict[str, Any]) -> List[str]:
        """Build list of preprocessing description sentences for one model config.

        Every step the record holds, including unit harmonization, plausibility
        gating, missing-value indicators and cluster features, which the
        TRIPOD+AI checklist (12b) reads from the same record: the draft said
        nothing about them.
        """
        sents = []
        if cfg.get("unit_harmonization"):
            sents.append("units harmonized")
        if cfg.get("plausibility_gating"):
            sents.append(
                "training rows with a value outside its hard limits removed"
                if cfg.get("plausibility_mode") == "filter" else
                "values outside their hard limits set to missing, then imputed")
        if cfg.get("missing_indicators"):
            sents.append("missing-value indicator columns added")
        scaling = cfg.get("scaling", "none")
        sl = _SCALE_LABELS.get(scaling)
        if sl:
            sents.append(f"scaled using {sl}")

        encoding = cfg.get("encoding", "")
        el = _ENC_LABELS.get(encoding)
        if el:
            sents.append(f"categorical variables encoded using {el}")

        outlier = cfg.get("outlier_treatment", "none")
        if outlier and outlier != "none":
            params = cfg.get("outlier_params", {})
            if outlier == "percentile_clip" and params:
                lo = params.get("lower", 5)
                hi = params.get("upper", 95)
                sents.append(f"outliers clipped at {lo}th–{hi}th percentile")
            elif outlier == "iqr":
                mult = params.get("multiplier", 1.5)
                sents.append(f"outliers treated via IQR method (×{mult})")
            else:
                sents.append(f"outlier treatment: {outlier}")

        transform = cfg.get("power_transform", "none")
        tl = _TRANSFORM_LABELS.get(transform)
        if tl:
            sents.append(f"{tl} applied")

        log_t = cfg.get("log_transform", False)
        if log_t:
            sents.append("log transform applied")

        if cfg.get("use_kmeans"):
            k = cfg.get("kmeans_n_clusters")
            sents.append(f"k-means cluster features added (k={k})" if k
                         else "k-means cluster features added")

        if cfg.get("use_pca"):
            pca_n = cfg.get("pca_n_components")
            if isinstance(pca_n, float) and pca_n < 1:
                sents.append(f"PCA applied (retaining {pca_n*100:.0f}% variance)")
            elif isinstance(pca_n, int):
                sents.append(f"PCA applied ({pca_n} components)")
            else:
                sents.append("PCA dimensionality reduction applied")

        return sents

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------
    _METRIC_KEY_MAP = {
        "rmse": "RMSE", "mae": "MAE", "r2": "R2", "medianae": "MedianAE",
        "accuracy": "Accuracy", "f1": "F1", "auc": "AUC",
        "precision": "Precision", "recall": "Recall",
    }

    def _normalize_metrics(self) -> None:
        """Normalize metric dict keys to canonical casing."""
        raw = self.ctx.get("metrics_by_model")
        if not raw:
            return
        normalized: dict = {}
        for model, mdict in raw.items():
            norm: dict = {}
            for k, v in mdict.items():
                canonical = self._METRIC_KEY_MAP.get(k.lower(), k)
                # Also handle CI keys like "rmse_ci_lower" → "RMSE_ci_lower"
                if "_ci_" in k.lower():
                    base = k.split("_ci_")[0]
                    suffix = "_ci_" + k.split("_ci_")[1]
                    canonical = self._METRIC_KEY_MAP.get(base.lower(), base) + suffix
                norm[canonical] = v
            normalized[model] = norm
        self.ctx["metrics_by_model"] = normalized

    def _resolve_primary_model(self, metrics: Dict[str, Dict[str, Any]], task_type: str, primary_model: str) -> str:
        """The primary model, as named: never ranked on `metrics`.

        `metrics` are TEST metrics (`metrics_by_model`), and the test set
        chooses nothing (K7, decision D14). The model named primary is used;
        else the marked model that ranked first on unseen rows
        (`best_model_by_metric`, from the export); else the only model reported.
        With several reported and none named, no model is singled out.
        """
        if primary_model and metrics.get(primary_model):
            return primary_model
        if not metrics:
            return primary_model
        marked = self.ctx.get("best_model_by_metric") or ""
        if marked and metrics.get(marked) and not self.ctx.get("selected_on_holdout"):
            return marked
        if len(metrics) == 1:
            return next(iter(metrics.keys()))
        return ""

    def _classification_headline(self, model_key: str) -> list:
        """(label, value, interval) for one model's test-set headline.

        The export's composed headline when it handed one in; otherwise one
        built from the metrics alone (no interval, no calibration pair, which
        need the model's predictions).
        """
        given = (self.ctx.get("test_headline_by_model") or {}).get(model_key)
        if given:
            return [tuple(p) for p in given]
        from ml.eval import f1_display_name
        from ml.headline_metrics import classification_parts
        metrics = (self.ctx.get("metrics_by_model") or {}).get(model_key) or {}
        return classification_parts(metrics, None, None,
                                    multiclass="macro" in f1_display_name().lower())

    def _marked_models_sentence(self) -> str:
        """Which of the trained models were marked for the paper, if recorded.

        The marked models are the only ones the test set was opened for, so the
        sentence says that too. Nothing is said when the caller recorded nothing
        about marks, or when no model was marked (the primary-model sentence
        states that case).
        """
        marked = self.ctx.get("models_marked") or []
        if not marked:
            return ""
        trained = self.ctx.get("models_trained") or []
        names = _oxford_join([self._model_name(m) for m in marked])
        if len(marked) == len(trained) and set(marked) == set(trained):
            if len(marked) == 1:
                return (f"{names} was marked for the paper and scored on the "
                        f"test set.")
            return (f"All {len(marked)} were marked for the paper and scored on "
                    f"the test set.")
        if len(marked) == 1:
            return (f"{names} was marked for the paper; only it was scored on "
                    f"the test set.")
        return (f"{names} were marked for the paper; only they were scored on "
                f"the test set.")

    def _held(self) -> str:
        """'held-out ' when a test set was sealed at upload, else ''."""
        return "" if self.ctx.get("test_set_sealed") is False else "held-out "

    def _no_primary_sentence(self) -> str:
        """Why no primary model was named, from what the export recorded.

        A tie names the tied models and the metric they tied on; no marks says
        that no model was marked; several marks with neither says how many. A
        caller that recorded nothing about marks gets the bare fact.
        """
        tied = self.ctx.get("primary_tied") or []
        if len(tied) >= 2:
            criterion = self.ctx.get("primary_tie_criterion") or "the metric that ranks them"
            return (f"No primary model was named: "
                    f"{_oxford_join([self._model_name(m) for m in tied])}, among "
                    f"the models marked for the paper, tied on {criterion}.")
        if "models_marked" in self.ctx:
            marked = self.ctx.get("models_marked") or []
            if not marked:
                return ("No primary model was named: no model was marked for "
                        "the paper.")
            if len(marked) >= 2:
                return (f"No primary model was named among the {len(marked)} "
                        f"models marked for the paper.")
        return "No primary model was named."

    def _human_join(self, values: List[str]) -> str:
        """Join short phrase lists into publication-style prose."""
        cleaned = [str(v).strip() for v in values if str(v).strip()]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        if len(cleaned) == 2:
            return f"{cleaned[0]} and {cleaned[1]}"
        return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"

    def _discussion_regression_context(
        self,
        best_metrics: Dict[str, Any],
        target_stats: Dict[str, Any],
    ) -> str:
        """Contextualize regression fit against the observed outcome distribution."""
        if not best_metrics:
            return ""

        parts = []
        rmse = best_metrics.get("RMSE")
        r2 = best_metrics.get("R2")
        if rmse is not None:
            std_val = target_stats.get("std")
            min_val = target_stats.get("min")
            max_val = target_stats.get("max")
            if std_val:
                parts.append(
                    f"An RMSE of {self._fmt_param(rmse)} corresponded to approximately {rmse / std_val:.2f} SD of the outcome distribution."
                )
            elif min_val is not None and max_val is not None and max_val > min_val:
                outcome_range = max_val - min_val
                parts.append(
                    f"An RMSE of {self._fmt_param(rmse)} corresponded to approximately {rmse / outcome_range:.2f} of the observed outcome range."
                )
        if r2 is not None:
            explained = int(round(r2 * 100))
            unexplained = int(round((1 - r2) * 100))
            parts.append(
                f"This model explained {explained}% of outcome variance, leaving {unexplained}% unexplained."
            )
        return " ".join(parts)

    def _model_name(self, key: str) -> str:
        """Return human-readable model name, falling back to title-cased key."""
        # Try exact match, then lowercase, then uppercase
        if key in _MODEL_NAMES:
            return _MODEL_NAMES[key]
        lk = key.lower()
        if lk in _MODEL_NAMES:
            return _MODEL_NAMES[lk]
        # Fallback: replace underscores, title-case
        return key.replace("_", " ").title()

    def _metric_name(self, key: str) -> str:
        """Return human-readable metric name, falling back to the key itself.

        F1 is named for what it holds — the positive class's F1, or macro F1
        (`ml.eval.f1_label`) — when Train & Compare recorded which.
        """
        if key == "F1":
            from ml.eval import f1_display_name
            return f1_display_name(_METRIC_NAMES["F1"])
        return _METRIC_NAMES.get(key, key)

    def _fmt_param(self, v: Any) -> str:
        """Format a parameter value for publication."""
        if isinstance(v, float):
            if v == int(v):
                return str(int(v))
            return f"{v:.4g}"
        return str(v)

    def _describe_hyperparameters(self, model_key: str, params: Dict[str, Any]) -> str:
        """Generate human-readable hyperparameter description for a model.
        
        Returns a prose description of key hyperparameters, not a raw dump.
        Only includes parameters that matter (not sklearn defaults).
        """
        if not params:
            return ""
        
        # Map of human-readable descriptions for common hyperparameters
        # Focus on what reviewers care about, not internal sklearn naming
        desc_parts = []
        
        # Linear models (ridge, lasso, elasticnet)
        if "alpha" in params:
            alpha = params["alpha"]
            if "ridge" in model_key or "lasso" in model_key:
                reg_type = "L2" if "ridge" in model_key else "L1"
                desc_parts.append(f"alpha={self._fmt_param(alpha)} ({reg_type} regularization)")
            else:
                desc_parts.append(f"alpha={self._fmt_param(alpha)}")
        
        if "l1_ratio" in params and params.get("l1_ratio") is not None:
            desc_parts.append(f"L1 ratio={self._fmt_param(params['l1_ratio'])}")
        
        # Tree-based models (rf, xgb, lgbm, histgb)
        if "n_estimators" in params:
            desc_parts.append(f"{params['n_estimators']} trees")
        
        if "max_depth" in params:
            depth = params["max_depth"]
            if depth is None:
                desc_parts.append("unrestricted depth")
            else:
                desc_parts.append(f"max depth={depth}")
        
        if "learning_rate" in params:
            desc_parts.append(f"learning rate={self._fmt_param(params['learning_rate'])}")
        
        if "max_iter" in params and "histgb" in model_key:
            desc_parts.append(f"{params['max_iter']} boosting iterations")
        
        # Neural network
        if "hidden_layers" in params:
            layers = params["hidden_layers"]
            if isinstance(layers, list):
                layer_str = "\u00d7".join(str(w) for w in layers)
                desc_parts.append(f"architecture [{layer_str}]")

        if "num_layers" in params and "hidden_layers" not in params:
            width = params.get("layer_width", "?")
            desc_parts.append(f"{params['num_layers']} layers \u00d7 {width} units")

        if params.get("use_batchnorm"):
            desc_parts.append("batch normalization")

        if "dropout" in params and params.get("dropout", 0) > 0:
            desc_parts.append(f"dropout={self._fmt_param(params['dropout'])}")

        if "lr" in params:
            desc_parts.append(f"learning rate={self._fmt_param(params['lr'])}")

        if "epochs" in params:
            desc_parts.append(f"{params['epochs']} epochs")

        if "lr_scheduler" in params and params["lr_scheduler"] != "reduce_on_plateau":
            sched_names = {"cosine_warm_restarts": "cosine annealing", "one_cycle": "one-cycle LR"}
            desc_parts.append(sched_names.get(params["lr_scheduler"], params["lr_scheduler"]))

        if params.get("grad_clip_norm") is not None:
            desc_parts.append(f"gradient clipping (max norm={self._fmt_param(params['grad_clip_norm'])})")

        if "loss_function" in params and params["loss_function"] != "mse":
            loss_names = {"huber": "Huber loss", "weighted_huber": "weighted Huber loss", "mae": "MAE loss"}
            desc_parts.append(loss_names.get(params["loss_function"], params["loss_function"]))
        
        # Logistic regression names its penalty; C is its inverse strength.
        if "C" in params and model_key in ("logreg", "logistic"):
            penalty = str(params.get("penalty") or "l2").upper()
            desc_parts.append(f"an {penalty} penalty, C={self._fmt_param(params['C'])} "
                              f"(inverse regularization strength)")
        # SVM
        elif "C" in params:
            desc_parts.append(f"C={self._fmt_param(params['C'])} (regularization)")
        
        if "kernel" in params:
            desc_parts.append(f"{params['kernel']} kernel")
        
        if "gamma" in params and params["gamma"] not in ("scale", "auto"):
            desc_parts.append(f"gamma={self._fmt_param(params['gamma'])}")
        
        # KNN
        if "n_neighbors" in params:
            desc_parts.append(f"k={params['n_neighbors']} neighbors")
        
        # Huber regression
        if "epsilon" in params:
            desc_parts.append(f"epsilon={self._fmt_param(params['epsilon'])}")
        
        # If we couldn't extract any meaningful description, fall back to raw params
        # but filter out None and common defaults
        if not desc_parts:
            filtered = {
                k: v for k, v in params.items()
                if v is not None and k not in ("random_state", "random_seed", "n_jobs", "verbose")
            }
            if filtered:
                param_strs = [f"{k}={self._fmt_param(v)}" for k, v in filtered.items()]
                return ", ".join(param_strs)
        
        return ", ".join(desc_parts)

    def _check_completeness(self) -> List[str]:
        """Check for missing workflow stages and return warnings."""
        warnings = []
        completeness = self.prov.get_completeness()

        if not completeness.get("upload"):
            warnings.append("Study design section requires data upload provenance.")
        if not completeness.get("preprocessing"):
            warnings.append("Preprocessing section requires pipeline configuration.")
        if not completeness.get("training"):
            warnings.append("Model development section requires training provenance.")
        if not completeness.get("split"):
            warnings.append("Study design section requires split configuration.")
        if not completeness.get("eda"):
            warnings.append("No EDA analyses were recorded in provenance.")

        return warnings
