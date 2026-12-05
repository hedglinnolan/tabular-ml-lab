"""
Session save/load for Tabular ML Lab.

SECURITY MODEL
==============
This module never deserializes executable content. User-supplied session
bytes are parsed only as ZIP archives containing JSON (via json.loads) and
Parquet (via pandas.read_parquet). No pickle, joblib, dill, cloudpickle,
or any code-bearing format is ever loaded from user input.

Trained models, fitted pipelines, and split arrays are NOT persisted. The
user re-runs Page 06 (Train) to regenerate these from the saved raw data
and configuration. This is by design: it eliminates any need to load
arbitrary Python objects from user-supplied bytes, and it enforces the
app's reproducibility contract (retraining from saved config must
reproduce the original result).

Save format
-----------
File extension: .tmllab  (a ZIP archive)

Members:
    manifest.json              -- schema version, timestamps, app version
    config.json                -- dataclasses, preferences, methodology log
    widget_state.json          -- safe widget keys (NO API keys)
    coaching.json              -- InsightLedger.to_list()
    provenance.json            -- WorkflowProvenance.to_dict() (if present)
    lockbox.json               -- the sealed test-set labels + fraction/seed
                                  (schema >= 2.1; restoring the exact holdout
                                  keeps results comparable across sessions)
    coach_probe.json           -- ProbeResult numbers (schema >= 2.1)
    data/<name>.parquet        -- DataFrames, one per entry, index INCLUDED
    datasets/<id>.parquet      -- entries from datasets_registry
    datasets/index.json        -- name mapping for datasets_registry

Row identity
------------
Frames are written with their index. The lockbox and the cohort run identify
rows by index LABEL, so a frame restored with a fresh 0..n-1 RangeIndex would
hand those labels to different rows — silently, since the frame's contents are
unchanged. manifest.json records `index_preserved`; archives without it are
older files whose frames came back renumbered, and label-identified state is
refused rather than applied to rows it may no longer name.

Rejected on load:
    - Anything that is not a valid ZIP
    - Archives >100 MB uploaded or >500 MB uncompressed
    - Archives with >64 members (sanity cap)
    - Archive members with absolute paths or "../" in name
    - Archives whose manifest.json schema_version is unknown
    - Legacy .pkl files (detected by magic byte 0x80) -- error with migration note
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Set, Tuple

import pandas as pd
import streamlit as st


SAVE_SCHEMA_VERSION = "2.1"
# Older schemas this app still loads. 2.0 files simply lack the newer members
# (lockbox.json, coach_probe.json); everything present is restored as before.
_ACCEPTED_SCHEMA_VERSIONS = {"2.0", "2.1"}
SAVE_EXTENSION = "tmllab"

# Manifest flag: the parquet members were written with their index. Absent in
# every archive saved before row identity was persisted; see _check_row_labels.
_INDEX_PRESERVED_FLAG = "index_preserved"

# Upper bounds on input size -- zip-bomb defense-in-depth beyond Streamlit's
# own maxUploadSize. Set generously above the typical 5-50 MB real session.
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024       # 100 MB over-the-wire
_MAX_EXTRACTED_BYTES = 500 * 1024 * 1024    # 500 MB uncompressed total
_MAX_MEMBERS = 64                           # hard cap on archive entries

# -- Session-state key taxonomy --------------------------------------------
# Keys are sorted into exactly one of these buckets. Anything not listed is
# dropped on save (not persisted) and ignored on load (not restored).

_DATAFRAME_KEYS: Tuple[str, ...] = (
    "raw_data",
    "df_engineered",
    "working_table",
    "filtered_data",
)

# Dataclass keys with their fully-qualified constructor path.
# On load, we re-import and instantiate via from_dict semantics.
_DATACLASS_KEYS: Dict[str, Tuple[str, str]] = {
    "data_config":               ("utils.session_state", "DataConfig"),
    "split_config":              ("utils.session_state", "SplitConfig"),
    "model_config":              ("utils.session_state", "ModelConfig"),
    "task_type_detection":       ("utils.session_state", "TaskTypeDetection"),
    "cohort_structure_detection":("utils.session_state", "CohortStructureDetection"),
}

# Plain JSON-safe keys (primitives, lists, dicts of JSON-safe content).
_PLAIN_KEYS: Tuple[str, ...] = (
    "task_mode",
    "merge_steps",
    "last_merge_columns",
    "feature_engineering_applied",
    "engineered_feature_names",
    "selected_features",
    "preprocessing_config",
    "preprocessing_config_by_model",
    "use_cv",
    "cv_folds",
    "random_seed",
    "data_source",
    "data_filename",
    "dataset_id",
    "dataset_history",
    "has_completed_tour",
    "show_guided_tour",
    "workflow_mode",
    "methodology_log",
    "current_page",
    # -- schema 2.1 additions: recipe state a restore previously lost --
    "test_lockbox_fraction",       # non-default holdout % must survive restore
    "pre_fe_feature_cols",         # lets FE Reset/Skip restore the original list
    "preprocess_built_model_keys", # which models had pipelines configured
    "engineered_feature_transforms",  # double-transform guard's map
    # Decisions a cohort switch parked for the next group's pages to claim
    # (primitives only: widget values, model keys, one label). A save made
    # between the switch and the rebuild used to drop them in silence.
    "cohort_decisions_pending",
    # -- the quarantine watermark (`STATE-041`) --
    # A methodological fact about the artifacts in the same archive, not a UI
    # preference: it records that results here were computed with the test-set
    # quarantine OFF. It was in NEITHER bucket, so a save dropped it, and a
    # restored session's manuscript suppressed the exploratory disclaimer and
    # asserted the test set "was frozen at data upload, before any feature
    # engineering or feature selection" over a feature selection that had seen
    # it. pages/10 reads `exploratory_mode or exploratory_used`, so persisting
    # the watermark keeps the disclosure true wherever the restore lands.
    # (exploratory_mode itself stays a deferred widget key — page 01's checkbox
    # binds to it and must not be assigned directly.)
    "exploratory_used",
    # A PRIOR seal's access record. The lockbox itself is saved, but a redrawn
    # seal's counter starts at zero and the history of the one it replaced
    # lives in this sibling key. Drop it on save and a restored session's
    # Methods goes back to claiming the held-out set was "accessed only for the
    # final evaluation" about data whose first one had already been opened —
    # the same disclosure `exploratory_used` above is persisted to protect.
    "test_lockbox_retired",
    # The EDA plausibility flag setting (`ml.physiology_reference`). A restore
    # without it would rerun the check at the default and change which columns
    # the saved session's report says were flagged.
    "plausibility_preset",
    # The models marked for the paper and the record of each test-set opening
    # for them (`utils.paper_marks.MARKS_KEY`). A decision, not a result: the
    # results that carried the test metrics are not saved, so without this a
    # restored session forgot which models were marked and that the test set
    # had been opened for them, and said it was "still sealed".
    "paper_marks",
)

# Deferred widget keys -- stored separately because Streamlit requires setting
# widget keys via _pending_widget_state_restore on the next rerun.
# SECURITY: API key fields are intentionally absent. Keys must never travel
# with a save file, even if the file never leaves the user's machine.
_SAFE_WIDGET_KEYS: Set[str] = {
    "llm_backend",
    "ollama_model",
    "ollama_url",
    "openai_model",
    "anthropic_model",
    "workflow_mode_selector",
    # Widget-keyed checkbox on Upload & Audit; restored via the deferred
    # mechanism so we never assign an already-instantiated widget's key.
    "exploratory_mode",
}

_PENDING_WIDGET_RESTORE_KEY = "_pending_widget_state_restore"

# Keys that are explicitly dropped on save. Some are unsafe (sklearn/torch
# pickles); others are ephemeral (derived metrics, UI caches).
_NEVER_PERSIST: Set[str] = {
    # Trained artifacts -- regenerated by re-running Page 06
    "trained_models", "fitted_estimators",
    "fitted_preprocessing_pipelines", "preprocessing_pipelines_by_model",
    "preprocessing_pipeline",
    # Splits -- regenerated from raw_data + split_config
    "X_train", "X_val", "X_test", "y_train", "y_val", "y_test",
    "feature_names", "feature_names_by_model",
    "train_indices", "val_indices", "test_indices", "target_label_encoder",
    # Derived metrics and evaluations
    "model_results", "cv_results",
    "permutation_importance", "partial_dependence", "explainability_robustness",
    "eda_results", "eda_insights",
    # Profiles & tables -- recomputed on Page 02 / Page 09
    "dataset_profile", "table1_df", "table1_metadata",
    "table1_custom_test_footnotes",
    # Export artifacts -- regenerated on Page 10
    "methods_section", "flow_diagram", "tripod_tracker", "latex_report",
    "report_data", "report_best_model", "report_model_selection",
    "report_explain_selection", "report_include_results", "report_include_llm",
    "shap_results", "shap_matplotlib_figs",
    "hypothesis_test_results", "sensitivity_seed_results",
    # Privacy-sensitive
    "openai_api_key", "anthropic_api_key",
}


# ---------------------------------------------------------------------------
# Save path
# ---------------------------------------------------------------------------

def _df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    # index=True: row identity IS the index label here. The lockbox seals index
    # LABELS (utils/test_lockbox.py) and a cohort run holds them too, so an
    # index dropped on save comes back renumbered 0..n-1 while the labels stay
    # where they were — naming different rows, with no error and an unchanged
    # lockbox signature. turbotab/archive.py:275-278 for the same decision.
    df.to_parquet(buf, index=True)
    return buf.getvalue()


def _row_label_dtype() -> Optional[str]:
    """The dtype of the index the saved row labels were drawn from, as a string.

    Saved beside every label list so restore can rebuild the labels as the type
    the index actually holds. Read from the same frame `_check_row_labels`
    checks against, so the two cannot disagree about which index is authoritative.
    """
    frame = _row_identity_reference()
    if frame is None:
        return None
    try:
        return str(frame.index.dtype)
    except Exception:
        return None


def _encode_row_labels(labels: Any) -> list:
    """Row labels as JSON scalars: ints stay ints, everything else is text.

    `json.dumps(default=str)` would turn a numpy int into a string, and a string
    label no longer matches an integer index on restore — a silent all-False
    membership. Timestamps become ISO text here and are rebuilt by
    `_decode_row_labels`, which is where the type is put back.
    """
    out = []
    for x in labels:
        if isinstance(x, bool):
            out.append(str(x))
        elif isinstance(x, int):
            out.append(x)
        elif hasattr(x, "item"):            # numpy scalar -> python scalar
            v = x.item()
            out.append(v if isinstance(v, int) else str(v))
        else:
            out.append(str(x))
    return out


def _decode_row_labels(labels: list, labels_dtype: Optional[str]) -> list:
    """Saved labels as the type the restored index holds.

    Datetime labels are the case this exists for. They save as text, and a text
    label passes `_check_row_labels` because pandas compares a string INTO a
    DatetimeIndex — but `train_row_mask` tests raw membership in a Python set,
    where `'2020-01-01 00:00:00'` is not `Timestamp('2020-01-01')`. Every sealed
    row silently became unsealed while the chip went on reporting the original
    count (`CONTRACT-005`, `MINE-002`). Reconstructing here makes the three
    functions agree; a reconstruction that fails leaves the labels alone and
    `_check_row_labels` refuses them loudly, which is the other honest ending.
    """
    if not labels_dtype or not labels:
        return list(labels)
    try:
        if "datetime64" in labels_dtype:
            rebuilt = pd.to_datetime(pd.Index(labels))
            if rebuilt.isna().any():
                return list(labels)
            return list(rebuilt)
        if labels_dtype.startswith("period") or labels_dtype.startswith("interval"):
            # Neither round-trips through text faithfully; leave them as saved
            # so the membership check refuses rather than guessing a type.
            return list(labels)
    except Exception:
        return list(labels)
    return list(labels)


def _encode_dataclass(obj: Any) -> Dict[str, Any]:
    """Convert a dataclass instance to a JSON-safe dict via asdict()."""
    return asdict(obj) if is_dataclass(obj) else dict(obj)


def _json_safe(obj: Any) -> Any:
    """Coerce a value to something json.dumps can handle.

    Unknown objects become strings so a single non-JSON-safe item doesn't
    block the entire save.
    """
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        pass
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _build_archive_members() -> Dict[str, bytes]:
    """Build {filename: bytes} for every archive member to write.

    Only reads from st.session_state. Does not mutate any state.
    """
    members: Dict[str, bytes] = {}
    saved_keys: list = []
    skipped_keys: list = []

    # --- DataFrames ---
    for key in _DATAFRAME_KEYS:
        value = st.session_state.get(key)
        if isinstance(value, pd.DataFrame) and len(value) > 0:
            members[f"data/{key}.parquet"] = _df_to_parquet_bytes(value)
            saved_keys.append(key)

    # --- datasets_registry (Dict[Any, DataFrame]) ---
    registry = st.session_state.get("datasets_registry") or {}
    if isinstance(registry, dict) and registry:
        index = {}
        for i, (dataset_id, df) in enumerate(registry.items()):
            if isinstance(df, pd.DataFrame) and len(df) > 0:
                member_name = f"datasets/entry_{i}.parquet"
                members[member_name] = _df_to_parquet_bytes(df)
                index[str(dataset_id)] = member_name
        if index:
            members["datasets/index.json"] = json.dumps(index, indent=2).encode("utf-8")
            saved_keys.append("datasets_registry")

    # --- Dataclass configs ---
    config: Dict[str, Any] = {}
    for key in _DATACLASS_KEYS:
        value = st.session_state.get(key)
        if value is None:
            continue
        try:
            config[key] = _encode_dataclass(value)
            saved_keys.append(key)
        except Exception:
            skipped_keys.append(key)

    # --- Plain config keys ---
    for key in _PLAIN_KEYS:
        if key not in st.session_state:
            continue
        value = st.session_state[key]
        config[key] = _json_safe(value)
        saved_keys.append(key)

    members["config.json"] = json.dumps(config, indent=2, default=str).encode("utf-8")

    # --- Safe widget state (LLM model selection, but NOT API keys) ---
    widget_state: Dict[str, Any] = {}
    for key in _SAFE_WIDGET_KEYS:
        if key in st.session_state:
            widget_state[key] = _json_safe(st.session_state[key])
    members["widget_state.json"] = json.dumps(widget_state, indent=2).encode("utf-8")

    # --- Coaching ledger ---
    ledger = st.session_state.get("insight_ledger")
    if ledger is not None and hasattr(ledger, "to_list"):
        try:
            members["coaching.json"] = json.dumps(
                ledger.to_list(), indent=2, default=str
            ).encode("utf-8")
            saved_keys.append("insight_ledger")
        except Exception:
            skipped_keys.append("insight_ledger")

    # --- Workflow provenance ---
    provenance = st.session_state.get("workflow_provenance")
    if provenance is not None and hasattr(provenance, "to_dict"):
        try:
            members["provenance.json"] = json.dumps(
                provenance.to_dict(), indent=2, default=str
            ).encode("utf-8")
            saved_keys.append("workflow_provenance")
        except Exception:
            skipped_keys.append("workflow_provenance")

    def _json_metric(x: Any) -> Any:
        """Keep numbers numeric; stringify only what JSON cannot hold."""
        if isinstance(x, bool):
            return bool(x)
        if isinstance(x, (int, float)):
            return x
        if hasattr(x, "item"):
            v = x.item()
            return v if isinstance(v, (int, float, bool)) else str(v)
        return str(x)

    def _json_scalar(x: Any) -> Any:
        if isinstance(x, bool):
            return str(x)
        if isinstance(x, int):
            return x
        if hasattr(x, "item"):              # numpy scalar -> python scalar
            v = x.item()
            return v if isinstance(v, int) else str(v)
        return str(x)

    # --- Test-set lockbox (schema 2.1) ---
    # The sealed holdout must survive a save/restore VERBATIM: re-drawing it
    # with a lost non-default fraction would silently change the test set that
    # every prior result was scored on. Labels are coerced to plain int/str
    # here because json.dumps(default=str) would turn numpy ints into strings,
    # and string labels would no longer match the dataframe's integer index on
    # restore (a silent all-False membership).
    lockbox = st.session_state.get("test_lockbox")
    if isinstance(lockbox, dict) and lockbox.get("labels") is not None:
        try:
            # THE WHOLE RECORD, not a hand-kept list of its fields. Enumerating
            # them meant every field added to the seal after this function was
            # written was dropped on restore: `opened_count`/`opened_at` came
            # back at zero, so the chip said "not opened yet" and the Methods
            # sentence re-asserted "accessed only for the final evaluation" at a
            # true count of four; `seal_basis`/`undetermined_because` came back
            # absent, so a seal that had disclosed an unreadable grain rendered
            # as a clean lock over the same leak (`SWEEP-008`). Anything the
            # seal carries is saved; the fields below are only NORMALIZED.
            encoded = {k: _json_safe(v) for k, v in lockbox.items()
                       if k != "labels"}
            encoded.update({
                "labels": _encode_row_labels(lockbox["labels"]),
                # The labels' TYPE, so they come back as the type the index
                # holds. Without it a DatetimeIndex seal round-tripped as
                # strings that `_check_row_labels` accepted (a str compares
                # equal into a DatetimeIndex) and `train_row_mask` never
                # matched: 10 sealed rows became 0 while the chip went on
                # reporting 10 (`CONTRACT-005`, `MINE-002`).
                "labels_dtype": _row_label_dtype(),
                "fraction": float(lockbox.get("fraction", 0.15)),
                "seed": int(lockbox.get("seed", 42)),
                "n_total": int(lockbox.get("n_total", 0)),
                "n_test": int(lockbox.get("n_test", len(lockbox["labels"]))),
                "signature": str(lockbox.get("signature", "")),
                "stratified": bool(lockbox.get("stratified", False)),
                "fraction_requested": float(lockbox.get("fraction_requested",
                                                        lockbox.get("fraction", 0.15))),
                "target_col": str(lockbox.get("target_col") or ""),
                "strata": [str(c) for c in (lockbox.get("strata") or [])],
                "strata_requested": [str(c) for c in (lockbox.get("strata_requested") or [])],
                "group_col": (str(lockbox["group_col"])
                              if lockbox.get("group_col") else None),
                "group_kind": (str(lockbox["group_kind"])
                               if lockbox.get("group_kind") else None),
                "group_noun": (str(lockbox["group_noun"])
                               if lockbox.get("group_noun") else None),
                "n_test_groups": (int(lockbox["n_test_groups"])
                                  if lockbox.get("n_test_groups") is not None else None),
                "opened_count": int(lockbox.get("opened_count", 0) or 0),
                "opened_at": [str(x) for x in (lockbox.get("opened_at") or [])],
            })
            members["lockbox.json"] = json.dumps(encoded, indent=2).encode("utf-8")
            saved_keys.append("test_lockbox")
        except Exception:
            skipped_keys.append("test_lockbox")

    # --- Active cohort run (schema 2.1) ---
    # A run is "same question, different people", and the people are held as
    # index labels. Dropping it on restore does not merely lose a setting: the
    # restored session silently reports the WHOLE study to a researcher who
    # saved a one-group analysis, and the banked comparison runs go with it.
    run = st.session_state.get("cohort_run")
    if isinstance(run, dict) and run.get("labels"):
        try:
            members["cohort.json"] = json.dumps({
                "column": str(run["column"]),
                "value": _json_scalar(run.get("value")),
                "label": str(run["label"]),
                "labels": _encode_row_labels(run["labels"]),
                "labels_dtype": _row_label_dtype(),
                "n_rows": int(run.get("n_rows", len(run["labels"]))),
                "n_total": int(run.get("n_total", 0)),
                "position": int(run.get("position", 1)),
                "of": int(run.get("of", 1)),
                "order": [str(x) for x in (run.get("order") or [])],
                "target_col": str(run.get("target_col") or ""),
                "dropped_features": [str(x) for x in (run.get("dropped_features") or [])],
            }, indent=2).encode("utf-8")
            saved_keys.append("cohort_run")
        except Exception:
            skipped_keys.append("cohort_run")

    # Banked comparison runs. Without these the restored session can show one
    # group's result with nothing to compare it to, and the researcher re-runs
    # a cohort they had already finished.
    # Read from session_manager's own view of state rather than through
    # utils.cohorts, which holds its own streamlit reference — the saver must
    # serialize the state it is actually looking at.
    _runs = [r for r in (st.session_state.get("cohort_runs_done") or [])
             if is_dataclass(r)]
    if _runs:
        try:
            members["cohort_runs.json"] = json.dumps([{
                "column": r.column, "label": r.label,
                "n_train": int(r.n_train), "n_test": int(r.n_test),
                "dropped_features": list(r.dropped_features),
                "completed": bool(r.completed),
                # NOT _json_scalar: that coerces to str to keep index LABELS
                # matching an integer index, and a metric must stay numeric or
                # the comparison table formats "0.71" as text and f"{v:.3f}"
                # raises on it.
                "metrics": {str(k): _json_metric(v) for k, v in r.metrics.items()},
                "target_col": r.target_col, "task_type": r.task_type,
                "data_fingerprint": str(r.data_fingerprint),
            } for r in _runs], indent=2).encode("utf-8")
            saved_keys.append("cohort_runs_done")
        except Exception:
            skipped_keys.append("cohort_runs_done")

    # The engineering recipe. Without it a restored session's cohort switch
    # reverts to dropping every engineered feature while the button still
    # promises a rebuild.
    _steps = [x for x in (st.session_state.get("fe_recipe") or []) if is_dataclass(x)]
    if _steps:
        try:
            members["fe_recipe.json"] = json.dumps([{
                "kind": x.kind, "params": x.params,
                "produced": list(x.produced), "mode": x.mode,
            } for x in _steps], indent=2, default=str).encode("utf-8")
            saved_keys.append("fe_recipe")
        except Exception:
            skipped_keys.append("fe_recipe")

    # How the working table came to be. Restoring the table without its account
    # would put the researcher back in front of numbers with no explanation of
    # where they came from — which is the state this ledger exists to end.
    try:
        from utils import table_ledger as _tl
        _ledger_rows = _tl.to_list()
        if _ledger_rows:
            members["table_ledger.json"] = json.dumps(
                _ledger_rows, indent=2, default=str).encode("utf-8")
            saved_keys.append("working_table_ledger")
    except Exception:
        skipped_keys.append("working_table_ledger")

    # --- Coach evidence probe (schema 2.1) ---
    probe = st.session_state.get("coach_probe_result")
    if probe is not None and is_dataclass(probe):
        try:
            members["coach_probe.json"] = json.dumps(
                _json_safe(asdict(probe)), indent=2
            ).encode("utf-8")
            saved_keys.append("coach_probe_result")
        except Exception:
            skipped_keys.append("coach_probe_result")

    # --- Manifest (written last so it can reference what landed) ---
    manifest = {
        "schema_version": SAVE_SCHEMA_VERSION,
        # Whether the parquet members carry their index. Archives written before
        # this flag existed do not, and the restore cannot tell a renumbered
        # frame from an untouched one after the fact — so the flag, not a guess,
        # decides whether label-identified state may be restored.
        _INDEX_PRESERVED_FLAG: True,
        "saved_at": datetime.now().isoformat(),
        "workflow_step": str(st.session_state.get("current_page", "Unknown")),
        "saved_keys": sorted(set(saved_keys)),
        "skipped_keys": sorted(set(skipped_keys)),
        "members": sorted(members.keys()),
    }
    members["manifest.json"] = json.dumps(manifest, indent=2).encode("utf-8")

    return members


def _pack_zip(members: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Write manifest first so readers can stream-validate it.
        ordered = sorted(members.keys(), key=lambda n: (n != "manifest.json", n))
        for name in ordered:
            zf.writestr(name, members[name])
    return buf.getvalue()


def _collect_session_data() -> Tuple[bytes, Dict[str, Any]]:
    """Build the archive. Returns (bytes, manifest_dict)."""
    members = _build_archive_members()
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    return _pack_zip(members), manifest


# ---------------------------------------------------------------------------
# Load path
# ---------------------------------------------------------------------------

class SessionLoadError(Exception):
    """Raised when an uploaded session file is invalid or unsafe."""


def _looks_like_pickle(head: bytes) -> bool:
    """Heuristic: legacy pickle files start with opcode 0x80 (PROTO).

    Used only to show a helpful migration error, never to trigger any
    pickle machinery.
    """
    return len(head) >= 2 and head[0] == 0x80 and head[1] in (0x02, 0x03, 0x04, 0x05)


def _validate_zip(zf: zipfile.ZipFile) -> None:
    """Fail fast on path traversal, zip bombs, or sketchy member counts."""
    infos = zf.infolist()
    if len(infos) > _MAX_MEMBERS:
        raise SessionLoadError(
            f"Archive has {len(infos)} members (max {_MAX_MEMBERS})."
        )
    total_uncompressed = 0
    for info in infos:
        name = info.filename
        # Reject absolute paths, parent-dir traversal, and NUL bytes.
        if name.startswith("/") or ".." in name.replace("\\", "/").split("/") or "\x00" in name:
            raise SessionLoadError(f"Unsafe member path: {name!r}")
        if info.file_size < 0:
            raise SessionLoadError(f"Member {name!r} reports negative size.")
        total_uncompressed += info.file_size
        if total_uncompressed > _MAX_EXTRACTED_BYTES:
            raise SessionLoadError(
                "Archive uncompressed size exceeds safety cap "
                f"({_MAX_EXTRACTED_BYTES // (1024 * 1024)} MB)."
            )


def _reload_limit_bytes() -> int:
    """The largest archive THIS deployment can actually take back on upload.

    Two ceilings stand in front of a reload and the smaller one decides:
    Streamlit's `server.maxUploadSize`, which refuses the POST with a generic
    413 before a line of app code runs, and `_MAX_UPLOAD_BYTES` above. The
    server value is read rather than restated here because it moves with the
    deployment -- see the note in .streamlit/config.toml about why it must sit
    ABOVE the app's own thresholds -- and a promise made at save time against a
    number that has since moved is worse than no promise.

    An unreadable option falls back to `_MAX_UPLOAD_BYTES`, never to
    "unlimited". This is the same argument utils/admission.py makes about a
    failed memory probe: a ceiling that could not be verified must not be
    reported as one that was checked. `_MAX_UPLOAD_BYTES` is the honest answer
    because it holds whatever the server is configured to allow.
    """
    try:
        server_mb = int(st.get_option("server.maxUploadSize"))
    except Exception:
        # No Streamlit config reachable (bare import, a test's fake `st`, an
        # option removed upstream). Report the cap we can still guarantee.
        return _MAX_UPLOAD_BYTES
    return min(server_mb * 1024 * 1024, _MAX_UPLOAD_BYTES)


def _reload_refusal(archive_bytes: bytes) -> Optional[str]:
    """Why a just-built archive could not be re-uploaded, or None if it could.

    Save and load knew different things, and the gap read to the user as
    success. Load applies three independent gates -- the over-the-wire size
    here, and the uncompressed total and the member count inside `_validate_zip`
    -- while save tested only the first, and called the result "very large"
    rather than "unreloadable". Parquet compresses several-fold, so an omics
    session sits comfortably under the compressed cap and is still refused on
    the uncompressed sum; and one member per `datasets_registry` entry means a
    busy session trips the member cap with a small file. Two of the three doors
    were invisible at save time.

    So this runs the produced bytes through `_validate_zip` itself rather than
    restating its rules: the save-side answer cannot drift from the load-side
    rules as those rules change. Only the ZIP central directory is read --
    nothing is decompressed -- so the cost is negligible on any real session.
    """
    limit = _reload_limit_bytes()
    if len(archive_bytes) > limit:
        return (
            f"It is {_format_size(len(archive_bytes))}, over this deployment's "
            f"{limit // (1024 * 1024)} MB limit on uploads."
        )
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            _validate_zip(zf)
    except SessionLoadError as exc:
        return str(exc)
    except Exception as exc:
        # Total by construction: this runs inside the save branch, and anything
        # raised out of here would be caught as "Error saving session" and take
        # the download button down with it -- turning a warning into the refused
        # save this design deliberately avoids. The load path would meet the
        # same unreadable archive, so reporting it is also the honest answer.
        return f"The archive could not be read back ({exc})."
    return None


def _read_json(zf: zipfile.ZipFile, name: str) -> Any:
    with zf.open(name) as f:
        return json.loads(f.read().decode("utf-8"))


def _read_parquet(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with zf.open(name) as f:
        return pd.read_parquet(io.BytesIO(f.read()))


def _row_identity_reference() -> Optional[pd.DataFrame]:
    """The restored frame whose index the saved row labels are read against.

    raw_data first: the lockbox and the cohort run are both drawn full-study
    (utils/session_state.get_data(full_study=True)), and every narrower frame is
    a row subset of it, so it is the frame every saved label must be found in.
    """
    for key in _DATAFRAME_KEYS:
        value = st.session_state.get(key)
        if isinstance(value, pd.DataFrame) and len(value) > 0:
            return value
    return None


def _check_row_labels(labels: list, index_preserved: bool) -> None:
    """Raise unless the saved row labels still name rows in the restored data.

    A label-identified set — the sealed holdout, a cohort run — is only
    meaningful against the index it was drawn on. Labels that survive a restore
    into a renumbered frame do not fail: they select whoever now sits at those
    positions, and every downstream count keeps reporting the original n. So the
    absence of a saved index cannot be treated as probably-fine; it is refused,
    and the caller's warning tells the user what to re-do.
    """
    frame = _row_identity_reference()
    if frame is None:
        # No data came back with the archive, so no rows are being claimed yet.
        # Whatever the user loads next is checked by the lockbox's own signature.
        return
    if not index_preserved:
        raise ValueError(
            "this archive was saved before row identity was persisted, so its "
            "rows came back renumbered 0..n-1 and the saved labels can no "
            "longer be matched to them")
    # Membership by exact VALUE, not by `in` against the Index. `in` coerces —
    # the string '2020-01-01 00:00:00' compares equal into a DatetimeIndex — and
    # every consumer of these labels (`train_row_mask`, the cohort mask) tests
    # them in a plain Python set, where it does not. The permissive check passed
    # labels that then matched nothing at all, which is the one outcome this
    # function exists to prevent (`CONTRACT-005`).
    known = set(frame.index)
    missing = [lbl for lbl in labels if lbl not in known]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(labels)} saved row labels are absent from "
            f"the restored data (e.g. {missing[:3]})")


def _reconstruct_dataclass(key: str, data: Dict[str, Any]) -> Any:
    """Rebuild a known dataclass from a dict, ignoring unknown keys."""
    module_name, class_name = _DATACLASS_KEYS[key]
    import importlib
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    valid = set(cls.__dataclass_fields__.keys())
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls(**filtered)


def _clear_downstream_state() -> None:
    """Clear derived/trained state so a restored session starts clean.

    Called before applying restored values. Uses existing reset helper
    then also removes any of our never-persist keys that weren't covered.
    """
    try:
        from utils.session_state import reset_data_dependent_state
        reset_data_dependent_state()
    except Exception:
        pass
    for key in _NEVER_PERSIST:
        st.session_state.pop(key, None)
    # Invalidation bookkeeping from the pre-load session must not survive into
    # the restored one: a stale fingerprint could trigger (or suppress) a
    # spurious downstream reset on the next set_data call.
    st.session_state.pop("_raw_data_fingerprint", None)   # recomputed below
    st.session_state.pop("_working_table_source_id", None)


def _mark_working_table_as_current() -> None:
    """Tell page 01 the restored working table is already up to date.

    _clear_downstream_state drops _working_table_source_id, which is right for
    a stale one and wrong once the session's own working_table has been
    restored beside it. Without this, the first visit to Upload & Audit sees
    "no source id" and rebuilds the working table from the ORIGINAL uploaded
    file — throwing away every cleaning action — then calls set_data() with it.
    Same columns, different content, so set_data clears the active cohort run
    and moves the data fingerprint, which also makes every banked run fail the
    read-time question filter and vanish from the comparison table. All of it
    silent, and all of it on the app's home page.
    """
    try:
        if st.session_state.get("working_table") is None:
            return
        registry = st.session_state.get("datasets_registry") or {}
        if len(registry) == 1:
            st.session_state["_working_table_source_id"] = next(iter(registry))
    except Exception:
        pass


def _restore_session_data(archive_bytes: bytes) -> Tuple[int, Dict[str, Any], list]:
    """Parse archive, validate, apply to st.session_state.

    Returns (restored_count, manifest, warnings) — warnings is a list of
    human-readable strings for members that were present but could not be
    restored (surfaced in the sidebar; a partial restore must never be
    silent).
    Raises SessionLoadError on any validation failure.
    """
    if len(archive_bytes) > _MAX_UPLOAD_BYTES:
        raise SessionLoadError(
            f"File too large ({len(archive_bytes) // (1024 * 1024)} MB; "
            f"max {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."
        )

    head = archive_bytes[:4]
    if _looks_like_pickle(head):
        raise SessionLoadError(
            "This looks like an old .pkl session from a previous app version. "
            "For security reasons the app no longer loads pickle files. "
            "Re-run your analysis and use Save Progress to create a new "
            f".{SAVE_EXTENSION} file."
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise SessionLoadError(f"Not a valid session archive: {exc}") from exc

    with zf:
        _validate_zip(zf)
        names = set(zf.namelist())

        if "manifest.json" not in names:
            raise SessionLoadError("Archive is missing manifest.json.")
        manifest = _read_json(zf, "manifest.json")
        version = str(manifest.get("schema_version", ""))
        if version not in _ACCEPTED_SCHEMA_VERSIONS:
            raise SessionLoadError(
                f"Unsupported session schema version {version!r} "
                f"(this app writes {SAVE_SCHEMA_VERSION!r} and accepts "
                f"{sorted(_ACCEPTED_SCHEMA_VERSIONS)})."
            )
        index_preserved = bool(manifest.get(_INDEX_PRESERVED_FLAG, False))

        # Clear derived/trained state up front.
        _clear_downstream_state()
        restored = 0
        warnings: list = []

        # --- DataFrames ---
        for key in _DATAFRAME_KEYS:
            member = f"data/{key}.parquet"
            if member in names:
                st.session_state[key] = _read_parquet(zf, member)
                restored += 1
        # Banked cohort runs are keyed on the data fingerprint, so it has to be
        # rebuilt here or every restored run reads as belonging to other data
        # and is filtered out of the comparison table.
        if st.session_state.get("raw_data") is not None:
            try:
                from utils.session_state import _content_fingerprint
                st.session_state["_raw_data_fingerprint"] = _content_fingerprint(
                    st.session_state["raw_data"])
            except Exception:
                pass

        # --- datasets_registry ---
        if "datasets/index.json" in names:
            index = _read_json(zf, "datasets/index.json")
            registry: Dict[str, pd.DataFrame] = {}
            if isinstance(index, dict):
                for dataset_id, member in index.items():
                    # Defense-in-depth: only read members that actually exist
                    # and are inside the datasets/ prefix.
                    if (
                        isinstance(member, str)
                        and member.startswith("datasets/")
                        and member in names
                    ):
                        registry[str(dataset_id)] = _read_parquet(zf, member)
            if registry:
                st.session_state["datasets_registry"] = registry
                restored += 1

        # --- Config (dataclasses + plain) ---
        if "config.json" in names:
            config = _read_json(zf, "config.json")
            if isinstance(config, dict):
                for key, value in config.items():
                    if key in _DATACLASS_KEYS and isinstance(value, dict):
                        try:
                            st.session_state[key] = _reconstruct_dataclass(key, value)
                            restored += 1
                        except Exception:
                            pass
                    elif key in _PLAIN_KEYS:
                        st.session_state[key] = value
                        restored += 1
                    # unknown keys are silently ignored

        # --- Widget state (deferred) ---
        if "widget_state.json" in names:
            widgets = _read_json(zf, "widget_state.json")
            if isinstance(widgets, dict):
                safe_widgets = {
                    k: v for k, v in widgets.items() if k in _SAFE_WIDGET_KEYS
                }
                if safe_widgets:
                    st.session_state[_PENDING_WIDGET_RESTORE_KEY] = safe_widgets
                    restored += len(safe_widgets)

        # --- Coaching ledger ---
        if "coaching.json" in names:
            items = _read_json(zf, "coaching.json")
            if isinstance(items, list):
                from utils.insight_ledger import InsightLedger
                st.session_state["insight_ledger"] = InsightLedger.from_list(items)
                restored += 1

        # --- Workflow provenance ---
        if "provenance.json" in names:
            data = _read_json(zf, "provenance.json")
            if isinstance(data, dict):
                try:
                    from utils.workflow_provenance import WorkflowProvenance
                    st.session_state["workflow_provenance"] = WorkflowProvenance.from_dict(data)
                    restored += 1
                except Exception:
                    warnings.append(
                        "Workflow record could not be restored — the manuscript "
                        "compiler will start from what you re-run."
                    )

        # --- Active cohort run (absent in files saved before cohort runs) ---
        if "cohort.json" in names:
            try:
                data = _read_json(zf, "cohort.json")
                labels = data.get("labels")
                if not isinstance(labels, list) or not labels:
                    raise ValueError("cohort has no rows")
                labels = _decode_row_labels(labels, data.get("labels_dtype"))
                # Same row-identity check as the lockbox below: a run whose
                # labels have been renumbered under it reports one group's name
                # over another group's rows.
                _check_row_labels(labels, index_preserved)
                st.session_state["cohort_run"] = {
                    "column": str(data["column"]),
                    "value": data.get("value"),
                    "label": str(data.get("label", "")),
                    "labels": list(labels),
                    "n_rows": int(data.get("n_rows", len(labels))),
                    "n_total": int(data.get("n_total", 0)),
                    "position": int(data.get("position", 1)),
                    "of": int(data.get("of", 1)),
                    "order": list(data.get("order") or []),
                    "target_col": str(data.get("target_col") or ""),
                    "dropped_features": list(data.get("dropped_features") or []),
                }
                restored += 1
            except Exception as exc:
                warnings.append(
                    f"The saved one-group run could not be restored ({exc}). "
                    "This session now covers the WHOLE study — re-select your "
                    "group on Upload & Audit before reading any result."
                )

        if "cohort_runs.json" in names:
            try:
                from utils.cohorts import CohortRun
                st.session_state["cohort_runs_done"] = [
                    CohortRun(
                        column=str(d["column"]), label=str(d["label"]),
                        n_train=int(d.get("n_train", 0)),
                        n_test=int(d.get("n_test", 0)),
                        dropped_features=list(d.get("dropped_features") or []),
                        completed=bool(d.get("completed", True)),
                        metrics=dict(d.get("metrics") or {}),
                        target_col=str(d.get("target_col") or ""),
                        task_type=str(d.get("task_type") or ""),
                        data_fingerprint=str(d.get("data_fingerprint") or ""),
                    )
                    for d in _read_json(zf, "cohort_runs.json")
                ]
                restored += 1
            except Exception as exc:
                warnings.append(
                    f"Saved comparison runs could not be restored ({exc}). "
                    "Any group you had already analyzed will need re-running."
                )

        if "fe_recipe.json" in names:
            try:
                from utils.replay import Step
                st.session_state["fe_recipe"] = [
                    Step(kind=str(d["kind"]), params=dict(d.get("params") or {}),
                         produced=list(d.get("produced") or []),
                         mode=str(d.get("mode") or "pure"))
                    for d in _read_json(zf, "fe_recipe.json")
                ]
                restored += 1
            except Exception as exc:
                warnings.append(
                    f"The feature-engineering recipe could not be restored "
                    f"({exc}). Switching cohorts will not rebuild your "
                    f"engineered features until you recreate them.")

        if "table_ledger.json" in names:
            try:
                from utils import table_ledger as _tl
                _tl.from_list(_read_json(zf, "table_ledger.json"))
                restored += 1
            except Exception as exc:
                warnings.append(
                    f"The record of how your working table was assembled could "
                    f"not be restored ({exc}). The table itself is unchanged; "
                    f"only its history is missing.")

        # --- Test-set lockbox (schema 2.1; absent in 2.0 files) ---
        if "lockbox.json" in names:
            try:
                data = _read_json(zf, "lockbox.json")
                labels = data.get("labels")
                if not isinstance(labels, list) or not labels:
                    raise ValueError("lockbox has no labels")
                labels = _decode_row_labels(labels, data.get("labels_dtype"))
                # Before the seal is applied to rows: the labels have to name
                # the same rows they were drawn on. A seal over the wrong rows
                # is worse than no seal, because the chip goes on reporting the
                # original n while the held-out metric is scored on rows the
                # model trained on.
                _check_row_labels(labels, index_preserved)
                # Carried WHOLE, for the same reason the save carries it whole:
                # a restored seal that has forgotten how often it was opened,
                # or that its basis was `undetermined`, goes on rendering a
                # clean lock over the leak it had already disclosed
                # (`SWEEP-008`). Only the fields consumers index numerically
                # are normalized; anything else the seal carries survives.
                _restored_lb = dict(data)
                _restored_lb.pop("labels_dtype", None)
                _restored_lb.update({
                    "labels": list(labels),
                    "fraction": float(data.get("fraction", 0.15)),
                    "seed": int(data.get("seed", 42)),
                    "n_total": int(data.get("n_total", 0)),
                    "n_test": int(data.get("n_test", len(labels))),
                    "signature": str(data.get("signature", "")),
                    "stratified": bool(data.get("stratified", False)),
                    "fraction_requested": float(data.get("fraction_requested",
                                                         data.get("fraction", 0.15))),
                    "target_col": data.get("target_col") or None,
                    "strata": list(data.get("strata") or []),
                    "strata_requested": list(data.get("strata_requested") or []),
                    "group_col": data.get("group_col") or None,
                    "group_kind": data.get("group_kind") or None,
                    "group_noun": data.get("group_noun") or None,
                    "n_test_groups": data.get("n_test_groups"),
                    "opened_count": int(data.get("opened_count", 0) or 0),
                    "opened_at": list(data.get("opened_at") or []),
                })
                st.session_state["test_lockbox"] = _restored_lb
                # Keep the fraction key coherent with the restored lockbox even
                # if config.json predates it or disagrees.
                st.session_state["test_lockbox_fraction"] = float(
                    data.get("fraction", 0.15)
                )
                restored += 1
            except Exception as exc:
                warnings.append(
                    f"Sealed test set could not be restored ({exc}) — it will "
                    "be re-drawn from the saved seed and fraction on Upload & "
                    "Audit."
                )

        # --- Coach evidence probe (schema 2.1) ---
        if "coach_probe.json" in names:
            try:
                data = _read_json(zf, "coach_probe.json")
                from ml.coach_probe import ProbeResult
                valid = set(ProbeResult.__dataclass_fields__.keys())
                st.session_state["coach_probe_result"] = ProbeResult(
                    **{k: v for k, v in data.items() if k in valid}
                )
                restored += 1
            except Exception:
                warnings.append(
                    "Coach probe evidence could not be restored — re-run the "
                    "evidence probe on Preprocess (~10 s)."
                )

        _retire_tda_features(warnings)

    _mark_working_table_as_current()
    return restored, manifest, warnings


# ---------------------------------------------------------------------------
# Retired options
# ---------------------------------------------------------------------------

#: Columns Feature Engineering's Topological Data Analysis tab made, before #187
#: removed it (`TDA_H0_entropy`, `TDA_H1_wasserstein_amplitude`, ...).
_TDA_PREFIX = "TDA_"


def _is_tda(name: Any) -> bool:
    return str(name).startswith(_TDA_PREFIX)


def _is_tda_log(entry: Any) -> bool:
    return str(entry).lstrip().upper().startswith("TDA")


def _retire_tda_features(warnings: list) -> None:
    """Load a session that carries TDA features, without them, and say so.

    The tab computed its features on ONE point cloud for the whole dataset and
    copied them onto every row, so each column was a constant that told a model
    nothing about anyone. The option is gone; a session saved while it existed
    must still load, so its columns, names, log lines and recipe steps are
    dropped here and the researcher is told in plain words, rather than a model
    being refitted on a column the app no longer makes.
    """
    ss = st.session_state
    dropped: list = []

    def _note(names) -> None:
        for n in names:
            if n not in dropped:
                dropped.append(str(n))

    df = ss.get("df_engineered")
    if isinstance(df, pd.DataFrame):
        cols = [c for c in df.columns if _is_tda(c)]
        if cols:
            ss["df_engineered"] = df.drop(columns=cols)
            _note(cols)

    for key in ("engineered_feature_names", "selected_features", "pre_fe_feature_cols"):
        names = ss.get(key)
        if isinstance(names, list) and any(_is_tda(n) for n in names):
            _note(n for n in names if _is_tda(n))
            ss[key] = [n for n in names if not _is_tda(n)]

    dc = ss.get("data_config")
    if dc is not None and any(_is_tda(c) for c in (getattr(dc, "feature_cols", None) or [])):
        _note(c for c in dc.feature_cols if _is_tda(c))
        dc.feature_cols = [c for c in dc.feature_cols if not _is_tda(c)]

    transforms = ss.get("engineered_feature_transforms")
    if isinstance(transforms, dict):
        kept = {k: v for k, v in transforms.items() if not _is_tda(k) and v != "tda"}
        if len(kept) != len(transforms):
            _note(k for k in transforms if k not in kept)
            ss["engineered_feature_transforms"] = kept

    for cfg in (ss.get("preprocessing_config_by_model") or {}).values():
        if isinstance(cfg, dict) and isinstance(cfg.get("numeric_features"), list):
            if any(_is_tda(c) for c in cfg["numeric_features"]):
                _note(c for c in cfg["numeric_features"] if _is_tda(c))
                cfg["numeric_features"] = [c for c in cfg["numeric_features"] if not _is_tda(c)]

    steps_dropped = False
    recipe = ss.get("fe_recipe")
    if isinstance(recipe, list) and any(getattr(s, "kind", "") == "tda" for s in recipe):
        for s in recipe:
            if getattr(s, "kind", "") == "tda":
                _note(getattr(s, "produced", []) or [])
        ss["fe_recipe"] = [s for s in recipe if getattr(s, "kind", "") != "tda"]
        steps_dropped = True

    # The record the Methods section is written from: a TDA line there would
    # name a technique the analysis can no longer contain.
    log_dropped = False
    for entry in ss.get("methodology_log") or []:
        details = entry.get("details") if isinstance(entry, dict) else None
        if isinstance(details, dict) and isinstance(details.get("techniques"), list):
            kept = [t for t in details["techniques"] if not _is_tda_log(t)]
            if len(kept) != len(details["techniques"]):
                details["techniques"] = kept
                log_dropped = True
    ledger = ss.get("insight_ledger")
    for ins in (getattr(ledger, "_insights", None) or []):
        details = getattr(ins, "resolution_details", None)
        if isinstance(details, dict) and isinstance(details.get("techniques"), list):
            kept = [t for t in details["techniques"] if not _is_tda_log(t)]
            if len(kept) != len(details["techniques"]):
                details["techniques"] = kept
                log_dropped = True
    prov = ss.get("workflow_provenance")
    fe = getattr(prov, "feature_engineering", None)
    if fe is not None and any(_is_tda_log(t) for t in (fe.transforms_applied or [])):
        fe.transforms_applied = [t for t in fe.transforms_applied if not _is_tda_log(t)]
        log_dropped = True
    fs = getattr(prov, "feature_selection", None)
    if fs is not None and any(_is_tda(c) for c in (fs.features_kept or [])):
        _note(c for c in fs.features_kept if _is_tda(c))
        fs.features_kept = [c for c in fs.features_kept if not _is_tda(c)]

    if not (dropped or steps_dropped or log_dropped):
        return
    shown = ", ".join(dropped[:4]) + (f" and {len(dropped) - 4} more" if len(dropped) > 4 else "")
    warnings.append(
        "This session had Topological Data Analysis (TDA) features"
        + (f" ({shown})" if shown else "")
        + ". The app no longer offers TDA features: each was one number computed for "
        "the whole dataset and copied onto every row, so it told the models nothing "
        "about any one person. They were not restored; the rest of the session was. "
        "Rebuild the pipelines on Preprocess and retrain before reading any result."
    )


# ---------------------------------------------------------------------------
# Public UI
# ---------------------------------------------------------------------------

def _format_size(n_bytes: int) -> str:
    if n_bytes < 1024:
        return f"{n_bytes} B"
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.1f} KB"
    return f"{n_bytes / (1024 * 1024):.1f} MB"


def render_session_controls() -> None:
    """Render save/load session controls in sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💾 Session Management")
    st.sidebar.markdown("""
    <style>
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button,
    section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button,
    section[data-testid="stSidebar"] button[kind],
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
    section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #f8fafc !important;
        border: 1px solid rgba(148, 163, 184, 0.55) !important;
        color: #0f172a !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button *,
    section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button *,
    section[data-testid="stSidebar"] button[kind] *,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] *,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] *,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] label,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] div {
        color: #0f172a !important;
        fill: #0f172a !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover,
    section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button:hover,
    section[data-testid="stSidebar"] button[kind]:hover,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        background: #e2e8f0 !important;
        color: #020617 !important;
        border-color: rgba(100, 116, 139, 0.75) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    restore_notice = st.session_state.pop("session_restore_notice", None)
    if restore_notice:
        saved_at = restore_notice.get("saved_at", "Unknown")
        saved_date = saved_at[:10] if saved_at != "Unknown" else "Unknown"
        workflow_step = restore_notice.get("workflow_step", "Unknown")
        restored_count = restore_notice.get("restored_count", 0)

        # Resume checklist: say exactly what came back and which clicks
        # regenerate the rest. Results are re-computed, never deserialized —
        # that is the format's safety contract.
        lb = st.session_state.get("test_lockbox") or {}
        lockbox_line = (
            f"- 🔒 **Test set restored:** the same {lb.get('fraction', 0):.0%} "
            f"holdout (n={lb.get('n_test', 0)}) — results stay comparable\n"
            if lb.get("labels") else
            "- 🔒 Test set will be re-drawn from the saved seed on Upload & Audit\n"
        )
        built = st.session_state.get("preprocess_built_model_keys") or []
        built_line = (
            f"- ⚙️ Pipeline configs ready for: **{', '.join(map(str, built))}**\n"
            if built else ""
        )
        st.sidebar.success(
            f"✅ **Session Restored** (saved {saved_date}, "
            f"{restored_count} items, last step: {workflow_step})\n\n"
            f"{lockbox_line}"
            f"{built_line}"
            f"\n**To regenerate results (recomputed, not deserialized):**\n"
            f"1. **Preprocess** → Build Pipelines (settings pre-filled)\n"
            f"2. **Train & Compare** → Prepare Splits → Train Models\n"
        )
        for w in restore_notice.get("warnings", []):
            st.sidebar.warning(f"⚠️ {w}")

    # --- Save ---
    if st.sidebar.button("📥 Save Progress", help="Download your current workflow state"):
        try:
            archive_bytes, manifest = _collect_session_data()
            if not manifest.get("saved_keys"):
                st.sidebar.warning("⚠️ No session data to save yet. Start your analysis first!")
                return

            size_str = _format_size(len(archive_bytes))
            # Save has to ask the load path's question before it claims success.
            # It used to warn only that the session was "very large" and advise
            # the user to "complete your analysis before saving" -- advice that
            # makes the archive bigger, aimed at the wrong consequence, and
            # silent about the one that matters: this app will not take the file
            # back. The green "Session Ready" underneath rendered regardless, so
            # a researcher read success and kept a file that could never be
            # reopened. There is no second copy to fall back on
            # (utils/session_projects.py writes nothing to disk).
            refusal = _reload_refusal(archive_bytes)
            if refusal:
                st.sidebar.error(
                    "🚫 **This session cannot be loaded back into the app.**\n\n"
                    f"{refusal}\n\n"
                    "Download it anyway and keep it — the file is a plain ZIP of "
                    "Parquet and JSON that pandas reads directly, and an "
                    "administrator can raise the ceiling. But do not close this "
                    "tab expecting **Upload Session File** to bring it back."
                )

            filename = f"tabular_ml_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{SAVE_EXTENSION}"
            # The download always renders, including when the archive is too big
            # to reload. The two failures are not symmetric: an archive this app
            # will not re-accept is still readable by pandas and still openable
            # once a limit is raised, while a save refused outright leaves the
            # researcher with nothing at all once the session times out. Refusing
            # would be the app destroying the only copy to protect a message.
            st.sidebar.download_button(
                label=f"⬇️ Download Session ({size_str})",
                data=archive_bytes,
                file_name=filename,
                mime="application/zip",
                # The old help said "resume your work later" unconditionally,
                # which is the same false promise in miniature. It stays exactly
                # as it was where it is true, and stops being made where it is not.
                help=(
                    "Save this file to resume your work later" if refusal is None
                    else "Keep this file — it holds your work, but this app "
                         "cannot take it back as it is"
                ),
                key="download_session_button",
            )
            skipped = manifest.get("skipped_keys", [])
            detail = (
                f"- **Items saved:** {len(manifest.get('saved_keys', []))}\n"
                f"- **File size:** {size_str}\n"
                f"- **Current step:** {manifest.get('workflow_step', 'Unknown')}"
            )
            if skipped:
                detail += f"\n- **Note:** {len(skipped)} items skipped (non-serializable)"
            if refusal is None:
                st.sidebar.success(f"✅ **Session Ready for Download!**\n\n{detail}")
            else:
                st.sidebar.warning(f"⚠️ **Saved, but not reloadable here.**\n\n{detail}")
        except Exception as exc:
            st.sidebar.error(f"❌ **Error saving session:**\n\n{exc}")

    # --- Load ---
    st.sidebar.markdown("**Or resume previous session:**")
    uploader_nonce = st.session_state.get("upload_session_file_nonce", 0)
    uploaded_session = st.sidebar.file_uploader(
        "📂 Upload Session File",
        type=[SAVE_EXTENSION, "zip"],
        help=f"Upload a .{SAVE_EXTENSION} file created by this app",
        key=f"upload_session_file_{uploader_nonce}",
    )

    if uploaded_session is not None:
        try:
            archive_bytes = uploaded_session.read()
            restored_count, manifest, load_warnings = _restore_session_data(archive_bytes)
            st.session_state["upload_session_file_nonce"] = uploader_nonce + 1
            st.session_state["session_restore_notice"] = {
                "saved_at": manifest.get("saved_at", "Unknown"),
                "restored_count": restored_count,
                "workflow_step": manifest.get("workflow_step", "Unknown"),
                "warnings": load_warnings,
            }
            st.rerun()
        except SessionLoadError as exc:
            st.sidebar.error(f"❌ **Could not load session:**\n\n{exc}")
        except Exception as exc:
            st.sidebar.error(f"❌ **Error loading session:**\n\n{exc}")

    # --- Footer ---
    st.sidebar.info(
        "⚠️ **Privacy Note**\n\n"
        "Session files contain your data and analysis results. "
        "Store them securely and do not share if data is sensitive. "
        "API keys are never included in saved files."
    )


def get_session_summary() -> Dict[str, Any]:
    """Summary of current session state for debugging."""
    return {
        "total_keys": len(st.session_state),
        "has_data": st.session_state.get("raw_data") is not None,
        "has_models": len(st.session_state.get("trained_models", {})) > 0,
        "has_provenance": "workflow_provenance" in st.session_state,
        "has_ledger": "insight_ledger" in st.session_state,
    }
