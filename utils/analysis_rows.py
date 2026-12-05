"""The rows an analysis after training is computed on, and how each result names them.

Owner decision D14: the held-out test set opens only for the models the
researcher marks for the paper (`utils.paper_marks`), the marks are logged
first, and nothing is chosen on the test set. Explainability (permutation
importance, SHAP, partial dependence) and Sensitivity Analysis (feature
dropout, the seed sweep) used to read the test rows for any model, and the
seed sweep pooled them back in and trained on them. They now run on the
development rows, the training and validation rows, for every model:

- the validation rows, which no model was fitted on, whenever the split has
  them;
- otherwise the training rows. Every model was fitted on them, so a result
  there is optimistic, and it says so.

A model marked for the paper whose test set has been opened may also be
computed on the test rows (`opened_rows`, which refuses any other model),
and those results say so too. Every result names the rows it used: "computed
on the 75 validation rows".

Every function that reads the session goes through `_state()`, so the rules
run headless in tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

VAL, TRAIN, TEST = "val", "train", "test"

_NOUN = {VAL: "validation rows", TRAIN: "training rows", TEST: "test rows"}


def _state():
    try:
        import streamlit as st
    except ImportError:                                     # pragma: no cover
        return {}
    return st.session_state


def _n(a: Any) -> int:
    try:
        return 0 if a is None else int(len(a))
    except TypeError:
        return 0


def _caption(part: str, n: int, what: str = "Computed", prep: str = "on") -> str:
    lead = f"{what} {prep} " if prep else f"{what} "
    head = f"{lead}the {int(n):,} {_NOUN[part]}."
    if part == TRAIN:
        return (f"{head} There is no validation set, and every model was fitted on these "
                f"rows, so this is optimistic: it shows what the model learned, not how "
                f"it does on people it has not seen.")
    if part == TEST:
        return f"{head} The test set was opened for this model, which is marked for the paper."
    return head


def caption_for(record: Any, what: str = "Computed", prep: str = "on") -> str:
    """`Rows.caption` from a stored `Rows.record()`; empty for a result without one."""
    if not isinstance(record, dict) or record.get("part") not in _NOUN:
        return ""
    return _caption(record["part"], int(record.get("n") or 0), what, prep)


def phrase_for(record: Any) -> str:
    """'the 75 validation rows' from a stored `Rows.record()`; empty without one."""
    if not isinstance(record, dict) or record.get("part") not in _NOUN:
        return ""
    return f"the {int(record.get('n') or 0):,} {_NOUN[record['part']]}"


def n_test_rows() -> int:
    """How many rows the test set has. A count, which reads no row of it."""
    return _n(_state().get("X_test"))


@dataclass
class Rows:
    """One partition an analysis reads, and the words that name it."""
    part: str                   # VAL | TRAIN | TEST
    X: Any
    y: Any                      # the outcome as the models were fitted (encoded, transformed)
    y_original: Any = None      # the outcome on its own scale, when a target transform is active

    @property
    def n(self) -> int:
        return _n(self.X)

    @property
    def noun(self) -> str:
        return _NOUN[self.part]

    @property
    def phrase(self) -> str:
        """'the 75 validation rows'."""
        return f"the {self.n:,} {self.noun}"

    @property
    def optimistic(self) -> bool:
        return self.part == TRAIN

    @property
    def y_eval(self) -> Any:
        """The outcome a metric is read against: its own scale when it was transformed."""
        return self.y_original if self.y_original is not None else self.y

    def caption(self, what: str = "Computed", prep: str = "on") -> str:
        """The sentence every result carries: which rows, and what that means."""
        return _caption(self.part, self.n, what, prep)

    def record(self) -> Dict[str, Any]:
        """What a result and the decision log keep: {'part', 'n'}."""
        return {"part": self.part, "n": self.n}


def development_rows() -> Optional[Rows]:
    """The validation rows when the split has them, else the training rows; None before a split.

    Never the test rows.
    """
    s = _state()
    X_val, y_val = s.get("X_val"), s.get("y_val")
    if X_val is not None and y_val is not None and _n(X_val) > 0 and _n(X_val) == _n(y_val):
        return Rows(VAL, X_val, y_val, s.get("y_val_original"))
    X_tr, y_tr = s.get("X_train"), s.get("y_train")
    if X_tr is None or y_tr is None or _n(X_tr) == 0:
        return None
    return Rows(TRAIN, X_tr, y_tr, s.get("y_train_original"))


def opened_rows(model: str,
                model_results: Optional[Dict[str, Dict[str, Any]]] = None) -> Rows:
    """The test rows for a model whose test set has been opened.

    Raises `utils.paper_marks.SealedTestSetError` for any other model.
    """
    from utils.paper_marks import opened_test_rows
    X, y, y_orig = opened_test_rows(model, model_results)
    return Rows(TEST, X, y, y_orig)


def _frame(X: Any, like: Any = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    cols = list(getattr(like, "columns", [])) or None
    return pd.DataFrame(np.asarray(X), columns=cols)


def development_pool() -> Optional[Tuple[pd.DataFrame, np.ndarray, int, int]]:
    """(X, y, n_train, n_val): the training and validation rows stacked, never the test rows.

    `y` is the outcome as the models were fitted. What a seed sweep re-splits.
    """
    s = _state()
    X_tr, y_tr = s.get("X_train"), s.get("y_train")
    if X_tr is None or y_tr is None or _n(X_tr) == 0:
        return None
    parts = [(_frame(X_tr), np.asarray(y_tr))]
    X_val, y_val = s.get("X_val"), s.get("y_val")
    n_val = 0
    if X_val is not None and y_val is not None and _n(X_val) > 0:
        parts.append((_frame(X_val, X_tr), np.asarray(y_val)))
        n_val = _n(X_val)
    X = pd.concat([p for p, _ in parts], axis=0, ignore_index=True)
    y = np.concatenate([q for _, q in parts])
    return X, y, _n(X_tr), n_val


def pool_phrase(n_train: int, n_val: int) -> str:
    """'the 340 development rows (training 280, validation 60)'."""
    if n_val:
        return (f"the {n_train + n_val:,} development rows (training {n_train:,}, "
                f"validation {n_val:,})")
    return f"the {n_train:,} training rows"
