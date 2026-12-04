"""Which class of a two-class outcome is the event.

F1, precision, recall, average precision, the precision-recall curve, the
calibration slope and calibration-in-the-large, the calibration curve and
decision curves are all about one class of a two-class outcome: the event. The
app used to take whichever label sorted last (LabelEncoder sorts), so for a
text outcome the event was an alphabetical accident: 'obese' against 'control'
made 'obese' the event, but 'case' against 'control' made 'control' it.

The researcher now names the event on Upload & Audit (`default_event` proposes
one). `ml.splits.make_split` encodes the outcome with that class as 1 and the
other as 0 (`EventEncoder`), so every downstream number that reads class 1 or
the second probability column reads the event, whatever the labels are called
or how they sort.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: Pairs whose first member is the event by convention, compared without case.
CONVENTIONAL_EVENTS: Tuple[Tuple[str, str], ...] = (
    ("1", "0"), ("true", "false"), ("yes", "no"))


def canon(value: Any) -> str:
    """A label in one comparable form: 1, 1.0 and "1" are all "1"."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value).strip()
    if np.isfinite(f) and float(f).is_integer():
        return str(int(f))
    return str(value).strip() if isinstance(value, str) else repr(float(f))


def _canon_series(values: Iterable[Any]) -> pd.Series:
    s = pd.Series(list(values) if not isinstance(values, pd.Series) else values)
    s = s.dropna()
    return s.map(canon)


def two_classes(values: Iterable[Any]) -> Optional[List[str]]:
    """The two labels of a two-class outcome, sorted, or None."""
    uniq = sorted(set(_canon_series(values)))
    return uniq if len(uniq) == 2 else None


def default_event(values: Iterable[Any]) -> Tuple[Optional[str], str]:
    """(event label, why) for a two-class outcome; (None, "") otherwise.

    1 of 0/1, True of True/False and yes of yes/no (in any case, as numbers
    or as text) are the event. Otherwise the less frequent class is, since an
    outcome study usually counts the rarer state; on a tie the label that
    sorts last is taken, and the reason says so.
    """
    s = _canon_series(values)
    uniq = sorted(set(s))
    if len(uniq) != 2:
        return None, ""
    lower = {u.lower(): u for u in uniq}
    for pos, neg in CONVENTIONAL_EVENTS:
        if set(lower) == {pos, neg}:
            return lower[pos], (f"{lower[pos]} is the usual code for the event in a "
                                f"{lower[pos]}/{lower[neg]} outcome")
    counts = s.value_counts()
    a, b = uniq
    if counts[a] != counts[b]:
        rare = a if counts[a] < counts[b] else b
        return rare, "the less frequent class"
    return b, "the classes are equally frequent; the label that sorts last"


def resolve_event(values: Iterable[Any], chosen: Optional[str]) -> Tuple[Optional[str], str]:
    """The researcher's choice when it is one of the two labels, else the default."""
    uniq = two_classes(values)
    if uniq is None:
        return None, ""
    if chosen is not None and canon(chosen) in uniq:
        return canon(chosen), "chosen at upload"
    return default_event(values)


class EventEncoder:
    """A two-class outcome encoded with the event as 1 and the other class as 0.

    The interface the app reads from a label encoder: `classes_` (index = code,
    so `classes_[1]` is the event), `transform` and `inverse_transform`. Labels
    are compared in `canon` form, so an external file that stores the outcome
    as 1.0 where the training data held 1 is still read right.
    """

    def __init__(self, other: str, event: str):
        self.classes_ = np.array([other, event], dtype=object)

    @property
    def event(self) -> str:
        return str(self.classes_[1])

    def transform(self, y: Iterable[Any]) -> np.ndarray:
        c = np.array([canon(v) for v in np.asarray(list(y), dtype=object)], dtype=object)
        out = np.where(c == self.classes_[1], 1, np.where(c == self.classes_[0], 0, -1))
        if (out < 0).any():
            unseen = sorted(set(c[out < 0]))[:3]
            raise ValueError(f"y contains previously unseen labels: {unseen}")
        return out.astype(int)

    def fit_transform(self, y: Iterable[Any]) -> np.ndarray:
        return self.transform(y)

    def inverse_transform(self, y: Iterable[Any]) -> np.ndarray:
        return self.classes_[np.asarray(list(y), dtype=int)]


# ── what the reader is told ────────────────────────────────────────────────

#: Session key holding the encoding Train & Compare's split recorded.
CLASS_ENCODING_KEY = "target_class_encoding"


def recorded_event() -> Optional[str]:
    """The event the current split encoded as 1, from the session; else None."""
    try:
        import streamlit as st
        enc = st.session_state.get(CLASS_ENCODING_KEY) or {}
    except Exception:
        return None
    classes = enc.get("classes") or []
    return str(enc.get("positive_class")) if len(classes) == 2 and enc.get("positive_class") is not None else None


def with_event(label: str, event: Optional[str] = None) -> str:
    """'Average precision (event: obese)'; the label unchanged when there is no event."""
    event = event if event is not None else recorded_event()
    return f"{label} (event: {event})" if event else label


def event_sentence(target: Optional[str] = None, event: Optional[str] = None) -> str:
    """The Methods sentence naming the event, or "" when the outcome has no event."""
    event = event if event is not None else recorded_event()
    if not event:
        return ""
    of = f" of {target}" if target else ""
    return (f"The event class{of} was {event}; F1, precision, recall, average "
            f"precision and calibration are reported for that class.")
