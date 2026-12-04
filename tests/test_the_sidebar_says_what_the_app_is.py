"""The sidebar tagline says what the app is, not a grade it awards itself.

"Publication-grade ML for research" promised an outcome no software can
promise. The owner chose "Machine learning for tabular research data".
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW = "Machine learning for tabular research data"


def _src(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def test_the_sidebar_and_the_entry_point_carry_the_new_tagline():
    theme = _src("utils/theme.py")
    assert NEW in theme
    assert "Publication-grade" not in theme
    app = _src("app.py")
    assert f"Tabular ML Lab — {NEW}." in app
    assert "Publication-grade" not in app


def test_the_rendered_sidebar_shows_it():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    sidebar = " ".join(m.value for m in at.sidebar.markdown)
    assert NEW in sidebar
    assert "Publication-grade" not in sidebar
