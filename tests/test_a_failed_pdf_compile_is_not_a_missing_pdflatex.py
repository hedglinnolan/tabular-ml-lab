"""A failed PDF compile is not reported as a missing pdflatex.

The PDF tab said "PDF compilation requires `pdflatex` installed on the server"
whenever no PDF came back, including when pdflatex was installed and the
compile failed. It now says which, and shows the end of pdflatex's log.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import ml.latex_report as lr  # noqa: E402


def test_an_installed_pdflatex_that_failed_says_the_compile_failed():
    said = lr.pdf_failure_message({"pdflatex_found": True, "log_tail": "! Undefined control sequence."})
    assert "requires `pdflatex` installed" not in said, said
    assert "the PDF compile failed" in said and "end of its log" in said, said


def test_a_missing_pdflatex_still_says_so():
    said = lr.pdf_failure_message({"pdflatex_found": False})
    assert "requires `pdflatex` installed" in said, said


def test_the_compiler_reports_whether_pdflatex_was_found(monkeypatch):
    monkeypatch.setattr(lr.shutil, "which", lambda name: None)
    diag = {}
    assert lr.compile_latex_to_pdf("x", diagnostics=diag) is None
    assert diag == {"pdflatex_found": False}


def test_a_failed_compile_keeps_the_log_tail(monkeypatch, tmp_path):
    monkeypatch.setattr(lr.shutil, "which", lambda name: "pdflatex")

    def fake_run(cmd, *args, **kwargs):
        out_dir = cmd[cmd.index("-output-directory") + 1]
        with open(os.path.join(out_dir, "manuscript.log"), "w", encoding="utf-8") as fh:
            fh.write("line 1\n! LaTeX Error: File `mathpazo.sty' not found.\n")

        class _R:
            stdout = ""
            stderr = ""
        return _R()

    monkeypatch.setattr(lr.subprocess, "run", fake_run)
    diag = {}
    assert lr.compile_latex_to_pdf("x", diagnostics=diag) is None
    assert diag["pdflatex_found"] is True
    assert "mathpazo.sty' not found" in diag["log_tail"]


def test_the_page_shows_the_message_and_the_log():
    with open(os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "_pdf_failure_message(_pdf_diag)" in src
    assert 'st.code(_pdf_diag["log_tail"]' in src
