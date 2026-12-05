"""pdflatex runs inside its temp folder on the bare file name.

On Windows the temp folder is often written in its short form
("C:/Users/RESEAR~1/..."), and TeX reads "~" as a command, so a compile
given the absolute path stopped on "I can't find file `C:/Users/RESEAR'" and
the PDF tab had nothing to show. Linux paths rarely hold a "~", so this checks
the call itself rather than waiting for a Windows machine to fail.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ml import latex_report as lr  # noqa: E402


def test_pdflatex_is_given_the_file_name_and_runs_in_the_folder(monkeypatch):
    monkeypatch.setattr(lr.shutil, "which", lambda name: "pdflatex")
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append((list(cmd), kwargs.get("cwd")))

        class _R:
            stdout = ""
            stderr = ""
        return _R()

    monkeypatch.setattr(lr.subprocess, "run", fake_run)
    lr.compile_latex_to_pdf(r"\documentclass{article}\begin{document}x\end{document}")

    assert calls, "pdflatex was never run"
    for cmd, cwd in calls:
        assert cwd and os.path.isdir(os.path.dirname(cwd)), (cmd, cwd)
        assert "manuscript.tex" in cmd, cmd
        assert not any(cwd in arg for arg in cmd), (
            f"the temp path reached pdflatex's arguments: {cmd}")
