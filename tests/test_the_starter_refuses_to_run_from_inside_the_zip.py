"""The Windows starter stops, and says why, when it is run from inside the zip.

Explorer lets a person double-click the .bat inside the downloaded zip without
extracting it. Windows then copies it to a temporary folder under %TEMP% whose
name starts with "Temp", often without the rest of the app, and setup either
fails or leaves shortcuts pointing at a folder that later vanishes. The .bat
checks for that before anything else runs.

The release zip is built on Linux, so the .bat can arrive with LF line endings,
and cmd.exe mis-finds labels in such files; the guard therefore uses no labels.
"""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
BAT = ROOT / "Start Tabular ML Lab.bat"


def _lines():
    return BAT.read_text(encoding="utf-8").splitlines()


def test_the_guard_runs_before_setup():
    lines = [ln.strip().lower() for ln in _lines()]
    guard = next(i for i, ln in enumerate(lines) if ln.startswith("if defined tml_in_zip"))
    setup = next(i for i, ln in enumerate(lines) if ln.startswith("powershell"))
    assert guard < setup


def test_the_guard_looks_for_a_temp_folder_under_temp_and_for_a_missing_launcher():
    text = BAT.read_text(encoding="utf-8")
    assert "%TEMP%" in text and '"Temp"' in text
    assert 'if not exist "%~dp0launcher\\windows_setup.ps1"' in text


def test_the_message_says_to_extract_first_and_where():
    text = BAT.read_text(encoding="utf-8")
    assert "Extract All" in text
    assert "not Downloads" in text
    assert "exit /b 1" in text


def test_the_starter_uses_no_labels():
    code = [ln for ln in _lines() if not re.match(r"\s*rem\b", ln, re.I)]
    offenders = [ln for ln in code
                 if re.match(r"\s*:[^:]", ln) or re.search(r"\bgoto\b", ln, re.I)]
    assert offenders == []
