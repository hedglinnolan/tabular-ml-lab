"""The Quit control renders on a local launch and never on a shared server.

A double-click user has no terminal to stop the app from, so the sidebar
offers "Quit Tabular ML Lab". On a shared deployment the same button would let
one person stop the app for everyone, so it renders only when the process was
started by a desktop starter or run.sh / run.ps1, which set TML_LOCAL_LAUNCH=1.
Nothing in the Docker or server path sets it.

No test here ever reaches the real stop: `stop_server_soon` is replaced where a
click would call it, and it refuses on its own when no Streamlit server runs in
the process.
"""
from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from utils import local_launch  # noqa: E402


def _quit_only():
    from utils.local_launch import render_quit_control

    render_quit_control()


def _sidebar_labels(at):
    return [b.label for b in at.sidebar.button]


@pytest.fixture
def no_local_launch(monkeypatch):
    monkeypatch.delenv(local_launch.LOCAL_LAUNCH_ENV, raising=False)


@pytest.fixture
def local_launch_set(monkeypatch):
    monkeypatch.setenv(local_launch.LOCAL_LAUNCH_ENV, "1")


def test_without_the_variable_there_is_no_quit_control(no_local_launch):
    at = AppTest.from_function(_quit_only).run()
    assert not at.exception
    assert local_launch.QUIT_LABEL not in _sidebar_labels(at)


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "TRUE"])
def test_only_the_exact_value_one_counts(monkeypatch, value):
    monkeypatch.setenv(local_launch.LOCAL_LAUNCH_ENV, value)
    at = AppTest.from_function(_quit_only).run()
    assert local_launch.QUIT_LABEL not in _sidebar_labels(at)


def test_with_the_variable_the_quit_control_is_in_the_sidebar(local_launch_set):
    at = AppTest.from_function(_quit_only).run()
    assert not at.exception
    assert local_launch.QUIT_LABEL in _sidebar_labels(at)
    # In the sidebar, not the page body.
    assert local_launch.QUIT_LABEL not in [b.label for b in at.main.button]


def test_quitting_asks_first_and_then_stops(local_launch_set, monkeypatch):
    calls = []
    monkeypatch.setattr(local_launch, "stop_server_soon",
                        lambda *a, **k: calls.append(1) or True)
    at = AppTest.from_function(_quit_only).run()
    next(b for b in at.sidebar.button if b.label == local_launch.QUIT_LABEL).click().run()
    assert calls == [], "one click must not stop the app"
    assert local_launch.CONFIRM_LABEL in _sidebar_labels(at)

    next(b for b in at.sidebar.button if b.label == local_launch.CANCEL_LABEL).click().run()
    assert calls == []
    assert local_launch.QUIT_LABEL in _sidebar_labels(at)

    next(b for b in at.sidebar.button if b.label == local_launch.QUIT_LABEL).click().run()
    next(b for b in at.sidebar.button if b.label == local_launch.CONFIRM_LABEL).click().run()
    assert calls == [1]
    assert any("safe to close this browser tab" in s.value for s in at.sidebar.success)


def test_the_stop_refuses_when_no_server_runs_in_this_process():
    """Under pytest there is no Streamlit runtime, so nothing may be stopped."""
    assert local_launch.stop_server_soon(delay_s=0, hard_exit_after_s=0) is False


@pytest.mark.parametrize("page", ["app.py", "pages/11_Theory_Reference.py"])
def test_every_page_gets_it_from_the_shared_sidebar(local_launch_set, page):
    at = AppTest.from_file(page, default_timeout=60).run()
    assert local_launch.QUIT_LABEL in _sidebar_labels(at)


@pytest.mark.parametrize("page", ["app.py", "pages/11_Theory_Reference.py"])
def test_no_page_shows_it_without_the_variable(no_local_launch, page):
    at = AppTest.from_file(page, default_timeout=60).run()
    assert local_launch.QUIT_LABEL not in _sidebar_labels(at)


def test_it_is_rendered_in_one_place():
    """The shared sidebar calls it; no page renders its own copy."""
    theme = (ROOT / "utils" / "theme.py").read_text(encoding="utf-8")
    assert "render_quit_control()" in theme
    callers = [
        p.relative_to(ROOT).as_posix()
        for p in [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py"))]
        if "render_quit_control" in p.read_text(encoding="utf-8")
    ]
    assert callers == []


#: Files that start the app for one person on their own computer.
LOCAL_STARTERS = (
    "launcher/windows_setup.ps1",
    "launcher/posix_launch.sh",
    "run.sh",
    "run.ps1",
)

#: Files that build or describe a shared deployment.
SERVER_FILES = (
    "Dockerfile",
    "docker-compose.yml",
    ".env.example",
    "UNIVERSITY_DEPLOYMENT.md",
    ".streamlit/config.toml",
)


@pytest.mark.parametrize("rel", LOCAL_STARTERS)
def test_every_local_starter_sets_the_variable(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert re.search(local_launch.LOCAL_LAUNCH_ENV + r"""\s*=\s*["']?1["']?""", text), rel


@pytest.mark.parametrize("rel", SERVER_FILES)
def test_no_server_file_sets_the_variable(rel):
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} is not in this tree")
    assert local_launch.LOCAL_LAUNCH_ENV not in path.read_text(encoding="utf-8"), rel
