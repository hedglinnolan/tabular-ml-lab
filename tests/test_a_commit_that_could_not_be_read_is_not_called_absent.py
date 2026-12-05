"""A commit that could not be read is not reported as "not a git checkout".

The report's Code Version line said "not a git checkout" whenever the git call
returned nothing, including when it merely timed out inside a checkout. A
timeout is not evidence that there is no repository, so it now says the commit
could not be read.
"""
from __future__ import annotations

import ast
import os
import subprocess
import typing

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py")


def _namespace(fake_subprocess):
    with open(PAGE, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name in ("_git_commit", "get_git_info")]
    ns = {"__file__": PAGE, "os": os, "subprocess": fake_subprocess,
          "Dict": typing.Dict, "Optional": typing.Optional, "_WORKING_TREE_SUFFIX": "+wt"}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), PAGE, "exec"), ns)
    return ns


class _TimesOut:
    SubprocessError = subprocess.SubprocessError

    @staticmethod
    def run(cmd, *args, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 5))


class _NotARepo:
    SubprocessError = subprocess.SubprocessError

    @staticmethod
    def run(cmd, *args, **kwargs):
        class _R:
            returncode = 128
            stdout = ""
            stderr = "fatal: not a git repository (or any of the parent directories): .git"
        return _R()


def test_a_timeout_says_the_commit_could_not_be_read():
    stamp = _namespace(_TimesOut)["get_git_info"]()["commit"]
    assert stamp != "not a git checkout", stamp
    assert stamp.startswith("the commit could not be read"), stamp


def test_no_repository_still_says_so():
    assert _namespace(_NotARepo)["get_git_info"]()["commit"] == "not a git checkout"
