"""Regenerate the exact-version lock files in `locks/` from `requirements.txt`.

`requirements.txt` says which versions the app accepts. A lock file says which
versions one install actually gets: every package, direct and transitive, at
one exact version, resolved for one platform. Every install path (the two
double-click starters, `setup.sh`, `setup.ps1` and CI) installs from the lock
for its platform, so a researcher who installs months from now gets the stack
CI tested rather than whatever was newest that day.

One file per platform rather than one universal file, because the platforms do
not agree on what exists:

* **macOS on Apple silicon** is resolved for macOS 14 and newer, the oldest
  release current PyTorch publishes an Apple-silicon wheel for. The macOS
  starter falls back to `requirements.txt` on an older macOS.
* **macOS on Intel** has no PyTorch newer than 2.2.2, the last release with an
  Intel-Mac wheel. That build was compiled against numpy 1.x, and under numpy
  2.x it imports but cannot exchange arrays with numpy (`torch.from_numpy`
  fails), so this lock is held to `numpy<2`. Resolved for macOS 11, the oldest
  release the starter's app bundle declares.
* **Windows x86_64** and **Linux x86_64** match CI's set except for packages
  that exist on one platform only (CUDA libraries on Linux, colorama on
  Windows).

Re-running this script keeps every pinned version that still resolves, because
uv prefers the versions already in an output file. To move to newer releases,
pass `--upgrade` (or `--upgrade-package NAME`), let CI run on the result, and
commit the lock files with the change that needed them.

    python scripts/lock_requirements.py
    python scripts/lock_requirements.py --upgrade

Extra arguments are passed to every `uv pip compile` call. Needs `uv` on PATH,
or its path in the `UV` environment variable.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOCKS = ROOT / "locks"
PYTHON_VERSION = "3.12"

#: lock name -> (uv target triple, macOS deployment target or None)
PLATFORMS = {
    "windows-x86_64": ("x86_64-pc-windows-msvc", None),
    "macos-arm64": ("aarch64-apple-darwin", "14.0"),
    "macos-x86_64": ("x86_64-apple-darwin", "11.0"),
    "linux-x86_64": ("x86_64-unknown-linux-gnu", None),
}


def lock_path(name: str) -> pathlib.Path:
    return LOCKS / f"requirements-{name}.txt"


def constraints_path(name: str) -> pathlib.Path:
    """A platform's extra constraints, if it has any (the Intel Mac does)."""
    return LOCKS / f"constraints-{name}.txt"


def main(extra: list[str]) -> int:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        print("uv not found: install it (https://docs.astral.sh/uv) or set UV.",
              file=sys.stderr)
        return 1
    LOCKS.mkdir(exist_ok=True)
    for name, (triple, macos_target) in PLATFORMS.items():
        # Paths are relative to the repository root because uv copies them
        # into the lock's "# via" comments.
        cmd = [
            uv, "pip", "compile", "requirements.txt",
            "--python-version", PYTHON_VERSION,
            "--python-platform", triple,
            "--custom-compile-command", "python scripts/lock_requirements.py",
            "--output-file", lock_path(name).relative_to(ROOT).as_posix(),
            "--quiet",
        ]
        if constraints_path(name).exists():
            cmd += ["--constraint", constraints_path(name).relative_to(ROOT).as_posix()]
        env = dict(os.environ)
        if macos_target:
            env["MACOSX_DEPLOYMENT_TARGET"] = macos_target
        print(f"locking {name} ({triple})")
        result = subprocess.run(cmd + extra, cwd=ROOT, env=env)
        if result.returncode != 0:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
