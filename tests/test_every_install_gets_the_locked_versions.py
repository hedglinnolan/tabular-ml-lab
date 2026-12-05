"""Every install path installs the versions CI tested, from `locks/`.

`requirements.txt` is a set of ranges, almost all `>=`, so before the lock
files every install got whatever was newest that day and CI proved only that
Linux worked with that day's set. The lock files pin one exact version of every
package for each platform (`scripts/lock_requirements.py` writes them), and the
starters, the setup scripts and CI install from them.

These checks read files only; nothing here touches the network.
"""
from __future__ import annotations

import pathlib
import re

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOCKS = ROOT / "locks"

#: lock name -> the marker environment that platform presents to pip/uv.
PLATFORMS = {
    "windows-x86_64": {"sys_platform": "win32", "platform_system": "Windows",
                       "os_name": "nt", "platform_machine": "AMD64"},
    "macos-arm64": {"sys_platform": "darwin", "platform_system": "Darwin",
                    "os_name": "posix", "platform_machine": "arm64"},
    "macos-x86_64": {"sys_platform": "darwin", "platform_system": "Darwin",
                     "os_name": "posix", "platform_machine": "x86_64"},
    "linux-x86_64": {"sys_platform": "linux", "platform_system": "Linux",
                     "os_name": "posix", "platform_machine": "x86_64"},
}


def _environment(name):
    env = default_environment()
    env.update(PLATFORMS[name])
    env.update({"python_version": "3.12", "python_full_version": "3.12.0",
                "implementation_name": "cpython",
                "platform_python_implementation": "CPython"})
    return env


def _requirements(path):
    """The requirements a requirements file names, with comments and options dropped."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        out.append(Requirement(line))
    return out


def _pins(name):
    """{canonical name: Version} for one lock file; every line must be an exact pin."""
    pins = {}
    path = LOCKS / f"requirements-{name}.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)", line.strip())
        assert match, f"{path.name}: not an exact pin: {line!r}"
        pins[canonicalize_name(match.group(1))] = Version(match.group(2))
    return pins


@pytest.mark.parametrize("name", sorted(PLATFORMS))
def test_each_platform_has_a_lock(name):
    assert (LOCKS / f"requirements-{name}.txt").is_file()


@pytest.mark.parametrize("name", sorted(PLATFORMS))
def test_the_lock_pins_every_package_requirements_txt_names_inside_its_range(name):
    pins = _pins(name)
    env = _environment(name)
    problems = []
    for req in _requirements(ROOT / "requirements.txt"):
        if req.marker and not req.marker.evaluate(env):
            continue
        key = canonicalize_name(req.name)
        if key not in pins:
            problems.append(f"{req.name}: not pinned")
        elif not req.specifier.contains(pins[key], prereleases=True):
            problems.append(f"{req.name}=={pins[key]} is outside {req.specifier}")
    assert not problems, f"locks/requirements-{name}.txt: " + "; ".join(problems)


@pytest.mark.parametrize("name", sorted(PLATFORMS))
def test_the_optional_overrides_admit_the_locked_core(name):
    """The extras install with the overrides AND the lock as a constraint.

    If an override were narrower than a locked version, that install could
    never succeed, and it fails quietly, because it is best-effort.
    """
    pins = _pins(name)
    for req in _requirements(ROOT / "overrides-optional.txt"):
        version = pins.get(canonicalize_name(req.name))
        assert version is not None, f"{req.name} is overridden but not locked"
        assert req.specifier.contains(version, prereleases=True), (
            f"overrides-optional.txt says {req}, locks/requirements-{name}.txt has {version}")


@pytest.mark.parametrize("name", sorted(PLATFORMS))
def test_a_torch_built_against_numpy_1_is_locked_with_numpy_1(name):
    """torch before 2.3 was compiled against numpy 1.x and cannot exchange
    arrays with numpy 2.x. The Intel-Mac lock is the one that carries such a
    torch (2.2.2 is the last Intel-Mac build), so it must hold numpy below 2."""
    pins = _pins(name)
    if pins[canonicalize_name("torch")].release < (2, 3):
        assert pins[canonicalize_name("numpy")].major < 2, name


@pytest.mark.parametrize("name", sorted(PLATFORMS))
def test_a_lock_names_how_it_was_made_and_no_local_path(name):
    text = (LOCKS / f"requirements-{name}.txt").read_text(encoding="utf-8")
    assert "python scripts/lock_requirements.py" in text
    for leak in ("Users/", "Users\\", "/home/", "AppData", "Temp/", "/tmp/"):
        assert leak not in text, f"{name} lock carries a local path ({leak})"


def test_the_lock_script_and_the_lock_files_agree_on_the_platforms():
    script = (ROOT / "scripts" / "lock_requirements.py").read_text(encoding="utf-8")
    for name in PLATFORMS:
        assert f'"{name}"' in script, name
    on_disk = {p.name[len("requirements-"):-len(".txt")]
               for p in LOCKS.glob("requirements-*.txt")}
    assert on_disk == set(PLATFORMS)


# -- every install path reads the lock ------------------------------------

def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_the_windows_starter_syncs_the_windows_lock_and_hashes_it():
    ps1 = _read("launcher/windows_setup.ps1")
    assert "locks\\requirements-windows-x86_64.txt" in ps1
    assert re.search(r"pip sync .*\$Lock", ps1)
    # The lock is part of the setup hash, so an existing install re-syncs once.
    assert re.search(r"\$hashInputs \+= \$Lock", ps1)
    # The extras are constrained by the lock.
    assert re.search(r'"--constraint", \$Lock', ps1)
    # No lock for this machine: requirements.txt, with a note.
    assert "-r $Reqs" in ps1 and "No list of tested versions" in ps1


def test_the_posix_starter_syncs_the_right_lock_and_hashes_it():
    sh = _read("launcher/posix_launch.sh")
    for name in ("macos-arm64", "macos-x86_64", "linux-x86_64"):
        assert f"locks/requirements-{name}.txt" in sh, name
    assert re.search(r'pip sync .*"\$LOCK"', sh)
    assert re.search(r'files\+=\("\$LOCK"\)', sh)
    assert '--constraint "$LOCK"' in sh
    assert '-r "$ROOT/requirements.txt"' in sh and "No list of tested versions" in sh


@pytest.mark.parametrize("rel,names", [
    ("setup.sh", ("macos-arm64", "macos-x86_64", "linux-x86_64")),
    ("setup.ps1", ("windows-x86_64",)),
])
def test_the_setup_scripts_install_the_lock(rel, names):
    text = _read(rel)
    for name in names:
        assert f"requirements-{name}.txt" in text, (rel, name)
    assert "--constraint" in text, rel


def test_ci_installs_the_linux_lock_and_keys_its_cache_on_it():
    ci = _read(".github/workflows/ci.yml")
    assert "pip install -r locks/requirements-linux-x86_64.txt" in ci
    assert "hashFiles('locks/requirements-linux-x86_64.txt')" in ci
    assert "pip install -r requirements.txt" not in ci


def test_the_release_bundle_keeps_the_locks():
    """release.yml zips the repo minus a list of excludes; locks/ must survive it."""
    release = _read(".github/workflows/release.yml")
    excluded = set(re.findall(r"--exclude '([^']+)'", release))
    assert "locks" not in excluded and "locks/" not in excluded
