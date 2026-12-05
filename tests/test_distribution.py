"""Guards for the one-click download distribution.

The download IS the repo (GitHub's archive zip of main), so these tests pin
the things that would silently break a non-technical user's double-click:
launcher files present, executable bits recorded in git (GitHub's zip
preserves them), icons valid, and the README download path intact.
"""
import os
import subprocess

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(PROJECT_ROOT, rel), encoding="utf-8") as f:
        return f.read()


class TestLauncherFiles:
    def test_entry_points_exist(self):
        for rel in ("Start Tabular ML Lab.bat", "Start Tabular ML Lab.command",
                    "launcher/posix_launch.sh", "launcher/windows_setup.ps1"):
            assert os.path.exists(os.path.join(PROJECT_ROOT, rel)), rel

    def test_shell_launchers_executable_in_git(self):
        """GitHub's archive zip preserves the git mode bit — without 100755
        the Mac .command opens in a text editor instead of running."""
        out = subprocess.run(
            ["git", "ls-files", "-s", "Start Tabular ML Lab.command",
             "launcher/posix_launch.sh"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        ).stdout
        lines = [ln for ln in out.strip().splitlines() if ln]
        assert len(lines) == 2, f"launchers not tracked: {out!r}"
        for ln in lines:
            assert ln.startswith("100755"), f"missing executable bit: {ln}"

    def test_python_pin_matches_ci(self):
        assert _read(".python-version").strip() == "3.12"

    def test_launcher_artifacts_gitignored(self):
        gi = _read(".gitignore")
        for pat in (".tools/", "Tabular ML Lab.app/", ".venv-stamp"):
            assert pat in gi, f".gitignore missing {pat}"

    def test_bat_delegates_to_ps1_with_bypass(self):
        bat = _read("Start Tabular ML Lab.bat")
        assert "-ExecutionPolicy Bypass" in bat
        assert "windows_setup.ps1" in bat

    def test_posix_launcher_covers_both_platforms(self):
        sh = _read("launcher/posix_launch.sh")
        assert "apple-darwin" in sh and "unknown-linux-gnu" in sh
        assert "astral.sh/uv/$UV_VERSION/install.sh" in sh  # fallback path, pinned
        assert "Tabular ML Lab.app" in sh       # on-machine .app generation
        assert "gatherUsageStats false" in sh

    def test_windows_launcher_creates_shortcuts(self):
        ps1 = _read("launcher/windows_setup.ps1")
        assert "CreateShortcut" in ps1
        assert "icon.ico" in ps1
        assert "aarch64" in ps1  # ARM64 Windows covered

    def test_the_windows_icons_follow_the_copy_last_started(self):
        """After an update in a new folder the icons opened the old copy, or
        nothing once it was deleted, because they were written only when absent.
        They are now pointed at the copy being started, compared in long-path
        form, and a refusal to write them does not stop the app (the starter
        runs with $ErrorActionPreference = "Stop")."""
        ps1 = _read("launcher/windows_setup.ps1")
        block = ps1[ps1.index("$iconsOk = $true"):ps1.index("# -- 4. Launch")]
        assert "$lnk.TargetPath -ne $batLong" in block
        assert "(Get-Item -LiteralPath $batPath).FullName" in block
        assert "try {" in block and "catch {" in block
        assert "if (-not (Test-Path $lnkPath)) {" not in block

    def test_both_starters_fetch_the_uv_release_they_were_tested_with(self):
        """A uv released after the app cannot change how the app installs.

        Both starters download one named uv release, never "latest", and name
        the same one.
        """
        import re
        sh = _read("launcher/posix_launch.sh")
        ps1 = _read("launcher/windows_setup.ps1")
        for text in (sh, ps1):
            assert "releases/latest" not in text
            assert "astral.sh/uv/install.sh" not in text
        sh_version = re.search(r'^UV_VERSION="(\d+\.\d+\.\d+)"', sh, re.M)
        ps_version = re.search(r'^\$UvVersion = "(\d+\.\d+\.\d+)"', ps1, re.M)
        assert sh_version and ps_version
        assert sh_version.group(1) == ps_version.group(1)
        assert "releases/download/$UV_VERSION/" in sh
        assert "releases/download/$UvVersion/" in ps1

    def test_the_windows_starter_downloads_without_the_progress_bar(self):
        """Windows PowerShell 5.1's progress bar slowed the uv download to minutes."""
        ps1 = _read("launcher/windows_setup.ps1")
        assert ps1.index("$ProgressPreference = 'SilentlyContinue'") < ps1.index("Invoke-WebRequest")

    def test_the_terminal_scripts_parse_in_windows_powershell_5(self):
        """Windows PowerShell 5.1 reads a script without a byte-order mark as
        the system code page, so the emoji in these scripts broke parsing."""
        for name in ("setup.ps1", "run.ps1"):
            with open(os.path.join(PROJECT_ROOT, name), "rb") as fh:
                raw = fh.read()
            if any(b > 0x7F for b in raw):
                assert raw.startswith(b"\xef\xbb\xbf"), f"{name} needs a UTF-8 byte-order mark"


class TestIconAssets:
    def test_icons_exist_and_valid(self):
        from PIL import Image

        png = Image.open(os.path.join(PROJECT_ROOT, "launcher/icon.png"))
        assert png.size == (1024, 1024)
        ico = Image.open(os.path.join(PROJECT_ROOT, "launcher/icon.ico"))
        assert max(ico.size) >= 256
        icns = Image.open(os.path.join(PROJECT_ROOT, "launcher/icon.icns"))
        assert max(icns.size) >= 512


class TestReadmeDownloadPath:
    def test_download_link_present(self):
        readme = _read("README.md")
        assert "archive/refs/heads/main.zip" in readme
        assert "Start Tabular ML Lab.bat" in readme
        assert "Start Tabular ML Lab.command" in readme
        # the two trust prompts users WILL hit must be documented
        assert "Run anyway" in readme
        assert "Right-click" in readme or "right-click" in readme
