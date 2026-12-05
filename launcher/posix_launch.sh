#!/bin/bash
# Tabular ML Lab — macOS/Linux launcher engine.
#
# Called by "Start Tabular ML Lab.command" (macOS) or directly (Linux):
#   bash launcher/posix_launch.sh [--from-app]
#
# What it does:
#   0. If the app is already running, opens it in the browser and stops there.
#   1. Installs uv into ./.tools (first run only; ~35 MB).
#   2. Creates a private Python 3.12 environment in ./.venv and installs the
#      exact library versions this release was tested with, from the lock
#      file for this kind of computer in ./locks (first run only; a few
#      hundred MB, several minutes), then the optional extras (TDA, UMAP)
#      best-effort.
#   3. On macOS, generates "Tabular ML Lab.app" next to this folder's
#      launcher so future launches are a double-click on a real app icon.
#      The .app is created ON THIS MACHINE, so it carries no quarantine
#      flag and is immune to Gatekeeper app-translocation.
#   4. Starts the app; your browser opens automatically.
#
# Everything lives inside this folder. To uninstall: delete the folder.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="$ROOT/.tools/uv"
# The uv release this version of the app was tested with (see the uv download below).
UV_VERSION="0.13.13"
VENV="$ROOT/.venv"
STAMP="$ROOT/.venv-stamp"
FROM_APP="${1:-}"
# The port the app listens on. TML_PORT moves it, for anyone who needs 8501
# for something else (and for testing a copy beside one already running).
PORT="${TML_PORT:-8501}"
APP_URL="http://localhost:$PORT"

say() { printf '\n\033[1;36m%s\033[0m\n' "$*"; }
note() { printf '\033[0;37m%s\033[0m\n' "$*"; }

notify_mac() {
    # Best-effort desktop notification when running without a terminal.
    if [[ "$(uname)" == "Darwin" ]]; then
        osascript -e "display notification \"$1\" with title \"Tabular ML Lab\"" >/dev/null 2>&1 || true
    fi
}

tell_user() {
    # A message the person must read. Started from the app icon there is no
    # terminal to print it in, so on a Mac it is also shown as a dialog.
    printf '\n%s\n' "$1"
    if [[ "$(uname)" == "Darwin" ]]; then
        osascript -e "display dialog \"$1\" buttons {\"OK\"} default button 1 with title \"Tabular ML Lab\" with icon caution" >/dev/null 2>&1 || true
    fi
}

open_browser() {
    if [[ "$(uname)" == "Darwin" ]]; then
        open "$1" || true
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$1" >/dev/null 2>&1 || true
    fi
}

app_state() {
    # What is listening on the app's port, asked of Streamlit's own health
    # check rather than guessed from the port alone:
    #   running  — a Streamlit server answers "ok": the app is already up
    #   starting — Streamlit answers 503: up, but not ready yet
    #   free     — nothing is listening
    #   other    — something else holds the port
    local out rc=0
    out="$(curl -s --noproxy '*' --max-time 3 -w ' %{http_code}' \
        "http://127.0.0.1:$1/_stcore/health" 2>/dev/null)" || rc=$?
    if [[ $rc -eq 7 ]]; then echo free; return; fi
    if [[ $rc -ne 0 ]]; then echo other; return; fi
    case "$out" in
        "ok 200") echo running ;;
        *" 503")  echo starting ;;
        *)        echo other ;;
    esac
}

lock_file() {
    # The exact versions CI tested, for this kind of computer, or nothing.
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)
            # Current PyTorch publishes Apple-silicon wheels for macOS 14 and
            # newer only; an older macOS installs from requirements.txt.
            local major
            major="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
            if [[ "${major:-0}" -ge 14 ]]; then echo "$ROOT/locks/requirements-macos-arm64.txt"; fi ;;
        Darwin-x86_64) echo "$ROOT/locks/requirements-macos-x86_64.txt" ;;
        Linux-x86_64)  echo "$ROOT/locks/requirements-linux-x86_64.txt" ;;
    esac
}

LOCK="$(lock_file)"
if [[ -n "$LOCK" && ! -f "$LOCK" ]]; then LOCK=""; fi

req_hash() {
    # Every file that decides what gets installed, so a change to any of them
    # (the lock file included) re-runs setup once.
    local files=("$ROOT/requirements.txt" "$ROOT/requirements-optional.txt" "$ROOT/overrides-optional.txt")
    if [[ -n "$LOCK" ]]; then files+=("$LOCK"); fi
    if command -v shasum >/dev/null 2>&1; then
        cat "${files[@]}" | shasum -a 256 | cut -d' ' -f1
    else
        cat "${files[@]}" | sha256sum | cut -d' ' -f1
    fi
}

# ── 0. Already running? ─────────────────────────────────────────────────
# A second double-click used to try to start a second copy of the app on
# the same port. Now it opens the copy that is already running.
STATE="$(app_state "$PORT")"
for _ in $(seq 1 60); do
    [[ "$STATE" == "starting" ]] || break
    sleep 1
    STATE="$(app_state "$PORT")"
done
if [[ "$STATE" == "running" ]]; then
    say "Tabular ML Lab is already running — opening it in your browser."
    note "If no tab opens, go to $APP_URL"
    open_browser "$APP_URL"
    exit 0
fi
if [[ "$STATE" != "free" ]]; then
    tell_user "Tabular ML Lab cannot start: another program on this computer is using port $PORT. Quit that program (or restart the computer), then open Tabular ML Lab again."
    exit 1
fi

# ── 1. uv ────────────────────────────────────────────────────────────────
if [[ ! -x "$UV" ]]; then
    say "First-time setup 1/2: fetching the environment manager (uv)…"
    note "This is a one-time download (~35 MB)."
    mkdir -p "$ROOT/.tools"

    # Primary: the official binary straight from GitHub Releases.
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)  UV_TARGET="aarch64-apple-darwin" ;;
        Darwin-x86_64) UV_TARGET="x86_64-apple-darwin" ;;
        Linux-x86_64)  UV_TARGET="x86_64-unknown-linux-gnu" ;;
        Linux-aarch64) UV_TARGET="aarch64-unknown-linux-gnu" ;;
        *) UV_TARGET="" ;;
    esac
    if [[ -n "$UV_TARGET" ]]; then
        TARBALL="$ROOT/.tools/uv.tar.gz"
        # The uv this release was tested with, not "latest": a uv released
        # after this release cannot change how it installs.
        if curl -LsSf -o "$TARBALL" \
            "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$UV_TARGET.tar.gz"; then
            tar -xzf "$TARBALL" -C "$ROOT/.tools"
            mv -f "$ROOT/.tools/uv-$UV_TARGET/uv" "$UV" 2>/dev/null || true
            rm -rf "$TARBALL" "$ROOT/.tools/uv-$UV_TARGET"
        fi
    fi
    # Fallback: the official installer script.
    if [[ ! -x "$UV" ]]; then
        curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" \
            | env UV_INSTALL_DIR="$ROOT/.tools" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh
    fi
    [[ -x "$UV" ]] || { echo "uv installation failed — check your internet connection and re-run."; exit 1; }
fi

# ── 2. Python environment ────────────────────────────────────────────────
# TML_PYTHON overrides the interpreter spec (default: pinned 3.12, which uv
# downloads automatically) — used by CI/e2e tests and power users.
PY_SPEC="${TML_PYTHON:-3.12}"
CURRENT_HASH="$(req_hash)"
if [[ ! -x "$VENV/bin/python" || ! -f "$STAMP" || "$(cat "$STAMP")" != "$CURRENT_HASH" ]]; then
    say "First-time setup 2/2: installing Python and the analysis libraries…"
    note "This downloads a few hundred megabytes (about 350 MB on a Mac, more on Linux) — ONE TIME ONLY."
    note "Every launch after this one takes seconds and works offline."
    notify_mac "One-time setup in progress — this takes a few minutes."
    if [[ ! -x "$VENV/bin/python" ]]; then
        # Replace a half-made .venv left by an interrupted setup; current uv
        # refuses to overwrite one without being told to.
        UV_VENV_CLEAR=1 "$UV" venv --python "$PY_SPEC" "$VENV"
    fi
    if [[ -n "$LOCK" ]]; then
        note "Installing the exact library versions this release was tested with."
        # sync, not install: the environment ends up holding exactly the
        # lock's packages, whatever an older version of the app left behind.
        "$UV" pip sync --python "$VENV/bin/python" "$LOCK"
    else
        PLATFORM_DESC="$(uname -s) $(uname -m)"
        if [[ "$(uname)" == "Darwin" ]]; then
            PLATFORM_DESC="macOS $(sw_vers -productVersion 2>/dev/null || true) on $(uname -m)"
        fi
        note "No list of tested versions exists for this computer ($PLATFORM_DESC),"
        note "so the newest compatible versions are installed instead."
        "$UV" pip install --python "$VENV/bin/python" -r "$ROOT/requirements.txt"
    fi
    # Optional extras (TDA, UMAP), resolved around the installed core — see
    # requirements-optional.txt. The lock is a constraint here, so the extras
    # can never move a core package. Best-effort: a failure costs two tabs,
    # not the app.
    OPTIONAL_CONSTRAINT=()
    if [[ -n "$LOCK" ]]; then OPTIONAL_CONSTRAINT=(--constraint "$LOCK"); fi
    "$UV" pip install --python "$VENV/bin/python" \
        -r "$ROOT/requirements-optional.txt" --override "$ROOT/overrides-optional.txt" \
        ${OPTIONAL_CONSTRAINT[@]+"${OPTIONAL_CONSTRAINT[@]}"} \
        || note "Optional extras (TDA, UMAP) did not install on this machine — everything else works."
    printf '%s' "$CURRENT_HASH" > "$STAMP"
    say "Setup complete."
fi

# ── 3. macOS: materialize the app icon ──────────────────────────────────
if [[ "$(uname)" == "Darwin" ]]; then
    APP="$ROOT/Tabular ML Lab.app"
    APP_STAMP="$APP/Contents/Resources/.root-path"
    if [[ ! -d "$APP" || "$(cat "$APP_STAMP" 2>/dev/null)" != "$ROOT" ]]; then
        rm -rf "$APP"
        mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
        cat > "$APP/Contents/MacOS/TabularMLLab" <<LAUNCH
#!/bin/bash
exec bash "$ROOT/launcher/posix_launch.sh" --from-app
LAUNCH
        chmod +x "$APP/Contents/MacOS/TabularMLLab"
        cp "$ROOT/launcher/icon.icns" "$APP/Contents/Resources/icon.icns"
        printf '%s' "$ROOT" > "$APP_STAMP"
        cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Tabular ML Lab</string>
    <key>CFBundleDisplayName</key><string>Tabular ML Lab</string>
    <key>CFBundleIdentifier</key><string>lab.tabularml.launcher</string>
    <key>CFBundleVersion</key><string>1.0</string>
    <key>CFBundleExecutable</key><string>TabularMLLab</string>
    <key>CFBundleIconFile</key><string>icon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
PLIST
        say "Created 'Tabular ML Lab.app' in this folder."
        note "From now on, double-click that app (and drag it to your Dock if you like)."
    fi
fi

# ── 4. Launch ────────────────────────────────────────────────────────────
if [[ "$FROM_APP" == "--from-app" ]]; then
    notify_mac "Starting Tabular ML Lab — your browser will open shortly."
else
    say "Starting Tabular ML Lab — your browser will open automatically."
    note "If it doesn't open, go to $APP_URL in your browser."
    note "To quit, use 'Quit Tabular ML Lab' at the bottom of the app's sidebar,"
    note "or close this window."
fi

# On first run a non-headless Streamlit prompts for an email on stdin and
# blocks until you answer — which would hang this launcher. Pre-seed the empty
# credential it would otherwise write, so the prompt never appears.
if [[ ! -f "$HOME/.streamlit/credentials.toml" ]]; then
    mkdir -p "$HOME/.streamlit"
    printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
fi

cd "$ROOT"
# Shows the sidebar's Quit control. Set only by the desktop starters and
# run.sh / run.ps1, never on a shared server (see utils/local_launch.py).
export TML_LOCAL_LAUNCH=1
# --server.headless false overrides headless=true in .streamlit/config.toml
# (that default suits server/Docker deploys); on a desktop we want Streamlit
# to open the browser tab itself. CLI flags win over the config file.
exec "$VENV/bin/python" -m streamlit run "$ROOT/app.py" \
    --server.port "$PORT" \
    --server.headless false \
    --browser.gatherUsageStats false
