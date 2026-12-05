#!/bin/bash
# Tabular ML Lab — Setup Script (macOS/Linux)
set -e

echo "🔬 Setting up Tabular ML Lab..."

# ── The exact versions CI tested, for this kind of computer (locks/) ─
# Apple silicon needs macOS 14 or newer for the tested PyTorch; anything
# without a lock file installs the newest versions requirements.txt allows.
LOCK=""
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
        if [ "${MACOS_MAJOR:-0}" -ge 14 ]; then LOCK="locks/requirements-macos-arm64.txt"; fi ;;
    Darwin-x86_64) LOCK="locks/requirements-macos-x86_64.txt" ;;
    Linux-x86_64)  LOCK="locks/requirements-linux-x86_64.txt" ;;
esac
if [ -n "$LOCK" ] && [ ! -f "$LOCK" ]; then LOCK=""; fi
NO_LOCK_NOTE="ℹ️  No list of tested versions exists for this computer ($(uname -s) $(uname -m)); installing the newest compatible versions instead."

# ── Try uv first (handles Python version automatically) ──────────
if command -v uv &>/dev/null; then
    echo "📦 Found uv — setting up with Python 3.12..."
    # Reuse an existing .venv: current uv refuses to overwrite one, and the
    # install below brings every locked package to its tested version anyway.
    if [ ! -x .venv/bin/python ]; then
        uv venv --python 3.12 .venv
    fi
    source .venv/bin/activate

    # install, not sync: a developer's .venv may also hold test tools, and
    # sync would remove them. Every package in the lock still ends up exact.
    if [ -n "$LOCK" ]; then
        echo "📥 Installing the tested versions ($LOCK)..."
        uv pip install -r "$LOCK"
        OPTIONAL_CONSTRAINT="--constraint $LOCK"
    else
        echo "$NO_LOCK_NOTE"
        uv pip install -r requirements.txt
        OPTIONAL_CONSTRAINT=""
    fi

    # Optional extras, resolved AROUND the installed core: giotto-tda pins
    # scikit-learn==1.3.2 and would downgrade it without the overrides (see
    # requirements-optional.txt), and the lock is a constraint, so no core
    # package can move. Best-effort — a failure here costs two tabs.
    echo "📥 Installing optional packages (TDA, UMAP)..."
    # shellcheck disable=SC2086  # OPTIONAL_CONSTRAINT is empty or two words
    uv pip install -r requirements-optional.txt --override overrides-optional.txt $OPTIONAL_CONSTRAINT 2>/dev/null || \
        echo "⚠️  Optional packages (giotto-tda, umap-learn) failed — TDA/UMAP features will be unavailable."

    mkdir -p .cache
    echo ""
    echo "✅ Setup complete!"
    echo ""
    echo "To run:  source .venv/bin/activate && streamlit run app.py"
    echo "Or:      ./run.sh"

# ── Fallback to pip ───────────────────────────────────────────────
else
    echo "📦 uv not found — using pip (install uv for best experience: https://docs.astral.sh/uv)"
    echo ""

    if [ ! -d "venv" ]; then
        echo "📦 Creating virtual environment..."
        python3 -m venv venv
    fi
    source venv/bin/activate

    pip install --upgrade pip
    # The lock is resolved for Python 3.12; another Python installs from
    # requirements.txt.
    PY_VERSION="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    if [ -n "$LOCK" ] && [ "$PY_VERSION" = "3.12" ]; then
        echo "📥 Installing the tested versions ($LOCK)..."
        REQS="$LOCK"
    elif [ -n "$LOCK" ]; then
        echo "ℹ️  The tested versions need Python 3.12 (this is $PY_VERSION); installing the newest compatible versions instead."
        REQS="requirements.txt"
    else
        echo "$NO_LOCK_NOTE"
        REQS="requirements.txt"
    fi
    if pip install -r "$REQS"; then
        echo ""
        echo "✅ Setup complete!"
    else
        echo ""
        echo "⚠️  Some dependencies failed to install."
        echo "Core features still work. Optional packages (giotto-tda, umap-learn) require Python <=3.12."
        echo "Install uv (https://docs.astral.sh/uv) to automatically use the right Python version."
    fi

    mkdir -p .cache
    echo ""
    echo "To run:  source venv/bin/activate && streamlit run app.py"
    echo "Or:      ./run.sh"
fi

echo ""
echo "Optional: For AI-powered interpretation, install and run Ollama:"
echo "  https://ollama.ai → ollama serve → ollama pull qwen3.5:9b"
echo "  Or use OpenAI/Anthropic API keys in the app sidebar."
