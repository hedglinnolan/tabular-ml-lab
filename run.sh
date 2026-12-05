#!/bin/bash
# Tabular ML Lab — Run Script (macOS/Linux)
set -e

echo "🔬 Starting Tabular ML Lab..."

# Find virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
elif [ -d ".venv" ]; then
    source .venv/bin/activate
else
    echo "❌ Virtual environment not found!"
    echo "Run ./setup.sh first to set up the environment."
    exit 1
fi

echo "🌐 Opening at http://localhost:8501"
echo "   To stop: 'Quit Tabular ML Lab' in the app's sidebar, or Ctrl+C here."
# Shows the sidebar's Quit control: this server belongs to the person who
# started it. Never set on a shared server (see utils/local_launch.py).
export TML_LOCAL_LAUNCH=1
streamlit run app.py --server.headless true
