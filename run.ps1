# Tabular ML Lab — Run Script (Windows PowerShell)

Write-Host "🔬 Starting Tabular ML Lab..." -ForegroundColor Cyan

# Find virtual environment
if (Test-Path "venv\Scripts\Activate.ps1") {
    & "venv\Scripts\Activate.ps1"
} elseif (Test-Path ".venv\Scripts\Activate.ps1") {
    & ".venv\Scripts\Activate.ps1"
} else {
    Write-Host "❌ Virtual environment not found!" -ForegroundColor Red
    Write-Host "Run .\setup.ps1 first to set up the environment." -ForegroundColor Yellow
    exit 1
}

Write-Host "🌐 Opening at http://localhost:8501" -ForegroundColor Green
Write-Host "   To stop: 'Quit Tabular ML Lab' in the app's sidebar, or Ctrl+C here." -ForegroundColor Gray
# Shows the sidebar's Quit control: this server belongs to the person who
# started it. Never set on a shared server (see utils/local_launch.py).
# Removed again afterwards so it does not linger in this PowerShell session.
$env:TML_LOCAL_LAUNCH = "1"
try {
    streamlit run app.py --server.headless true
} finally {
    Remove-Item Env:TML_LOCAL_LAUNCH -ErrorAction SilentlyContinue
}
