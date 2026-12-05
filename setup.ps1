# Tabular ML Lab — Setup Script (Windows PowerShell)

Write-Host "🔬 Setting up Tabular ML Lab..." -ForegroundColor Cyan

# ── Check for cloud-synced folders (OneDrive, Dropbox, iCloud) ────
$cwd = (Get-Location).Path
$cloudPatterns = @("OneDrive", "Dropbox", "iCloudDrive", "Google Drive")
$inCloudFolder = $false
foreach ($pattern in $cloudPatterns) {
    if ($cwd -match [regex]::Escape($pattern)) {
        $inCloudFolder = $true
        break
    }
}
if ($inCloudFolder) {
    Write-Host ""
    Write-Host "⚠️  This folder appears to be inside a cloud-synced directory ($pattern)." -ForegroundColor Yellow
    Write-Host "   This can cause slow git operations, file locking issues, and unnecessary" -ForegroundColor Yellow
    Write-Host "   syncing of thousands of virtual environment files." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "   Recommended: clone the repo to a local folder instead, e.g.:" -ForegroundColor Yellow
    Write-Host "     cd C:\dev" -ForegroundColor White
    Write-Host "     git clone https://github.com/hedglinnolan/tabular-ml-lab.git" -ForegroundColor White
    Write-Host ""
    Write-Host "   Continuing anyway..." -ForegroundColor Gray
    Write-Host ""
}

# ── The exact versions CI tested, for this kind of computer (locks\) ─
# 64-bit Intel/AMD Windows has a lock file; anything else (Windows on ARM)
# installs the newest versions requirements.txt allows.
$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
$lock = "locks\requirements-windows-x86_64.txt"
if ($arch -ne "AMD64" -or -not (Test-Path $lock)) { $lock = $null }
$noLockNote = "Note: no list of tested versions exists for this computer ($arch); installing the newest compatible versions instead."

# ── Try uv first (handles Python version automatically) ──────────
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    Write-Host "📦 Found uv — setting up with Python 3.12..." -ForegroundColor Yellow
    # Reuse an existing .venv: current uv refuses to overwrite one, and the
    # install below brings every locked package to its tested version anyway.
    if (-Not (Test-Path ".venv\Scripts\python.exe")) {
        uv venv --python 3.12 .venv
        if ($LASTEXITCODE -ne 0) {
            Write-Host "❌ Failed to create virtual environment with uv." -ForegroundColor Red
            exit 1
        }
    }
    & ".venv\Scripts\Activate.ps1"

    # --link-mode=copy avoids hardlink errors on cloud-synced and cross-filesystem paths.
    # install, not sync: a developer's .venv may also hold test tools, and
    # sync would remove them. Every package in the lock still ends up exact.
    if ($lock) {
        Write-Host "Installing the tested versions ($lock)..." -ForegroundColor Yellow
        uv pip install --link-mode=copy -r $lock
        $optionalConstraint = @("--constraint", $lock)
    } else {
        Write-Host $noLockNote -ForegroundColor Yellow
        uv pip install --link-mode=copy -r requirements.txt
        $optionalConstraint = @()
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ Failed to install core dependencies." -ForegroundColor Red
        exit 1
    }

    # Optional extras, resolved AROUND the installed core: giotto-tda pins
    # scikit-learn==1.3.2 and would downgrade it without the overrides (see
    # requirements-optional.txt), and the lock is a constraint, so no core
    # package can move. Best-effort - a failure here costs two tabs.
    Write-Host "📥 Installing optional packages (TDA, UMAP)..." -ForegroundColor Yellow
    uv pip install --link-mode=copy -r requirements-optional.txt --override overrides-optional.txt @optionalConstraint 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "⚠️  Optional packages (giotto-tda, umap-learn) failed — TDA/UMAP features will be unavailable." -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "✅ Setup complete!" -ForegroundColor Green
    Write-Host "Run: .\run.ps1" -ForegroundColor Cyan

# ── Fallback to pip ───────────────────────────────────────────────
} else {
    Write-Host "📦 uv not found — using pip" -ForegroundColor Yellow
    Write-Host "For best experience, install uv: irm https://astral.sh/uv/install.ps1 | iex" -ForegroundColor Gray

    # Check Python
    $py = Get-Command python -ErrorAction SilentlyContinue
    if (-Not $py) {
        Write-Host "❌ Python not found! Install Python 3.10+ from https://python.org" -ForegroundColor Red
        exit 1
    }
    $pyVersion = python --version 2>&1
    Write-Host "Found: $pyVersion" -ForegroundColor Gray

    # Create virtual environment
    if (-Not (Test-Path "venv")) {
        Write-Host "📦 Creating virtual environment..." -ForegroundColor Yellow
        python -m venv venv
        if ($LASTEXITCODE -ne 0) {
            Write-Host "❌ Failed to create virtual environment." -ForegroundColor Red
            exit 1
        }
    }
    & "venv\Scripts\Activate.ps1"

    pip install --upgrade pip 2>$null
    # The lock is resolved for Python 3.12; another Python installs from
    # requirements.txt.
    $pyMinor = (python -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
    if ($lock -and $pyMinor -eq "3.12") {
        Write-Host "Installing the tested versions ($lock)..." -ForegroundColor Yellow
        pip install -r $lock
    } else {
        if ($lock) {
            Write-Host "Note: the tested versions need Python 3.12 (this is $pyMinor); installing the newest compatible versions instead." -ForegroundColor Yellow
        } else {
            Write-Host $noLockNote -ForegroundColor Yellow
        }
        pip install -r requirements.txt
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "⚠️  Some dependencies failed to install." -ForegroundColor Yellow
        Write-Host "Core features still work. Optional packages (giotto-tda, umap-learn) require Python <=3.12." -ForegroundColor Yellow
        Write-Host "Install uv (irm https://astral.sh/uv/install.ps1 | iex) to automatically use the right Python version." -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "✅ Setup complete!" -ForegroundColor Green
    Write-Host "Run: .\run.ps1" -ForegroundColor Cyan
}
