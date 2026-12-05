# Tabular ML Lab - Windows launcher engine (invoked by "Start Tabular ML Lab.bat").
#
# 0. If the app is already running, opens it in the browser and stops there.
# 1. Downloads uv (the environment manager) into .\.tools (first run, ~35 MB).
# 2. Creates a private Python 3.12 environment in .\.venv and installs the
#    exact library versions this release was tested with, from
#    locks\requirements-windows-x86_64.txt (first run, about 400 MB, several
#    minutes), then the optional extras (TDA, UMAP) best-effort.
# 3. Creates "Tabular ML Lab" shortcuts (Desktop + Start Menu) with the app
#    icon, so future launches are one double-click.
# 4. Starts the app; the default browser opens automatically.
#
# Everything lives inside the app folder. To uninstall: delete the folder
# and the two shortcuts.
$ErrorActionPreference = "Stop"

$Root  = Split-Path -Parent $PSScriptRoot
$Uv    = Join-Path $Root ".tools\uv.exe"
# The uv release this version of the app was tested with (see the uv download below).
$UvVersion = "0.13.13"
$Venv  = Join-Path $Root ".venv"
$Py    = Join-Path $Venv "Scripts\python.exe"
$Stamp = Join-Path $Root ".venv-stamp"
$Reqs  = Join-Path $Root "requirements.txt"
$ReqsOptional = Join-Path $Root "requirements-optional.txt"
$Overrides    = Join-Path $Root "overrides-optional.txt"

# The port the app listens on. TML_PORT moves it, for anyone who needs 8501
# for something else (and for testing a copy beside one already running).
$Port   = if ($env:TML_PORT) { [int]$env:TML_PORT } else { 8501 }
$AppUrl = "http://localhost:$Port"

# The exact versions CI tested, for this machine. 64-bit Intel/AMD Windows has
# a lock file; anything else (Windows on ARM) installs from requirements.txt.
$Arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
$Lock = $null
if ($Arch -eq "AMD64") {
    $candidate = Join-Path $Root "locks\requirements-windows-x86_64.txt"
    if (Test-Path $candidate) { $Lock = $candidate }
}

function Say($msg)  { Write-Host "`n$msg" -ForegroundColor Cyan }
function Note($msg) { Write-Host $msg -ForegroundColor Gray }

function Get-AppState([int]$port) {
    # What is listening on the app's port, asked of Streamlit's own health
    # check rather than guessed from the port alone:
    #   running  - a Streamlit server answers "ok": the app is already up
    #   starting - Streamlit answers 503: up, but not ready yet
    #   free     - nothing is listening
    #   other    - something else holds the port
    $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$port/_stcore/health")
    $req.Proxy = $null          # never ask a corporate proxy about localhost
    $req.Timeout = 3000
    $req.ReadWriteTimeout = 3000
    try {
        $resp = $req.GetResponse()
        try {
            $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
            $body = $reader.ReadToEnd()
        } finally { $resp.Close() }
        if ($body.Trim() -eq "ok") { return "running" }
        return "other"
    } catch {
        $e = $_.Exception
        while ($e -and -not ($e -is [System.Net.WebException])) { $e = $e.InnerException }
        if ($null -eq $e) { return "other" }
        if ($e.Status -eq [System.Net.WebExceptionStatus]::ConnectFailure) { return "free" }
        if ($e.Response -and [int]$e.Response.StatusCode -eq 503) { return "starting" }
        return "other"
    }
}

function Show-Message($text) {
    # The shortcut starts this window minimized, so a message printed here
    # alone would never be seen. A dialog is.
    Write-Host "`n$text" -ForegroundColor Yellow
    try { (New-Object -ComObject WScript.Shell).Popup($text, 0, "Tabular ML Lab", 48) | Out-Null } catch {}
}

try {
    # -- 0. Already running? ---------------------------------------------
    # A second click on the icon used to start a second Streamlit, which on
    # 1.63 stops with "Port 8501 is not available": the setup error message
    # in a minimized window, and no browser tab. (1.60 instead bound the same
    # port a second time.) Now it opens the copy that is already running.
    $state = Get-AppState $Port
    for ($i = 0; $state -eq "starting" -and $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        $state = Get-AppState $Port
    }
    if ($state -eq "running") {
        Say "Tabular ML Lab is already running - opening it in your browser."
        Note "If no tab opens, go to $AppUrl"
        Start-Process $AppUrl
        exit 0
    }
    if ($state -ne "free") {
        Show-Message ("Tabular ML Lab cannot start: another program on this computer is using port $Port.`n`n" +
                      "Close that program (or restart the computer), then double-click Tabular ML Lab again.")
        exit 1
    }

    # -- 1. uv ------------------------------------------------------------
    if (-not (Test-Path $Uv)) {
        Say "First-time setup 1/2: fetching the environment manager (uv)..."
        Note "This is a one-time download (~35 MB)."
        $tools = Join-Path $Root ".tools"
        New-Item -ItemType Directory -Force -Path $tools | Out-Null
        $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "aarch64" } else { "x86_64" }
        # The uv this release was tested with, not "latest": a uv released
        # after this release cannot change how it installs.
        $zipUrl  = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-$arch-pc-windows-msvc.zip"
        $zipPath = Join-Path $tools "uv.zip"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        # Windows PowerShell 5.1 redraws its progress bar for every chunk, which
        # slowed this 16 MB download to minutes and made first setup look hung.
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
        Expand-Archive -Path $zipPath -DestinationPath $tools -Force
        Remove-Item $zipPath -Force
        $found = Get-ChildItem -Path $tools -Recurse -Filter "uv.exe" | Select-Object -First 1
        if ($null -eq $found) { throw "uv.exe not found after download." }
        if ($found.FullName -ne $Uv) { Move-Item -Force $found.FullName $Uv }
    }

    # -- 2. Python environment -------------------------------------------
    # Every file that decides what gets installed, so a change to any of them
    # (the lock file included) re-runs setup once.
    $hashInputs = @($Reqs, $ReqsOptional, $Overrides)
    if ($Lock) { $hashInputs += $Lock }
    $reqHash = ($hashInputs | ForEach-Object { (Get-FileHash -Algorithm SHA256 $_).Hash }) -join ""
    $stampOk = (Test-Path $Stamp) -and ((Get-Content $Stamp -Raw).Trim() -eq $reqHash)
    if (-not (Test-Path $Py) -or -not $stampOk) {
        Say "First-time setup 2/2: installing Python and the analysis libraries..."
        Note "This downloads about 400 MB and takes a few minutes - ONE TIME ONLY."
        Note "Every launch after this one takes seconds and works offline."
        if (-not (Test-Path $Py)) {
            # Replace a half-made .venv left by an interrupted setup; current
            # uv refuses to overwrite one without being told to.
            $env:UV_VENV_CLEAR = "1"
            & $Uv venv --python 3.12 $Venv
            if ($LASTEXITCODE -ne 0) { throw "Python environment creation failed." }
        }
        # --link-mode=copy: hardlinks from uv's cache fail inside OneDrive and
        # other cloud-synced folders, which is where many Documents folders live.
        if ($Lock) {
            Note "Installing the exact library versions this release was tested with."
            # sync, not install: the environment ends up holding exactly the
            # lock's packages, whatever an older version of the app left behind.
            & $Uv pip sync --link-mode=copy --python $Py $Lock
        } else {
            Note "No list of tested versions exists for this kind of computer ($Arch),"
            Note "so the newest compatible versions are installed instead."
            & $Uv pip install --link-mode=copy --python $Py -r $Reqs
        }
        if ($LASTEXITCODE -ne 0) { throw "Library installation failed - check your internet connection and re-run." }
        # Optional extras (TDA, UMAP), resolved around the installed core - see
        # requirements-optional.txt. The lock is a constraint here, so the
        # extras can never move a core package. Best-effort: a failure costs
        # two tabs, not the app.
        $optionalArgs = @("pip", "install", "--link-mode=copy", "--python", $Py,
                          "-r", $ReqsOptional, "--override", $Overrides)
        if ($Lock) { $optionalArgs += @("--constraint", $Lock) }
        & $Uv @optionalArgs
        if ($LASTEXITCODE -ne 0) { Note "Optional extras (TDA, UMAP) did not install on this machine - everything else works." }
        Set-Content -Path $Stamp -Value $reqHash -NoNewline
        Say "Setup complete."
    }

    # -- 3. Shortcuts with the app icon ----------------------------------
    $batPath  = Join-Path $Root "Start Tabular ML Lab.bat"
    $iconPath = Join-Path $Root "launcher\icon.ico"
    $shell = New-Object -ComObject WScript.Shell
    $targets = @(
        (Join-Path ([Environment]::GetFolderPath("Desktop")) "Tabular ML Lab.lnk"),
        (Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs\Tabular ML Lab.lnk")
    )
    # An icon left by an earlier copy of the app (an update unzipped into a new
    # folder, or a folder since deleted) is pointed at this copy, so the icon
    # always opens the copy started most recently. It used to be written only
    # when absent, so after an update the icon kept opening the old version,
    # or nothing at all once the old folder was gone.
    # An icon this computer will not let us write is reported, not fatal: the
    # app itself does not need it.
    $iconsOk = $true
    # Windows stores a shortcut's target in long form, while this script's own
    # path can arrive in short (8.3) form, so compare the long forms.
    try { $batLong = (Get-Item -LiteralPath $batPath).FullName } catch { $batLong = $batPath }
    foreach ($lnkPath in $targets) {
        try {
            $lnk = $shell.CreateShortcut($lnkPath)
            if (-not (Test-Path $lnkPath) -or $lnk.TargetPath -ne $batLong) {
                $lnk.TargetPath = $batPath
                $lnk.WorkingDirectory = $Root
                $lnk.IconLocation = $iconPath
                $lnk.WindowStyle = 7   # minimized console
                $lnk.Description = "Tabular ML Lab - local ML research workbench"
                $lnk.Save()
            }
        } catch {
            $iconsOk = $false
        }
    }
    if ($iconsOk) {
        Note "A 'Tabular ML Lab' shortcut is on your Desktop and Start Menu."
    } else {
        Note "Could not create the Desktop or Start Menu shortcut on this computer. Start the app with 'Start Tabular ML Lab' in this folder instead."
    }

    # -- 4. Launch --------------------------------------------------------
    Say "Starting Tabular ML Lab - your browser will open automatically."
    Note "If it doesn't open, go to $AppUrl in your browser."
    Note "To quit, use 'Quit Tabular ML Lab' at the bottom of the app's sidebar,"
    Note "or close this window."
    # On first run a non-headless Streamlit prompts for an email on stdin and
    # blocks until you answer - which would hang this launcher. Pre-seed the
    # empty credential it would otherwise write, so the prompt never appears.
    $CredDir = Join-Path $env:USERPROFILE ".streamlit"
    $CredFile = Join-Path $CredDir "credentials.toml"
    if (-not (Test-Path $CredFile)) {
        New-Item -ItemType Directory -Force -Path $CredDir | Out-Null
        Set-Content -Path $CredFile -Value "[general]`r`nemail = `"`""
    }
    Set-Location $Root
    # Shows the sidebar's Quit control. Set only by the desktop starters and
    # run.sh / run.ps1, never on a shared server (see utils/local_launch.py).
    $env:TML_LOCAL_LAUNCH = "1"
    # --server.headless false overrides headless=true in .streamlit/config.toml
    # (that default suits server/Docker deploys); on a desktop we want Streamlit
    # to open the browser tab itself. CLI flags win over the config file.
    & $Py -m streamlit run (Join-Path $Root "app.py") --server.port $Port --server.headless false --browser.gatherUsageStats false
    exit $LASTEXITCODE
}
catch {
    Write-Host "`nSetup failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
