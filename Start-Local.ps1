param(
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [ValidateRange(1, 65535)][int]$LlamaPort = 8081,
    [switch]$NonInteractive,
    [switch]$SkipBrowser,
    [ValidatePattern('^[a-f0-9]{32}$')][string]$DesktopSession,
    [switch]$LocalWifi,
    [switch]$AccountApi
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
Write-Host "Launcher: $PSCommandPath | PowerShell $($PSVersionTable.PSVersion)"

# Load optional .env.local (gitignored)
$envLocal = Join-Path $PSScriptRoot ".env.local"
if (Test-Path -LiteralPath $envLocal) {
    Get-Content -LiteralPath $envLocal | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            $k = $matches[1]; $v = $matches[2].Trim()
            if ($v -match '^"(.*)"$' -or $v -match "^'(.*)'$") { $v = $Matches[1] }
            if (-not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

$root = $PSScriptRoot
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
foreach ($candidate in @($venvPy, (Join-Path $root "venv\Scripts\python.exe"), "E:\ThinkFrame-AI\venv\Scripts\python.exe")) {
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        $venvPy = $candidate
        break
    }
}

Write-Host "Starting ThinkFrame AI (Local-First)..." -ForegroundColor Cyan

if ($DesktopSession) {
    $venvPy = 'E:\ThinkFrame-AI\venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPy)) { throw 'ThinkFrame Python environment is missing.' }
}

if ($AccountApi) {
    if ($DesktopSession -or $LocalWifi -or $env:THINKFRAME_HOST -eq '0.0.0.0') {
        throw 'The account API is a separate loopback-only service.'
    }
    if ($env:THINKFRAME_DATABASE_URL -notmatch '^postgres(ql)?(\+[^:]+)?://([^/]*@)?(127\.0\.0\.1|localhost)(:\d+)?/') {
        throw 'The account API needs a local PostgreSQL database.'
    }
    $SkipBrowser = $true
    $venvPy = 'E:\ThinkFrame-AI\venv\Scripts\python.exe'
}

# 1. Locate Python environment
if (Test-Path -LiteralPath $venvPy) {
    $PythonExe = $venvPy
} else {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $cmd) { $cmd = Get-Command python -ErrorAction SilentlyContinue }
    if (-not $cmd) { throw "Python 3.10+ is required. Run .\Setup-Local.ps1 first." }
    $PythonExe = $cmd.Source
}
Write-Host "Python: $PythonExe" -ForegroundColor Green

# A matching desktop backend needs no database bootstrap or additional model load.
if ($DesktopSession -and (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) {
    $backendId = & $PythonExe -m ai_app.runtime_id --backend
    if ($LASTEXITCODE -ne 0 -or -not $backendId) { throw "Cannot identify the local backend." }
    $live = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 5
    if ($live.status -eq "ok" -and $live.backend_id -eq $backendId -and $live.generation_contract -eq 2) {
        Write-Host "Reusing healthy ThinkFrame backend."
        exit 0
    }
    Write-Host "Another build is serving this port. No services stopped."
    exit 1
}

# 2. Check Node.js (optional for frontend tests/dev)
$nodeCmd = Get-Command node.exe -ErrorAction SilentlyContinue
if ($nodeCmd) {
    $nv = (& $nodeCmd.Source --version 2>$null | Out-String).Trim()
    Write-Host "Node.js: $nv" -ForegroundColor Green
} else {
    Write-Warning "Node.js was not found. PDF export will be unavailable."
}

# 3. Hardware & CUDA check
$gpuInfo = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { & nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>$null }
if ($gpuInfo) {
    Write-Host "NVIDIA device and memory: $gpuInfo" -ForegroundColor Green
} else {
    Write-Host "NVIDIA GPU not detected; CPU fallback will be used." -ForegroundColor Yellow
}

# 4. Initialize Database (PostgreSQL when configured, otherwise SQLite)
$env:THINKFRAME_PORT = "$Port"
$env:THINKFRAME_LLAMA_PORT = "$LlamaPort"
if ($Port -eq $LlamaPort) { throw "Choose distinct API and llama.cpp ports." }
# Legacy API needs the same URL scheme as the startup probe.
if ($env:THINKFRAME_DATABASE_URL -match '^postgres(ql)?://') {
    $env:THINKFRAME_DATABASE_URL = $env:THINKFRAME_DATABASE_URL -replace '^postgres(ql)?://', 'postgresql+psycopg://'
}

# Only start an unambiguous local service. Remote and custom instances manage their own lifecycle.
if ($env:THINKFRAME_DATABASE_URL -match '^postgres(ql)?(\+[^:]+)?://([^/]*@)?(127\.0\.0\.1|localhost)(:5432)?/') {
    $services = @(Get-Service -Name 'postgresql*' -ErrorAction SilentlyContinue)
    if ($services.Count -eq 1 -and $services[0].Status -eq 'Stopped') {
        Start-Service -InputObject $services[0]
        $services[0].WaitForStatus('Running', (New-TimeSpan -Seconds 20))
    }
}

& $PythonExe -m ai_app.startup_check
$preflightCode = $LASTEXITCODE
if ($preflightCode -ne 0) {
    if ($preflightCode -eq 1 -or $preflightCode -eq 8) {
        throw "Python could not run ai_app.startup_check. Check the interpreter and Python error above."
    }
    throw "Startup check stopped (exit $preflightCode). See the specific diagnostic above."
}

$runtimeId = & $PythonExe -m ai_app.runtime_id
if ($LASTEXITCODE -ne 0 -or -not $runtimeId) { throw "Cannot identify this checkout." }
# Reuse an existing API, never terminate another listener.
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        if ([bool]$health.account_mode -ne [bool]$AccountApi) {
            throw "Different account mode on this port."
        }
        if ($AccountApi -and $health.status -eq "ok" -and $health.runtime_id -eq $runtimeId) {
            Write-Host "Authenticated account API is already running on loopback."
            exit 0
        }
        if ($health.status -eq "ok" -and $null -ne $health.engine_running) {
            if ($health.runtime_id -ne $runtimeId) {
                Write-Warning "Another build is serving this port. Finish any active response and restart with Start-Local.ps1. Nothing was stopped."
                exit 1
            }
            if ($health.PSObject.Properties.Name -notcontains "generation_contract" -or $health.generation_contract -ne 2 -or $health.PSObject.Properties.Name -notcontains 'targeted_continuation' -or $health.PSObject.Properties.Name -notcontains 'model_selection_contract' -or $health.model_selection_contract -ne 1) {
                Write-Warning "The running ThinkFrame backend predates the current generation controls. Save your work and restart it when ready. No process was stopped."
            }
            Write-Host "ThinkFrame AI V3 is already running at http://127.0.0.1:$Port" -ForegroundColor Green
            if (-not $SkipBrowser) { Start-Process "http://127.0.0.1:$Port" }
            exit 0
        }
    } catch { Write-Verbose $_.Exception.Message }
    throw "Port $Port is already in use. Choose a different -Port or stop the existing application."
}

if (Get-NetTCPConnection -LocalPort $LlamaPort -State Listen -ErrorAction SilentlyContinue) {
    throw "Inference port $LlamaPort is busy. Choose a free -LlamaPort. No listener was stopped."
}

# 6. Start FastAPI backend (which also auto-starts & warms up llama-server.exe when model is present)
$bindHost = if ($LocalWifi -or $env:THINKFRAME_HOST -eq "0.0.0.0") { "0.0.0.0" } else { "127.0.0.1" }
Write-Host "Launching FastAPI backend on http://${bindHost}:$Port ..." -ForegroundColor Cyan
$backendArgs = @("-m", "uvicorn", "ai_app.api:app", "--host", $bindHost, "--port", "$Port")
if ($AccountApi) {
    $backendArgs = @("-m", "uvicorn", "ai_app.account_api:create_app", "--factory", "--host", "127.0.0.1", "--port", "$Port", "--no-access-log")
}
if ($DesktopSession) {
    $backendArgs = @("-m", "ai_app.desktop_host", $DesktopSession, $bindHost, "$Port")
}
$proc = Start-Process -FilePath $PythonExe -ArgumentList $backendArgs -WorkingDirectory $PSScriptRoot -PassThru -WindowStyle Hidden

# 7. Wait for readiness
$ready = $false
$startupTimer = [System.Diagnostics.Stopwatch]::StartNew()
while ($startupTimer.Elapsed.TotalSeconds -lt 90) {
    if ($proc.HasExited) { throw "Backend exited during startup (exit $($proc.ExitCode))." }
    Start-Sleep -Milliseconds 500
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 5
        if ($h.status -eq "ok" -and $h.runtime_id -eq $runtimeId -and [bool]$h.account_mode -eq [bool]$AccountApi) {
            $ready = $true
            Write-Host "ThinkFrame AI V3 ready! Model: $($h.active_model) | Engine running: $($h.engine_running) | Online: $($h.online)" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $ready) {
    throw "ThinkFrame AI V3 failed to become ready on port $Port within timeout."
}

if (-not $SkipBrowser) {
    Start-Process "http://127.0.0.1:$Port"
}

Write-Host "Open http://127.0.0.1:$Port in your browser. Run .\Stop-Local.ps1 to stop." -ForegroundColor Cyan
