param(
    [int]$Port = 8000,
    [int]$LlamaPort = 8081,
    [switch]$NonInteractive,
    [switch]$SkipBrowser,
    [switch]$LocalWifi
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Load optional .env.local (gitignored)
$envLocal = Join-Path $PSScriptRoot ".env.local"
if (Test-Path -LiteralPath $envLocal) {
    Get-Content -LiteralPath $envLocal | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            $k = $matches[1]; $v = $matches[2].Trim()
            if (-not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

Write-Host "Starting ThinkFrame AI (Local-First)..." -ForegroundColor Cyan

# 1. Locate Python environment
$venvPy = "E:\ThinkFrame-AI\venv\Scripts\python.exe"
if (Test-Path -LiteralPath $venvPy) {
    $PythonExe = $venvPy
} else {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $cmd) { $cmd = Get-Command python -ErrorAction SilentlyContinue }
    if (-not $cmd) { throw "Python 3.10+ is required. Run .\Setup-Local.ps1 first." }
    $PythonExe = $cmd.Source
}
Write-Host "Python: $PythonExe" -ForegroundColor Green

# 2. Check Node.js (optional for frontend tests/dev)
$nodeCmd = Get-Command node.exe -ErrorAction SilentlyContinue
if ($nodeCmd) {
    $nv = (& $nodeCmd.Source --version 2>$null | Out-String).Trim()
    Write-Host "Node.js: $nv" -ForegroundColor Green
}

# 3. Hardware & CUDA check
$gpuInfo = & nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>$null
if ($LASTEXITCODE -eq 0 -and $gpuInfo) {
    Write-Host "GPU CUDA Ready: $gpuInfo" -ForegroundColor Green
} else {
    Write-Host "NVIDIA GPU not detected; CPU fallback will be used." -ForegroundColor Yellow
}

# 4. Initialize Database (PostgreSQL when configured, otherwise SQLite)
$env:THINKFRAME_PORT = "$Port"
$env:THINKFRAME_LLAMA_PORT = "$LlamaPort"
$usePg = ($env:THINKFRAME_DB_BACKEND -eq "postgresql") -or ($env:THINKFRAME_DATABASE_URL -like "postgresql*")
if ($usePg) {
    $pgSvc = Get-Service -Name "postgresql-x64-17" -ErrorAction SilentlyContinue
    if (-not $pgSvc) { throw "PostgreSQL service 'postgresql-x64-17' not found. Run .\scripts\Install-PostgreSQL.ps1 first." }
    if ($pgSvc.Status -ne "Running") {
        Start-Service -Name $pgSvc.Name
        $pgSvc.WaitForStatus("Running", (New-TimeSpan -Seconds 20))
    }
    & $PythonExe -c "from ai_app.database import DatabaseManager; from ai_app.config import CONFIG; from sqlalchemy import text; db = DatabaseManager(CONFIG.db_path, CONFIG.database_url); conn = db.engine.connect(); conn.execute(text('SELECT 1')); exts = [r[0] for r in conn.execute(text(\"SELECT extname FROM pg_extension WHERE extname IN ('vector','pg_trgm')\")).fetchall()]; conn.close(); print('PostgreSQL ready | extensions:', exts)"
    if ($LASTEXITCODE -ne 0) { throw "PostgreSQL connectivity check failed." }
} else {
    & $PythonExe -c "from ai_app.database import DatabaseManager; from ai_app.config import CONFIG; db = DatabaseManager(CONFIG.db_path); res = db.migrate_legacy_sqlite(CONFIG.legacy_db_path); print('SQLite ready:', CONFIG.db_path, '| Legacy migration:', res)"
}

# 5. Stop duplicate listener on $Port if already bound by stale process
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        if ($health.status -eq "ok") {
            Write-Host "ThinkFrame AI V3 is already running at http://127.0.0.1:$Port" -ForegroundColor Green
            if (-not $SkipBrowser) { Start-Process "http://127.0.0.1:$Port" }
            exit 0
        }
    } catch {
        foreach ($c in $existing) {
            if ($c.OwningProcess -gt 0) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue }
        }
    }
}

# 6. Start FastAPI backend (which also auto-starts & warms up llama-server.exe when model is present)
$bindHost = if ($LocalWifi -or $env:THINKFRAME_HOST -eq "0.0.0.0") { "0.0.0.0" } else { "127.0.0.1" }
Write-Host "Launching FastAPI backend on http://${bindHost}:$Port ..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "ai_app.api:app", "--host", $bindHost, "--port", "$Port" -WorkingDirectory $PSScriptRoot -PassThru -WindowStyle Hidden

# 7. Wait for readiness
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 5
        if ($h.status -eq "ok") {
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
