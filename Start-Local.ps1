$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Starting ThinkFrame AI..." -ForegroundColor Cyan

# 1. Start Ollama if required
function Test-Ollama {
    try {
        Invoke-RestMethod "http://127.0.0.1:11434/api/tags" `
            -TimeoutSec 2 -ErrorAction Stop | Out-Null
        return $true
    } catch {
        return $false
    }
}

if (-not (Test-Ollama)) {
    Start-Process ollama.exe -ArgumentList "serve"

    for ($i = 0; $i -lt 30; $i++) {
        if (Test-Ollama) { break }
        Start-Sleep -Seconds 1
    }
}

if (-not (Test-Ollama)) {
    throw "Ollama failed to start."
}

Write-Host "Ollama ready." -ForegroundColor Green

# Docker Desktop readiness
function Test-DockerEngine {
    try {
        docker.exe info --format '{{.ServerVersion}}' 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

if (-not (Test-DockerEngine)) {
    Write-Host "Starting Docker Desktop..." -ForegroundColor Cyan

    $dockerPath = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"

    if (-not (Test-Path $dockerPath)) {
        throw "Docker Desktop not found at its default installation path."
    }

    Start-Process -FilePath $dockerPath

    for ($i = 0; $i -lt 60; $i++) {
        if (Test-DockerEngine) { break }

        Write-Host "Waiting for Docker engine..."
        Start-Sleep -Seconds 3
    }
}

if (-not (Test-DockerEngine)) {
    throw "Docker engine is unavailable. Check Docker Desktop and its Linux engine."
}

Write-Host "Docker engine ready." -ForegroundColor Green

# PostgreSQL readiness check
$dbContainer = "supabase_db_ai-app-development"
$runningContainers = docker ps --format '{{.Names}}'

if ($runningContainers -contains $dbContainer) {

    Write-Host "Checking PostgreSQL..." -ForegroundColor Cyan
    $dbReady = $false

    for ($i = 0; $i -lt 180; $i++) {
        docker exec $dbContainer pg_isready -h 127.0.0.1 -p 5432 -U postgres -q

        if ($LASTEXITCODE -eq 0) {
            $dbReady = $true
            break
        }

        Write-Host "Waiting for PostgreSQL readiness..." -ForegroundColor Yellow
        Start-Sleep -Seconds 10
    }

    if (-not $dbReady) {
        docker logs --tail 30 $dbContainer
        throw "PostgreSQL is not ready. Database preserved."
    }

    Write-Host "PostgreSQL ready." -ForegroundColor Green
}

# 2. Start local Supabase
npx.cmd supabase start --exclude logflare,vector

if ($LASTEXITCODE -ne 0) {
    throw "Supabase startup failed."
}

# 3. Configure local environment
$status = npx.cmd supabase status -o json | Out-String
$config = $status | ConvertFrom-Json

$env:SUPABASE_URL = "http://127.0.0.1:54321"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:SUPABASE_PUBLISHABLE_KEY = $config.PUBLISHABLE_KEY

if (-not $env:SUPABASE_PUBLISHABLE_KEY) {
    $env:SUPABASE_PUBLISHABLE_KEY = $config.ANON_KEY
}

if (-not $env:SUPABASE_PUBLISHABLE_KEY) {
    throw "Local Supabase public key not found."
}

# 4. Build frontend
npm.cmd run build

if ($LASTEXITCODE -ne 0) {
    throw "Frontend build failed."
}

# 5. Start backend Edge Functions
Start-Process powershell.exe -ArgumentList `
    '-NoExit -Command "npx.cmd supabase functions serve workspace --env-file supabase/functions/.env"'

# 6. Start frontend
Start-Process powershell.exe -ArgumentList `
    '-NoExit -Command "py -3 -m http.server 8080 --bind 127.0.0.1 --directory dist"'

# 7. Configure worker credentials
if (-not $env:TFM_OWNER_EMAIL) {
    $env:TFM_OWNER_EMAIL = Read-Host "Workspace owner email"
}

if (-not $env:WORKER_EMAIL) {
    $env:WORKER_EMAIL = Read-Host "Worker account email"
}

if (-not $env:WORKER_PASSWORD) {
    $password = Read-Host "Worker password" -AsSecureString
    $credential = New-Object System.Management.Automation.PSCredential(
        $env:WORKER_EMAIL, $password
    )
    $env:WORKER_PASSWORD = $credential.GetNetworkCredential().Password
}

# 8. Start Node.js worker
Start-Process powershell.exe -ArgumentList `
    '-NoExit -Command "node --experimental-strip-types worker-node/service.mts serve"'

# 9. Open application
Start-Sleep -Seconds 3
Start-Process "http://127.0.0.1:8080"

Write-Host ""
Write-Host "ThinkFrame AI services launched." -ForegroundColor Green
Write-Host "App: http://127.0.0.1:8080"
Write-Host "Ollama: http://127.0.0.1:11434"
Write-Host "Supabase: http://127.0.0.1:54321"
Write-Host "Check worker and backend windows for readiness."


