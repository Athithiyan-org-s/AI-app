<#
.SYNOPSIS
    Installs native PostgreSQL 17 on Windows as a background service and configures ThinkFrame AI firewall access.
    Requires an elevated Administrator PowerShell session.
#>
$ErrorActionPreference = "Continue"
Start-Transcript -Path "D:\project\New folder\data\pg_install.log" -Force | Out-Null

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Stop-Transcript | Out-Null
    throw "This script must be run from an Administrator PowerShell window."
}

Write-Host "Installing PostgreSQL 17 via winget..." -ForegroundColor Cyan
winget install --id PostgreSQL.PostgreSQL.17 --exact --accept-package-agreements --accept-source-agreements --disable-interactivity
Write-Host "winget exit code: $LASTEXITCODE" -ForegroundColor Yellow

$svc = Get-Service -Name "postgresql-x64-17" -ErrorAction SilentlyContinue
if ($svc) {
    Set-Service -Name $svc.Name -StartupType Automatic
    if ($svc.Status -ne "Running") {
        Start-Service -Name $svc.Name
    }
    Write-Host "Service $($svc.Name) is $($svc.Status) (Automatic)." -ForegroundColor Green
} else {
    Write-Warning "PostgreSQL service 'postgresql-x64-17' was not found. Check C:\Program Files\PostgreSQL\17."
}

# Allow local Wi-Fi access to ThinkFrame AI API (port 8000) on Private networks only; keep PostgreSQL 5432 localhost-only.
$ruleName = "ThinkFrame AI Local Wi-Fi (TCP 8000)"
if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow | Out-Null
    Write-Host "Added Windows Firewall rule: $ruleName" -ForegroundColor Green
}
Stop-Transcript | Out-Null
