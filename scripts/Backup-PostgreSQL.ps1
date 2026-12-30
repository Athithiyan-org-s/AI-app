<#
.SYNOPSIS
    Automated compressed PostgreSQL backup with retention pruning and pg_restore integrity check.
#>
param(
    [string]$Database = "thinkframe_production",
    [string]$PgBin = "C:\Program Files\PostgreSQL\17\bin",
    [string]$PgUser = "postgres",
    [int]$PgPort = 5432,
    [string]$BackupDir = "D:\project\New folder\data\pg_backups",
    [string]$SecondaryDir = "E:\ThinkFrame-AI\Backups",
    [int]$KeepCount = 14
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path $PSScriptRoot -Parent
$envLocal = Join-Path $repoRoot ".env.local"
$pgUrl = $env:THINKFRAME_DATABASE_URL
if (-not $pgUrl -and (Test-Path -LiteralPath $envLocal)) {
    Get-Content -LiteralPath $envLocal | ForEach-Object {
        if ($_ -match '^\s*THINKFRAME_DATABASE_URL\s*=\s*(.+)\s*$') { $pgUrl = $matches[1].Trim() }
    }
}

$pgDump = Join-Path $PgBin "pg_dump.exe"
$pgRestore = Join-Path $PgBin "pg_restore.exe"
if (-not (Test-Path -LiteralPath $pgDump)) { throw "pg_dump.exe not found at $pgDump" }

New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$outFile = Join-Path $BackupDir "${Database}_${ts}.dump"

if ($pgUrl -and $pgUrl -match '^postgresql(?:\+psycopg)?://([^:]+):([^@]+)@([^:/]+):(\d+)/(.+)$') {
    $env:PGPASSWORD = $matches[2]
    & $pgDump -h $matches[3] -p $matches[4] -U $matches[1] -Fc -f $outFile $matches[5]
    $env:PGPASSWORD = ""
} else {
    & $pgDump -h 127.0.0.1 -p $PgPort -U $PgUser -Fc -f $outFile $Database
}
if ($LASTEXITCODE -ne 0) { throw "pg_dump failed for $Database" }

# Verify archive integrity
& $pgRestore -l $outFile | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Backup archive verification failed: $outFile" }

if ($SecondaryDir -and (Test-Path (Split-Path $SecondaryDir -Qualifier))) {
    New-Item -ItemType Directory -Path $SecondaryDir -Force | Out-Null
    Copy-Item -Path $outFile -Destination (Join-Path $SecondaryDir (Split-Path $outFile -Leaf)) -Force
}

$old = Get-ChildItem -Path $BackupDir -Filter "${Database}_*.dump" | Sort-Object LastWriteTime -Descending | Select-Object -Skip $KeepCount
foreach ($f in $old) { Remove-Item -LiteralPath $f.FullName -Force }

Write-Host "Verified PostgreSQL backup: $outFile" -ForegroundColor Green
