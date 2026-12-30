<#
.SYNOPSIS
    Safely restores a compressed PostgreSQL backup into a separate recovery database (`thinkframe_recovery`)
    without overwriting the active `thinkframe_production` database.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$DumpFile,
    [string]$RecoveryDb = "thinkframe_recovery",
    [string]$PgBin = "C:\Program Files\PostgreSQL\17\bin",
    [string]$PgUser = "postgres",
    [int]$PgPort = 5432
)

$ErrorActionPreference = "Stop"
if ($RecoveryDb -eq "thinkframe_production") {
    throw "Safety block: Restore-PostgreSQL.ps1 refuses to overwrite active 'thinkframe_production' directly."
}
if (-not (Test-Path -LiteralPath $DumpFile)) {
    throw "Dump file not found: $DumpFile"
}

$psql = Join-Path $PgBin "psql.exe"
$pgRestore = Join-Path $PgBin "pg_restore.exe"

& $pgRestore -l $DumpFile | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Backup integrity check failed: $DumpFile" }

& $psql -h 127.0.0.1 -p $PgPort -U $PgUser -c "DROP DATABASE IF EXISTS $RecoveryDb;" -v ON_ERROR_STOP=1 | Out-Null
& $psql -h 127.0.0.1 -p $PgPort -U $PgUser -c "CREATE DATABASE $RecoveryDb;" -v ON_ERROR_STOP=1 | Out-Null
& $pgRestore -h 127.0.0.1 -p $PgPort -U $PgUser -d $RecoveryDb --no-owner --no-privileges $DumpFile
if ($LASTEXITCODE -ne 0) { throw "pg_restore into $RecoveryDb failed." }

$counts = & $psql -h 127.0.0.1 -p $PgPort -U $PgUser -d $RecoveryDb -t -A -c "SELECT 'chats=' || (SELECT COUNT(*) FROM chats) || ', messages=' || (SELECT COUNT(*) FROM messages);"
Write-Host "Restored into isolated recovery database '$RecoveryDb': $counts" -ForegroundColor Green
Write-Host "Inspect '$RecoveryDb' before performing any controlled cutover." -ForegroundColor Cyan
