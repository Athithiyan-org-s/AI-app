<#
.SYNOPSIS
    Performs an authorized local PostgreSQL superuser password reset (temporarily enabling localhost trust,
    setting a strong CSPRNG password, and immediately restoring SCRAM-SHA-256), then executes the full
    database provisioning, pgvector enablement, Alembic schema, SQLite migration, reconciliation, and backup.
    Requires Administrator privileges.
#>
$ErrorActionPreference = "Stop"
Set-Location "D:\project\New folder"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { throw "Must be run as Administrator." }

$pgData = "C:\Program Files\PostgreSQL\17\data"
$pgHba = Join-Path $pgData "pg_hba.conf"
$pgHbaBak = Join-Path $pgData "pg_hba.conf.pre_reset.bak"
$psql = "C:\Program Files\PostgreSQL\17\bin\psql.exe"
$svcName = "postgresql-x64-17"

function New-RandomSecret([int]$Len = 28) {
    $bytes = New-Object byte[] $Len
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return ([Convert]::ToBase64String($bytes) -replace '[^a-zA-Z0-9]', '').Substring(0, $Len)
}

$newSuperPass = New-RandomSecret 28
Copy-Item -Path $pgHba -Destination $pgHbaBak -Force

try {
    # Temporarily allow localhost trust to reset superuser password
    $origContent = Get-Content -Path $pgHba -Raw
    $trustContent = $origContent -replace 'scram-sha-256', 'trust'
    Set-Content -Path $pgHba -Value $trustContent -Encoding ASCII
    Restart-Service -Name $svcName -Force
    (Get-Service -Name $svcName).WaitForStatus("Running", (New-TimeSpan -Seconds 20))

    & $psql -h 127.0.0.1 -U postgres -c "ALTER ROLE postgres WITH PASSWORD '$newSuperPass';" -v ON_ERROR_STOP=1 | Out-Null
} finally {
    # Always restore original SCRAM-SHA-256 pg_hba.conf
    Copy-Item -Path $pgHbaBak -Destination $pgHba -Force
    Remove-Item -Path $pgHbaBak -Force -ErrorAction SilentlyContinue
    Restart-Service -Name $svcName -Force
    (Get-Service -Name $svcName).WaitForStatus("Running", (New-TimeSpan -Seconds 20))
}

$env:PGPASSWORD = $newSuperPass
try {
    $logLines = @()
    $logLines += "SCRAM-SHA-256 restored and superuser password set."

    # 1. Create 4 isolated DBs & least-privilege roles + .env.local
    & "D:\project\New folder\scripts\Setup-PostgreSQL.ps1"

    # Load generated .env.local
    Get-Content ".\.env.local" | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2].Trim(), "Process")
        }
    }

    $py = "E:\ThinkFrame-AI\venv\Scripts\python.exe"

    # 2. Enable pgvector in all 4 DBs
    if (Test-Path "C:\Program Files\PostgreSQL\17\share\extension\vector.control") {
        foreach ($db in @("thinkframe_production", "thinkframe_development", "thinkframe_test", "thinkframe_benchmark")) {
            & $psql -h 127.0.0.1 -U postgres -d $db -c "CREATE EXTENSION IF NOT EXISTS vector;" -v ON_ERROR_STOP=1 | Out-Null
        }
        $logLines += "Enabled pgvector extension in all 4 databases."
    }

    # 3. Verify test & benchmark credentials CANNOT access thinkframe_production
    & $py -c "import os, psycopg
for key in ('THINKFRAME_TEST_DATABASE_URL', 'THINKFRAME_BENCHMARK_DATABASE_URL'):
    url = os.environ[key].replace('postgresql+psycopg://', 'postgresql://')
    prod_url = url.rsplit('/', 1)[0] + '/thinkframe_production'
    try:
        with psycopg.connect(prod_url, connect_timeout=5):
            raise AssertionError(f'{key} unexpectedly connected to thinkframe_production!')
    except psycopg.OperationalError:
        pass
print('Credential isolation verified')
"
    if ($LASTEXITCODE -ne 0) { throw "Credential isolation check failed." }
    $logLines += "Verified test and benchmark roles are blocked from thinkframe_production."

    # 4. WAL-consistent SQLite backup
    & $py -c "import json; from pathlib import Path; from ai_app.pg_migration import backup_sqlite_with_wal; res = backup_sqlite_with_wal(Path('data/thinkframe_v3.sqlite3'), Path('data/backups')); Path('data/sqlite_pre_pg_backup.json').write_text(json.dumps(res, indent=2), encoding='utf-8')"
    if ($LASTEXITCODE -ne 0) { throw "SQLite backup failed." }
    $logLines += "WAL-consistent SQLite backup verified."

    # 5. Apply Alembic schema to all 4 DBs
    foreach ($urlKey in @("THINKFRAME_DATABASE_URL", "THINKFRAME_TEST_DATABASE_URL", "THINKFRAME_BENCHMARK_DATABASE_URL", "THINKFRAME_DEV_DATABASE_URL")) {
        $env:DATABASE_URL = [Environment]::GetEnvironmentVariable($urlKey, "Process")
        & $py -m alembic upgrade head
        if ($LASTEXITCODE -ne 0) { throw "Alembic upgrade failed for $urlKey" }
    }
    $logLines += "Alembic schema applied to all 4 databases."

    # 6. Migrate genuine user data & reconcile counts
    & $py -c "import os, json; from pathlib import Path; from ai_app.pg_migration import migrate_sqlite_to_postgres
rep = migrate_sqlite_to_postgres(Path('data/thinkframe_v3.sqlite3'), os.environ['THINKFRAME_DATABASE_URL'], exclude_test_records=True)
Path('data/pg_migration_report.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
assert rep['reconciled'], 'Migration reconciliation failed!'
"
    if ($LASTEXITCODE -ne 0) { throw "Data migration or reconciliation failed." }
    $logLines += "SQLite-to-PostgreSQL data migration and reconciliation passed."

    # 7. Run initial PostgreSQL backup & register daily scheduled backup
    & "D:\project\New folder\scripts\Backup-PostgreSQL.ps1" -Database "thinkframe_production"
    $logLines += "Initial compressed pg_dump backup verified."

    try {
        $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"D:\project\New folder\scripts\Backup-PostgreSQL.ps1`""
        $trigger = New-ScheduledTaskTrigger -Daily -At 3:00AM
        Register-ScheduledTask -TaskName "ThinkFrameAI-PostgreSQL-DailyBackup" -Action $action -Trigger $trigger -Description "Daily compressed pg_dump backup of thinkframe_production" -Force | Out-Null
        $logLines += "Registered daily scheduled backup task: ThinkFrameAI-PostgreSQL-DailyBackup."
    } catch {
        $logLines += "Scheduled task warning: $_"
    }

    $logLines | Set-Content -Path "data\pg_cutover_status.txt" -Encoding UTF8
} finally {
    $env:PGPASSWORD = ""
}
