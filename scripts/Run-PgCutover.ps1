<#
.SYNOPSIS
    Interactive, secure local PostgreSQL cutover:
    Prompts securely for the postgres superuser password (never logged or stored),
    provisions the 4 isolated DBs/roles, backs up SQLite, runs Alembic + data migration,
    reconciles counts, enables pgvector/pg_trgm, and registers scheduled backups.
#>
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$sec = Read-Host "Enter PostgreSQL 'postgres' superuser password" -AsSecureString
$bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
try {
    $env:PGPASSWORD = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)

    # 1. Create 4 isolated DBs & least-privilege roles + .env.local
    & "$PSScriptRoot\Setup-PostgreSQL.ps1"

    # Load generated .env.local
    Get-Content ".\.env.local" | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2].Trim(), "Process")
        }
    }

    $psql = "C:\Program Files\PostgreSQL\17\bin\psql.exe"
    $py = "E:\ThinkFrame-AI\venv\Scripts\python.exe"

    # 2. Enable vector extension in all 4 DBs if installed
    if (Test-Path "C:\Program Files\PostgreSQL\17\share\extension\vector.control") {
        foreach ($db in @("thinkframe_production", "thinkframe_development", "thinkframe_test", "thinkframe_benchmark")) {
            & $psql -h 127.0.0.1 -U postgres -d $db -c "CREATE EXTENSION IF NOT EXISTS vector;" -v ON_ERROR_STOP=1 | Out-Null
        }
        Write-Host "Enabled pgvector extension in all 4 databases." -ForegroundColor Green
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
print('Credential isolation verified: test/benchmark roles blocked from production.')
"
    if ($LASTEXITCODE -ne 0) { throw "Credential isolation check failed." }

    # 4. WAL-consistent SQLite backup
    & $py -c "from pathlib import Path; from ai_app.pg_migration import backup_sqlite_with_wal; res = backup_sqlite_with_wal(Path('data/thinkframe_v3.sqlite3'), Path('data/backups')); print('SQLite backup:', res)"
    if ($LASTEXITCODE -ne 0) { throw "SQLite backup failed." }

    # 5. Apply Alembic schema to production, test, benchmark, development
    foreach ($urlKey in @("THINKFRAME_DATABASE_URL", "THINKFRAME_TEST_DATABASE_URL", "THINKFRAME_BENCHMARK_DATABASE_URL", "THINKFRAME_DEV_DATABASE_URL")) {
        $env:DATABASE_URL = [Environment]::GetEnvironmentVariable($urlKey, "Process")
        & $py -m alembic upgrade head
        if ($LASTEXITCODE -ne 0) { throw "Alembic upgrade failed for $urlKey" }
    }

    # 6. Migrate genuine user data & reconcile counts
    & $py -c "import os, json; from pathlib import Path; from ai_app.pg_migration import migrate_sqlite_to_postgres
rep = migrate_sqlite_to_postgres(Path('data/thinkframe_v3.sqlite3'), os.environ['THINKFRAME_DATABASE_URL'], exclude_test_records=True)
Path('data/pg_migration_report.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
print('Migration reconciled:', rep['reconciled'], '| Excluded test chats:', rep['excluded_test_chats'])
for t, s in rep['tables'].items():
    print(f'  {t}: src={s[\"source\"]} dst={s[\"destination\"]} ok={s[\"ok\"]}')
assert rep['reconciled'], 'Migration reconciliation failed!'
"
    if ($LASTEXITCODE -ne 0) { throw "Data migration or reconciliation failed." }

    # 7. Run initial PostgreSQL backup & register daily scheduled backup
    & "$PSScriptRoot\Backup-PostgreSQL.ps1" -Database "thinkframe_production"

    try {
        $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\Backup-PostgreSQL.ps1`""
        $trigger = New-ScheduledTaskTrigger -Daily -At 3:00AM
        Register-ScheduledTask -TaskName "ThinkFrameAI-PostgreSQL-DailyBackup" -Action $action -Trigger $trigger -Description "Daily compressed pg_dump backup of thinkframe_production" -Force | Out-Null
        Write-Host "Registered daily scheduled backup task: ThinkFrameAI-PostgreSQL-DailyBackup" -ForegroundColor Green
    } catch {
        Write-Warning "Could not register scheduled task automatically: $_"
    }

    Write-Host "PostgreSQL cutover complete! Run .\Start-Local.ps1 to start ThinkFrame AI on PostgreSQL." -ForegroundColor Green | Tee-Object -FilePath "data\pg_cutover_status.txt"
} finally {
    $env:PGPASSWORD = ""
    [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
}
