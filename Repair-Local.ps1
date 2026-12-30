$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "Repairing ThinkFrame AI V3 environment..." -ForegroundColor Cyan
& "$PSScriptRoot\Stop-Local.ps1"
$py = "E:\ThinkFrame-AI\venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    python -m venv "E:\ThinkFrame-AI\venv"
}
& $py -m pip install -r requirements.txt
& $py -c "from ai_app.database import DatabaseManager; from ai_app.config import CONFIG; db = DatabaseManager(CONFIG.db_path); print('DB repaired:', db.db_path)"
Write-Host "Repair complete." -ForegroundColor Green
