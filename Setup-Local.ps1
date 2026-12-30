param([switch]$SkipModels)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== ThinkFrame AI V3 Local Setup ===" -ForegroundColor Cyan

$venvPy = "E:\ThinkFrame-AI\venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "Creating Python virtual environment at E:\ThinkFrame-AI\venv..." -ForegroundColor Cyan
    python -m venv "E:\ThinkFrame-AI\venv"
}

Write-Host "Installing Python dependencies..." -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt

Write-Host "Initializing SQLite database and migrating legacy chats..." -ForegroundColor Cyan
& $venvPy -c "from ai_app.database import DatabaseManager; from ai_app.config import CONFIG; db = DatabaseManager(CONFIG.db_path); print(db.migrate_legacy_sqlite(CONFIG.legacy_db_path))"

if (-not $SkipModels) {
    Write-Host "Checking Hugging Face Ministral-3-3B-Instruct GGUF..." -ForegroundColor Cyan
    & $venvPy -c "from ai_app.hf_manager import HuggingFaceManager; from ai_app.config import CONFIG; hf = HuggingFaceManager(CONFIG); print('Primary GGUF:', hf.find_primary_instruct_gguf() or 'Not yet downloaded')"
}

Write-Host "Setup complete. Run .\Start-Local.ps1 to start ThinkFrame AI." -ForegroundColor Green
