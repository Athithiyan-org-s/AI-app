$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "Updating ThinkFrame AI V3..." -ForegroundColor Cyan
$py = "E:\ThinkFrame-AI\venv\Scripts\python.exe"
if (Test-Path $py) {
    & $py -m pip install -r requirements.txt
}
Write-Host "Update complete." -ForegroundColor Green
