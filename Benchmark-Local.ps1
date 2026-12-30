$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = "E:\ThinkFrame-AI\venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Write-Host "Running ThinkFrame AI Benchmark Suite..." -ForegroundColor Cyan
& $py -m mergekit_lab.benchmark_models --url "http://127.0.0.1:8081"
