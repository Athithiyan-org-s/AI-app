param(
    [switch]$Full,
    [int]$Port = 8000
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = "E:\ThinkFrame-AI\venv\Scripts\python.exe"
$IsoDb = Join-Path $Root "data\test_isolated.sqlite3"
$env:THINKFRAME_DB = $IsoDb

$startTime = Get-Date
Write-Output "=== ThinkFrame AI V3.4 Unified Test Runner (Full=$Full) ==="

.\Stop-Local.ps1 -Port $Port | Out-Null
Remove-Item "$IsoDb*" -ErrorAction SilentlyContinue

Write-Output "--- Starting isolated server on port $Port ---"
.\Start-Local.ps1 -Port $Port -SkipBrowser | Out-Null
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 5
        if ($h.engine_running) { $ready = $true; break }
    } catch {}
    Start-Sleep -Seconds 1
}
Write-Output "Server ready: $ready"

$suites = @(
    "tests/test_connectors.py",
    "tests/test_v3_platform.py",
    "tests/test_memory_and_conversation.py",
    "tests/test_response_quality.py",
    "tests/test_dequantize_fp8.py",
    "tests/test_voice_and_apps_nav.py",
    "tests/test_autonomous_e2e.py",
    "tests/test_live_e2e.py",
    "tests/test_playwright_ui.py",
    "tests/test_full_browser_workflow.py"
)
if ($Full) {
    $suites += @("tests/test_ui_redesign_50.py")
}

Write-Output "--- Running Python & Playwright Suites ---"
& $Py -m pytest @suites -v
$pyExit = $LASTEXITCODE

.\Stop-Local.ps1 -Port $Port | Out-Null
Remove-Item "$IsoDb*" -ErrorAction SilentlyContinue

$fullExit = 0
if ($Full) {
    Write-Output "--- Running Full Autonomous & Large-App Suites ---"
    & $Py -m pytest tests/test_large_app_dev.py tests/test_real_model_dev.py tests/test_autonomous_scenarios_aj.py tests/test_autonomous_scenarios_20.py -v
    $fullExit = $LASTEXITCODE
}

Write-Output "--- Running Node.js Tests ---"
node --test tests/markdown.test.js tests/tools.test.mjs
$nodeExit = $LASTEXITCODE

$elapsed = [math]::Round(((Get-Date) - $startTime).TotalSeconds, 1)
Write-Output "=== Summary: PythonExit=$pyExit | FullExit=$fullExit | NodeExit=$nodeExit | Duration=${elapsed}s ==="
if ($pyExit -ne 0 -or $fullExit -ne 0 -or $nodeExit -ne 0) { exit 1 }
exit 0
