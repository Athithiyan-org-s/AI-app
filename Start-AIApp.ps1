param(
    [string]$Model = "",
    [int]$Port = 8000,
    [int]$InferenceTimeout = 180,
    [switch]$Demo
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:AI_APP_PORT = "$Port"
$env:AI_APP_INFERENCE_TIMEOUT = "$InferenceTimeout"
if ($Demo) {
    $env:AI_APP_PROVIDER = "demo"
} else {
    $env:AI_APP_PROVIDER = "ollama"
    if (-not $env:OLLAMA_BASE_URL) {
        $env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
    }
    try {
        $tags = Invoke-RestMethod -Uri ($env:OLLAMA_BASE_URL.TrimEnd("/") + "/api/tags") -TimeoutSec 8
    } catch {
        throw "Cannot reach Ollama. Open the Ollama application, then run this script again."
    }
    $names = @($tags.models | ForEach-Object { $_.name } | Where-Object { $_ })
    if ($names.Count -eq 0) { throw "No Ollama models installed." }
    if (-not $Model) {
        if ($names -contains "thinkframe-ai:8b-fast") { $Model = "thinkframe-ai:8b-fast" }
        elseif ($env:AI_APP_MODEL -and ($names -contains $env:AI_APP_MODEL)) { $Model = $env:AI_APP_MODEL }
        else { $Model = $names[0] }
    }
    if ($names -notcontains $Model) { throw "Selected Ollama model is not installed: $Model" }
    $env:AI_APP_MODEL = $Model
}
Write-Host "Open http://127.0.0.1:$Port in your browser. Keep this window open."
python -X faulthandler -u -m uvicorn ai_app.api:app --host 127.0.0.1 --port $Port
if ($LASTEXITCODE -ne 0) { throw "AI App server exited with code $LASTEXITCODE." }
