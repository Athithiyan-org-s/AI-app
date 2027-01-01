param(
    [string]$Model = "",
    [int]$Port = 8000,
    [int]$InferenceTimeout = 180,
    [switch]$Demo
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if ($Demo -or $Model) { throw "Use the installed models through the TFA 1.1 selector." }
& (Join-Path $PSScriptRoot 'Start-Local.ps1') -Port $Port
if ($LASTEXITCODE -ne 0) { throw "AI App server exited with code $LASTEXITCODE." }
