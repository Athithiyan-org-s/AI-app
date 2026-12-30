param([int]$Port = 8000, [int]$LlamaPort = 8081)
$ErrorActionPreference = "SilentlyContinue"
Write-Host "Stopping ThinkFrame AI services..." -ForegroundColor Cyan

foreach ($p in @($Port, $LlamaPort)) {
    $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped process $($c.OwningProcess) on port $p" -ForegroundColor Green
        }
    }
}

Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "ThinkFrame AI stopped cleanly." -ForegroundColor Green
