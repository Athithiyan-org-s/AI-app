<#
.SYNOPSIS
    Installs minimal Visual Studio 2022 C++ Build Tools (if needed) and builds/installs pgvector from official source for PostgreSQL 17 x64.
    Requires Administrator privileges.
#>
$ErrorActionPreference = "Stop"
Start-Transcript -Path "D:\project\New folder\data\pgvector_install.log" -Force | Out-Null

try {
    $pgRoot = "C:\Program Files\PostgreSQL\17"
    if (-not (Test-Path (Join-Path $pgRoot "bin\psql.exe"))) {
        throw "PostgreSQL 17 not found at $pgRoot"
    }

    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vcvars = $null
    if (Test-Path $vswhere) {
        $instPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($instPath) {
            $cand = Join-Path $instPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { $vcvars = $cand }
        }
    }

    if (-not $vcvars) {
        Write-Host "Installing Visual Studio 2022 C++ Build Tools (minimal VCTools + Windows SDK)..." -ForegroundColor Cyan
        winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --accept-package-agreements --accept-source-agreements --override "--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
        if (Test-Path $vswhere) {
            $instPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            if ($instPath) {
                $cand = Join-Path $instPath "VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { $vcvars = $cand }
            }
        }
    }

    if (-not $vcvars) {
        throw "vcvars64.bat not found after Visual Studio Build Tools installation."
    }
    Write-Host "Using vcvars64: $vcvars" -ForegroundColor Green

    $srcDir = Join-Path $env:TEMP "pgvector_src"
    if (Test-Path $srcDir) { Remove-Item -Recurse -Force $srcDir }
    git clone --branch v0.8.0 --depth 1 https://github.com/pgvector/pgvector.git $srcDir
    if ($LASTEXITCODE -ne 0) { throw "git clone pgvector failed." }

    $cmdLine = "`"$vcvars`" && set `"PGROOT=$pgRoot`" && cd /d `"$srcDir`" && nmake /F Makefile.win && nmake /F Makefile.win install"
    cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) { throw "pgvector nmake build/install failed." }

    if (-not (Test-Path (Join-Path $pgRoot "lib\vector.dll"))) {
        throw "vector.dll not found in $pgRoot\lib after build."
    }
    Write-Host "pgvector installed successfully into $pgRoot" -ForegroundColor Green
} finally {
    Stop-Transcript | Out-Null
}
