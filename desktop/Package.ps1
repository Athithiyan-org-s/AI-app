# Windows PowerShell 5.1. Build the per-user TFA 1.1 shell and offline launcher installer.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Drawing
foreach ($dir in @('sdk','package')) {
    if (!(Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
}
$archive = Join-Path $PSScriptRoot 'sdk\webview.zip'
if (!(Test-Path $archive)) {
    Invoke-WebRequest -UseBasicParsing -Uri 'https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/1.0.2903.40/microsoft.web.webview2.1.0.2903.40.nupkg' -OutFile $archive
}
if ((Get-FileHash $archive).Hash -ne 'EF128016DD1E51C59178C827ED5B8AA3322C57AFA8675D930F8109505542AD74') { throw 'Unexpected WebView2 SDK archive' }
$zip = [IO.Compression.ZipFile]::OpenRead($archive)
try {
    foreach ($entry in @('lib/net462/Microsoft.Web.WebView2.Core.dll','lib/net462/Microsoft.Web.WebView2.WinForms.dll','runtimes/win-x64/native/WebView2Loader.dll','LICENSE.txt','NOTICE.txt')) {
        $out = Join-Path $PSScriptRoot ('package\' + [IO.Path]::GetFileName($entry))
        [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry($entry), $out, $true)
    }
} finally { $zip.Dispose() }

# Multi-resolution Windows icon using the geometry of web/favicon.svg.
function Get-RoundPath([int]$inset, [int]$radius) {
    $path = New-Object Drawing.Drawing2D.GraphicsPath
    $d = $radius*2
    $end = 64-$inset-$d
    $path.AddArc($inset,$inset,$d,$d,180,90)
    $path.AddArc($end,$inset,$d,$d,270,90)
    $path.AddArc($end,$end,$d,$d,0,90)
    $path.AddArc($inset,$end,$d,$d,90,90)
    $path.CloseFigure()
    return $path
}
$icon = [IO.BinaryWriter]::new([IO.File]::Create((Join-Path $PSScriptRoot 'ThinkFrame.ico')))
$sizes = @(16,24,32,48,64,128,256)
$icon.Write([uint16]0); $icon.Write([uint16]1); $icon.Write([uint16]$sizes.Count)
$offset = 6+16*$sizes.Count
$images = @()
$outer = Get-RoundPath 0 16
$inner = Get-RoundPath 10 10
$star = [Drawing.PointF[]]@(
    [Drawing.PointF]::new(32,18),[Drawing.PointF]::new(35.4,28.6),[Drawing.PointF]::new(46,32),[Drawing.PointF]::new(35.4,35.4),
    [Drawing.PointF]::new(32,46),[Drawing.PointF]::new(28.6,35.4),[Drawing.PointF]::new(18,32),[Drawing.PointF]::new(28.6,28.6))


foreach($size in $sizes) {
    $bmp = [Drawing.Bitmap]::new($size,$size)
    $g = [Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'
    $g.ScaleTransform(($size/64),($size/64))
    $g.FillPath([Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#286749')),$outer)
    $g.DrawPath([Drawing.Pen]::new([Drawing.ColorTranslator]::FromHtml('#A8CEB7'),3.5),$inner)
    $g.FillPolygon([Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#ECF0ED')),$star)
    $ms = [IO.MemoryStream]::new()
    $bmp.Save($ms,[Drawing.Imaging.ImageFormat]::Png)
    $images += ,$ms.ToArray()
    $icon.Write([byte]($size%256)); $icon.Write([byte]($size%256)); $icon.Write([uint16]0)
    $icon.Write([uint16]1); $icon.Write([uint16]32)
    $icon.Write([int]$ms.Length); $icon.Write([int]$offset)
    $offset += $ms.Length
    $ms.Dispose(); $bmp.Dispose(); $g.Dispose()
}
foreach($image in $images){$icon.Write([byte[]]$image)}
$icon.Dispose()

$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$common = @('/nologo','/target:winexe','/platform:x64','/optimize+','/codepage:65001','/win32icon:ThinkFrame.ico','/win32manifest:app.manifest','/r:System.Windows.Forms.dll','/r:System.Drawing.dll')
& $csc @common '/out:package\ThinkFrame AI.exe' /r:System.Web.Extensions.dll /r:package\Microsoft.Web.WebView2.Core.dll /r:package\Microsoft.Web.WebView2.WinForms.dll Launcher.cs
if ($LASTEXITCODE) { throw 'Launcher packaging failed' }
$files = @('ThinkFrame AI.exe','Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll','WebView2Loader.dll','LICENSE.txt','NOTICE.txt')
$embedded = @($files | ForEach-Object { "/resource:package\$_,$_" })
& $csc @common @embedded /out:ThinkFrame-AI-Setup.exe /r:Microsoft.CSharp.dll Setup.cs
if ($LASTEXITCODE) { throw 'Installer packaging failed' }
Get-Item 'package\ThinkFrame AI.exe','ThinkFrame-AI-Setup.exe' | Select-Object FullName,Length
