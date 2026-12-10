# Build and archive the standalone Windows x64 desktop application.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$buildId = [Guid]::NewGuid().ToString('N')
$tempRoot = (Get-Item -LiteralPath ([IO.Path]::GetTempPath())).FullName
$package = Join-Path $tempRoot "GaussianPaintbrush-build-$buildId"
$app = Join-Path $package 'GaussianPaintbrush'
$archive = Join-Path $dist 'GaussianPaintbrush-Windows-x64.zip'
$temporaryArchive = "$archive.$buildId.tmp"

function Invoke-Uv {
    $uv = Get-Command uv -CommandType Application -ErrorAction Stop | Select-Object -First 1
    # Windows PowerShell 5 treats redirected native stderr as PowerShell errors.
    $ErrorActionPreference = 'Continue'
    & $uv.Source @args 2>&1 | ForEach-Object { $_.ToString() }
    if ($LASTEXITCODE -ne 0) { throw "uv $($args -join ' ') exited with code $LASTEXITCODE." }
}

Push-Location -LiteralPath $root
try {
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
        throw 'Build the distribution on 64-bit Windows.'
    }
    # PyInstaller analyzes src/ directly. A developer's editable install can stay in place.
    Invoke-Uv sync --locked --python 3.12 --no-dev --group packaging --no-install-project --inexact
    [void](New-Item -ItemType Directory -Path $dist -Force)
    Invoke-Uv run --no-sync python -m PyInstaller --noconfirm `
        --workpath (Join-Path $root 'build/pyinstaller') --distpath $package `
        (Join-Path $PSScriptRoot 'GaussianPaintbrush.spec')

    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'windows_assets/Start Here.txt') -Destination $app
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'windows_assets/Third-Party Notices.txt') -Destination $app

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    try {
        [IO.Compression.ZipFile]::CreateFromDirectory($app, $temporaryArchive, [IO.Compression.CompressionLevel]::Optimal, $true)
        Move-Item -LiteralPath $temporaryArchive -Destination $archive -Force
    } finally {
        if (Test-Path -LiteralPath $temporaryArchive) { Remove-Item -LiteralPath $temporaryArchive -Force }
    }
    $bytes = (Get-Item -LiteralPath $archive).Length
    $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash
    Write-Host "Archive: $archive ($bytes bytes)"
    Write-Host "SHA256: $hash"
} finally {
    Pop-Location
    if (Test-Path -LiteralPath $package) {
        $staging = (Get-Item -LiteralPath $package).FullName
        if ((Split-Path -Parent $staging) -eq $tempRoot -and (Split-Path -Leaf $staging) -eq "GaussianPaintbrush-build-$buildId") {
            try { Remove-Item -LiteralPath $staging -Recurse -Force }
            catch { Write-Warning "Could not remove staging directory $staging. $($_.Exception.Message)" }
        }
    }
}
