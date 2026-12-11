# SIIXSEEEVEN v1.0 - portable release packager.
#
# Builds the launcher and a privacy-scrubbed larp.exe, stages the portable
# folder, zips it, and runs scripts/privacy-audit.ps1. No local path is
# hardcoded: the game files folder comes in as a parameter and everything else
# is derived from this repository.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package-release.ps1 `
#       -ShaderReplaceDir <folder with the clean .dxil shaders>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ShaderReplaceDir,

    [switch]$KeepZipOnFailure
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Launcher = Join-Path $RepoRoot 'launcher'
$Stage = Join-Path $RepoRoot 'dist\SIIXSEEEVEN-v1.0-win64'
$Zip = Join-Path $RepoRoot 'dist\SIIXSEEEVEN-v1.0-win64.zip'
$LarpTarget = Join-Path $RepoRoot 'target-dist'

function Step([string]$what) {
    Write-Host ""
    Write-Host ("== " + $what) -ForegroundColor Cyan
}

function Ok([string]$what) {
    Write-Host ("  [ok] " + $what) -ForegroundColor Green
}

function Invoke-Checked([string]$label, [scriptblock]$action) {
    & $action
    if ($LASTEXITCODE -ne 0) {
        throw ($label + " failed with exit code " + $LASTEXITCODE)
    }
}

if (-not (Test-Path -LiteralPath $ShaderReplaceDir -PathType Container)) {
    throw ("-ShaderReplaceDir is not a folder: " + $ShaderReplaceDir)
}
$ShaderReplaceDir = (Resolve-Path -LiteralPath $ShaderReplaceDir).Path

Step 'Engine freeze gate'
$tagCommit = (& git -C $RepoRoot rev-parse 'siixseeeven-v1.0^{commit}').Trim()
if (-not $tagCommit.StartsWith('46c16d97')) {
    throw ("siixseeeven-v1.0 must be 46c16d97; it is " + $tagCommit)
}
Ok ('tag siixseeeven-v1.0 = ' + $tagCommit.Substring(0, 8))

$diff = @(& git -C $RepoRoot diff --name-only siixseeeven-v1.0 -- crates apps)
$status = @(& git -C $RepoRoot status --porcelain -- crates apps)
$touched = New-Object System.Collections.Generic.List[string]
foreach ($path in $diff) {
    if (-not [string]::IsNullOrWhiteSpace($path)) { $touched.Add($path.Replace([char]92, [char]47)) }
}
foreach ($line in $status) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $path = $line.Substring(3).Trim()
    if ($path -match '^"(.*)"$') { $path = $matches[1] }
    if ($path -match ' -> (.*)$') { $path = $matches[1] }
    $path = $path.Replace([char]92, [char]47)
    if (-not $touched.Contains($path)) { $touched.Add($path) }
}
foreach ($path in $touched) {
    if ($path -notlike 'crates/larp-gpu/src/overlay/*') {
        throw ("a file outside crates/larp-gpu/src/overlay/ changed: " + $path)
    }
}
$shaderDiff = @(& git -C $RepoRoot diff --name-only siixseeeven-v1.0 -- crates/larp-shader)
$shaderStatus = @(& git -C $RepoRoot status --porcelain -- crates/larp-shader)
if ($shaderDiff.Count -gt 0 -or $shaderStatus.Count -gt 0) {
    throw 'crates/larp-shader/ differs from siixseeeven-v1.0'
}
foreach ($path in $touched) { Ok ('allowed change: ' + $path) }
Ok 'crates/larp-shader/ is identical to the frozen tag'

Step 'Privacy build flags'
$cargoHome = $env:CARGO_HOME
if ([string]::IsNullOrWhiteSpace($cargoHome)) {
    $cargoHome = Join-Path $env:USERPROFILE '.cargo'
}
$repoFull = (Resolve-Path -LiteralPath $RepoRoot).Path.TrimEnd([char[]]@(92))
# `larp-core` bakes `env!("CARGO_MANIFEST_DIR")` into the binary. Building from
# a substituted drive keeps that literal free of the user profile path without
# touching a single engine source file.
$virtualDrive = $null
foreach ($letter in @('Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z')) {
    if (-not (Test-Path -LiteralPath ("${letter}:\"))) { $virtualDrive = $letter; break }
}
if ($null -eq $virtualDrive) {
    throw 'no free drive letter for the privacy build'
}
$virtualRoot = "${virtualDrive}:\"
$flags = @(
    ('--remap-path-prefix=' + $virtualRoot + '=/src'),
    ('--remap-path-prefix=' + $repoFull + '=/src'),
    ('--remap-path-prefix=' + $cargoHome + '=/cargo'),
    ('--remap-path-prefix=' + $env:USERPROFILE + '=/user'),
    '-C',
    'link-arg=/DEBUG:NONE'
)
$previousEncoded = $env:CARGO_ENCODED_RUSTFLAGS
$previousRustflags = $env:RUSTFLAGS
$env:CARGO_ENCODED_RUSTFLAGS = ($flags -join ([char]0x1f))
Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
Ok ('engine manifest path will be ' + $virtualRoot + ' (subst), not the profile')
Ok 'source, cargo registry and profile paths remapped'
Ok 'debug directory and .pdb generation disabled (/DEBUG:NONE)'

try {
    Step 'Front-end (npm)'
    Push-Location $Launcher
    try {
        Invoke-Checked 'npm ci' { & npm ci }
        Ok 'npm ci'
        Invoke-Checked 'npm run build' { & npm run build }
        Ok 'npm run build (tsc --noEmit && vite build)'
    } finally {
        Pop-Location
    }

    Step 'SIIXSEEEVEN.exe (Tauri, privacy flags)'
    Push-Location $Launcher
    try {
        Invoke-Checked 'tauri build' { & npm run tauri -- build --no-bundle }
    } finally {
        Pop-Location
    }
    $launcherExe = Join-Path $Launcher 'src-tauri\target\release\SIIXSEEEVEN.exe'
    if (-not (Test-Path -LiteralPath $launcherExe)) {
        throw ('the Tauri build produced no executable at ' + $launcherExe)
    }
    Ok ('SIIXSEEEVEN.exe: ' + [Math]::Round((Get-Item -LiteralPath $launcherExe).Length / 1MB, 1) + ' MB')

    Step 'bin\larp.exe (privacy flags, isolated target-dist)'
    & subst.exe "${virtualDrive}:" $repoFull
    if ($LASTEXITCODE -ne 0) {
        throw ('subst ' + $virtualRoot + ' failed')
    }
    try {
        Push-Location $virtualRoot
        try {
            Invoke-Checked 'cargo build -p larp' {
                & cargo build --release -p larp --target-dir ($virtualRoot + 'target-dist')
            }
        } finally {
            Pop-Location
        }
    } finally {
        & subst.exe "${virtualDrive}:" /d
    }
    $larpExe = Join-Path $LarpTarget 'release\larp.exe'
    if (-not (Test-Path -LiteralPath $larpExe)) {
        throw ('the engine build produced no executable at ' + $larpExe)
    }
    Ok ('bin\larp.exe: ' + [Math]::Round((Get-Item -LiteralPath $larpExe).Length / 1MB, 1) + ' MB')
} catch {
    Write-Host ""
    Write-Host ("PACKAGING FAILED: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
} finally {
    if ($null -eq $previousEncoded) {
        Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
    } else {
        $env:CARGO_ENCODED_RUSTFLAGS = $previousEncoded
    }
    if ($null -eq $previousRustflags) {
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    } else {
        $env:RUSTFLAGS = $previousRustflags
    }
}

Step 'Stage the portable folder'
if (Test-Path -LiteralPath $Stage) {
    Remove-Item -LiteralPath $Stage -Recurse -Force
}
New-Item -ItemType Directory -Path (Join-Path $Stage 'bin') -Force | Out-Null
Copy-Item -LiteralPath $launcherExe -Destination (Join-Path $Stage 'SIIXSEEEVEN.exe')
Copy-Item -LiteralPath $larpExe -Destination (Join-Path $Stage 'bin\larp.exe')

$shaderDest = Join-Path $Stage 'bin\shader-replace'
New-Item -ItemType Directory -Path $shaderDest -Force | Out-Null
$shaderCount = 0
$allowed = @('.dxil', '.views', '.interface')
Get-ChildItem -LiteralPath $ShaderReplaceDir -Recurse -File -ErrorAction Stop | ForEach-Object {
    if (-not ($allowed -contains $_.Extension.ToLowerInvariant())) { return }
    $relative = $_.FullName.Substring($ShaderReplaceDir.Length).TrimStart([char[]]@(92, 47))
    $target = Join-Path $shaderDest $relative
    $parent = Split-Path -Parent $target
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    Copy-Item -LiteralPath $_.FullName -Destination $target
    $shaderCount++
}
if ($shaderCount -eq 0) {
    throw ('no .dxil/.views/.interface files under ' + $ShaderReplaceDir)
}
Ok ($shaderCount.ToString() + ' clean shader files copied (no .bak, cache or data)')

Copy-Item -LiteralPath (Join-Path $Launcher 'packaging\README.txt') -Destination (Join-Path $Stage 'README.txt')
Copy-Item -LiteralPath (Join-Path $Launcher 'packaging\THIRD-PARTY-NOTICES.txt') -Destination (Join-Path $Stage 'THIRD-PARTY-NOTICES.txt')
$license = Join-Path $RepoRoot 'LICENSE'
if (-not (Test-Path -LiteralPath $license)) { throw 'the repository has no LICENSE file' }
Copy-Item -LiteralPath $license -Destination (Join-Path $Stage 'LICENSE')
Ok 'README.txt, LICENSE and THIRD-PARTY-NOTICES.txt'

$hashLines = New-Object System.Collections.Generic.List[string]
Get-ChildItem -LiteralPath $Stage -Recurse -File | Sort-Object FullName | ForEach-Object {
    $relative = $_.FullName.Substring($Stage.Length).TrimStart([char[]]@(92, 47)).Replace([char]92, [char]47)
    $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $hashLines.Add($hash + '  ' + $relative)
}
$hashLines | Set-Content -LiteralPath (Join-Path $Stage 'SHA256SUMS.txt') -Encoding ASCII
Ok ('SHA256SUMS.txt: ' + $hashLines.Count + ' entries')

Step 'Create the zip'
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory(
    $Stage,
    $Zip,
    [IO.Compression.CompressionLevel]::Optimal,
    $true
)
$zipSize = [Math]::Round((Get-Item -LiteralPath $Zip).Length / 1MB, 1)
Ok ($Zip + ' (' + $zipSize + ' MB)')

Step 'Privacy audit and clean-room verification'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot 'scripts\privacy-audit.ps1') -DistDir $Stage
if ($LASTEXITCODE -ne 0) {
    if (-not $KeepZipOnFailure) {
        Remove-Item -LiteralPath $Zip -Force -ErrorAction SilentlyContinue
        Write-Host ("Removed the zip after a failed audit: " + $Zip) -ForegroundColor Red
    }
    throw 'the privacy audit failed; the release was not published'
}

Write-Host ""
Write-Host "PACKAGING PASSED" -ForegroundColor Green
Write-Host ("  Folder: " + $Stage)
Write-Host ("  Zip:    " + $Zip + " (" + $zipSize + " MB)")
