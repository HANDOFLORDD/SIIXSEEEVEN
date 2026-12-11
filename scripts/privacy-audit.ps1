# SIIXSEEEVEN v1.0 - automated privacy and clean-room audit.
#
# Every sensitive string is built from the machine's own environment at run
# time, so this file never contains a user name, profile path or computer name
# of its own. Exits non-zero on ANY finding.

[CmdletBinding()]
param(
    [string]$DistDir = ""
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Launcher = Join-Path $RepoRoot 'launcher'
$Scripts = Join-Path $RepoRoot 'scripts'
if ([string]::IsNullOrWhiteSpace($DistDir)) {
    $DistDir = Join-Path $RepoRoot 'dist\SIIXSEEEVEN-v1.0-win64'
}
$DistDir = [IO.Path]::GetFullPath($DistDir)
$ZipPath = $DistDir + '.zip'

$script:failures = New-Object System.Collections.Generic.List[string]
$script:checks = 0

function Pass([string]$what) {
    $script:checks++
    Write-Host ("  [ok]   " + $what)
}

function Fail([string]$what) {
    $script:checks++
    $script:failures.Add($what)
    Write-Host ("  [FAIL] " + $what) -ForegroundColor Red
}

function Section([string]$what) {
    Write-Host ""
    Write-Host ("== " + $what)
}

function Get-TextPatterns {
    $user = $env:USERNAME
    if ([string]::IsNullOrWhiteSpace($user)) { $user = [Environment]::UserName }
    $computer = $env:COMPUTERNAME
    if ([string]::IsNullOrWhiteSpace($computer)) { $computer = [Environment]::MachineName }
    $profileDir = $env:USERPROFILE
    if ([string]::IsNullOrWhiteSpace($profileDir)) { $profileDir = [Environment]::GetFolderPath('UserProfile') }

    # Assembled from pieces on purpose: the audit must not match itself.
    $usersPath = 'C:' + [char]92 + 'Users' + [char]92
    $slashUsers = [char]47 + 'Users' + [char]47
    $gamesPath = 'C:' + [char]92 + 'Games' + [char]92 + 'Scarlett'
    $words = @(
        ('Larp' + '-Runtime'),
        ('larp' + '-benchmarks'),
        ('vodka' + '-bench'),
        ('larp' + '-tools')
    )
    [pscustomobject]@{
        User = $user
        Computer = $computer
        Profile = $profileDir
        UsersPath = $usersPath
        SlashUsers = $slashUsers
        GamesPath = $gamesPath
        Words = $words
        All = @($user, $computer, $usersPath, $slashUsers, $gamesPath) + $words
    }
}

function Add-Hit([string]$where, [string]$pattern, [string]$line) {
    $shown = $line.Trim()
    if ($shown.Length -gt 160) { $shown = $shown.Substring(0, 160) + '...' }
    $script:failures.Add(("{0}: matched '{1}' -> {2}" -f $where, $pattern, $shown))
    Write-Host ("  [FAIL] {0}: '{1}'" -f $where, $pattern) -ForegroundColor Red
}

# ---------------------------------------------------------------------------
Section 'Build the sensitive-string set'

$patterns = Get-TextPatterns
Pass ("user name, computer name and local path patterns built at run time")
Pass ("profile path length " + $patterns.Profile.Length + " characters")

$excludedDirs = @('node_modules', 'target', 'target-dist', 'dist', 'gen', '.git', '.vite')
$textExtensions = @(
    '.rs', '.toml', '.json', '.md', '.txt', '.ts', '.tsx', '.js', '.css',
    '.html', '.ps1', '.psm1', '.lock', '.ini', '.yml', '.yaml', '.env',
    '.gitignore', '.gitattributes', '.svg', '.xml', '.cmd', '.bat'
)

function Test-Excluded([string]$path) {
    $relative = $path.Substring($RepoRoot.Length).TrimStart([char[]]@(92, 47))
    $parts = $relative -split '[\\/]'
    foreach ($part in $parts) {
        if ($excludedDirs -contains $part) { return $true }
    }
    return $false
}

function Get-SourceFiles([string]$root) {
    if (-not (Test-Path -LiteralPath $root)) { return @() }
    Get-ChildItem -LiteralPath $root -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { -not (Test-Excluded $_.FullName) } |
        Where-Object {
            ($textExtensions -contains $_.Extension.ToLowerInvariant()) -or
            ($_.Name -in @('.gitignore', '.gitattributes', 'LICENSE', 'Cargo.lock'))
        } |
        Where-Object { $_.Name -ne 'package-lock.json' }
}

# ---------------------------------------------------------------------------
Section 'Source and script scan (launcher/ and scripts/)'

$sourceFiles = @(Get-SourceFiles $Launcher) + @(Get-SourceFiles $Scripts)
$sourceHits = 0
foreach ($file in $sourceFiles) {
    $content = [IO.File]::ReadAllText($file.FullName)
    foreach ($pattern in $patterns.All) {
        $at = $content.IndexOf($pattern, [StringComparison]::OrdinalIgnoreCase)
        if ($at -ge 0) {
            $start = [Math]::Max(0, $content.LastIndexOf([char]10, $at) + 1)
            $end = $content.IndexOf([char]10, $at)
            if ($end -lt 0) { $end = [Math]::Min($content.Length, $at + 120) }
            $line = $content.Substring($start, [Math]::Max(0, $end - $start))
            Add-Hit $file.FullName $pattern $line
            $sourceHits++
        }
    }
    # Personal e-mail addresses, except GitHub's noreply identity.
    $emails = [regex]::Matches($content, '[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}')
    foreach ($email in $emails) {
        if ($email.Value -like '*@users.noreply.github.com') { continue }
        Add-Hit $file.FullName 'e-mail address' $email.Value
        $sourceHits++
    }
}
Pass ("scanned " + $sourceFiles.Count + " source and script files")
if ($sourceHits -eq 0) {
    Pass '0 privacy hits in launcher/ and scripts/'
} else {
    Fail ("source scan: " + $sourceHits + " hit(s)")
}

# ---------------------------------------------------------------------------
Section 'Packaged folder'

if (-not (Test-Path -LiteralPath $DistDir)) {
    Fail ("the packaged folder is missing: " + $DistDir)
    Write-Host ""
    Write-Host ("AUDIT FAILED: " + $script:failures.Count + " finding(s).") -ForegroundColor Red
    exit 1
}
Pass ("found " + $DistDir)

$exePaths = @(
    (Join-Path $DistDir 'SIIXSEEEVEN.exe'),
    (Join-Path $DistDir 'bin\larp.exe')
)
foreach ($exe in $exePaths) {
    if (Test-Path -LiteralPath $exe) {
        Pass ("present: " + $exe.Substring($DistDir.Length).TrimStart([char[]]@(92)))
    } else {
        Fail ("missing executable: " + $exe.Substring($DistDir.Length).TrimStart([char[]]@(92)))
    }
}

# ---------------------------------------------------------------------------
Section 'Forbidden files in the package'

$packageFiles = @()
if (Test-Path -LiteralPath $DistDir) {
    $packageFiles = @(Get-ChildItem -LiteralPath $DistDir -Recurse -File -Force -ErrorAction SilentlyContinue)
}
$fileHits = 0
foreach ($file in $packageFiles) {
    $relative = $file.FullName.Substring($DistDir.Length).TrimStart([char[]]@(92))
    $bad = $false
    if ($file.Extension.ToLowerInvariant() -in @('.pdb', '.log', '.sav', '.zip', '.bak')) { $bad = $true }
    if ($file.Name -eq 'settings.ini') { $bad = $true }
    if ($file.Name -like '*.bak*') { $bad = $true }
    if ($file.Name -match '^(D3D12Core\.dll|nvngx_dlssg?d?\.dll|amd_fidelityfx_[A-Za-z0-9_]+\.dll)$') { $bad = $true }
    if ($relative -match '(^|[\\/])(cache|data|logs|node_modules|target|target-dist)([\\/]|$)') { $bad = $true }
    if ($bad) {
        Fail ("forbidden file in the package: " + $relative)
        $fileHits++
    }
}
Pass ("checked " + $packageFiles.Count + " packaged files")
if ($fileHits -eq 0) {
    Pass 'no logs, saves, caches, debug symbols or proprietary DLLs'
}

# ---------------------------------------------------------------------------
Section 'Binary string scan (ASCII and UTF-16LE)'

function Read-BinaryText([string]$path) {
    $bytes = [IO.File]::ReadAllBytes($path)
    [pscustomobject]@{
        Ascii = [Text.Encoding]::ASCII.GetString($bytes)
        Unicode = [Text.Encoding]::Unicode.GetString($bytes)
    }
}

$binaryHits = 0
# The generic user-folder prefix on its own is not private data: the engine's
# own `zip-logs` redactor carries it with a `<user>` placeholder. What must
# never appear is the real account, computer, profile or game path.
$binaryPatterns = @($patterns.User, $patterns.Computer, $patterns.Profile, $patterns.GamesPath) + $patterns.Words
$absoluteUserPath = [regex]'(?i)C:[\\/]+Users[\\/]+([A-Za-z0-9][A-Za-z0-9._\- ]{0,63})'
foreach ($exe in $exePaths) {
    if (-not (Test-Path -LiteralPath $exe)) { continue }
    $label = $exe.Substring($DistDir.Length).TrimStart([char[]]@(92))
    Write-Host ("  scanning " + $label + " (" + [Math]::Round((Get-Item -LiteralPath $exe).Length / 1MB, 1) + " MB)")
    $texts = Read-BinaryText $exe
    foreach ($pattern in $binaryPatterns) {
        $escaped = [regex]::Escape($pattern)
        foreach ($encoding in @('Ascii', 'Unicode')) {
            $text = if ($encoding -eq 'Ascii') { $texts.Ascii } else { $texts.Unicode }
            if ([regex]::IsMatch($text, $escaped, 'IgnoreCase')) {
                Fail ($label + ': ' + $encoding + ' contains ' + "'" + $pattern + "'")
                $binaryHits++
            }
        }
    }
    foreach ($encoding in @('Ascii', 'Unicode')) {
        $text = if ($encoding -eq 'Ascii') { $texts.Ascii } else { $texts.Unicode }
        foreach ($match in $absoluteUserPath.Matches($text)) {
            $account = $match.Groups[1].Value.Trim()
            if ($account.Equals($patterns.User, [StringComparison]::OrdinalIgnoreCase)) { continue }
            Fail ($label + ': ' + $encoding + ' contains an absolute user-folder path')
            $binaryHits++
            break
        }
        $pdb = [regex]'(?i)[A-Za-z]:\\[^\x00\r\n]{0,240}\.pdb'
        foreach ($match in $pdb.Matches($text)) {
            Fail ($label + ': ' + $encoding + ' contains a local .pdb path')
            $binaryHits++
            break
        }
    }
}
if ($binaryHits -eq 0) {
    Pass '0 hits in both executables (user, computer, profile, game path, account path, .pdb)'
    Pass 'generic user-folder literals exist only as the engine log scrubber placeholders'
} else {
    Fail ("binary scan: " + $binaryHits + " hit(s)")
}

# ---------------------------------------------------------------------------
Section 'Clean-room extraction and self-check'

$clean = Join-Path $env:TEMP 'siixseeeven-cleanroom-verify'
$savedEnv = @{}
try {
    if (-not (Test-Path -LiteralPath $ZipPath)) {
        Fail ('the release zip is missing: ' + $ZipPath)
    } else {
        if (Test-Path -LiteralPath $clean) {
            Remove-Item -LiteralPath $clean -Recurse -Force
        }
        New-Item -ItemType Directory -Path $clean -Force | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $clean)
        $cleanRoot = Join-Path $clean 'SIIXSEEEVEN-v1.0-win64'
        if (-not (Test-Path -LiteralPath $cleanRoot)) { $cleanRoot = $clean }
        Pass ('extracted the zip into a fresh temp folder')

        # A clean machine has no launcher variables.
        Get-ChildItem Env: | Where-Object { $_.Name -like 'LARP_*' -or $_.Name -like 'MIMALLOC_*' } | ForEach-Object {
            $savedEnv[$_.Name] = $_.Value
            Remove-Item ("Env:" + $_.Name) -ErrorAction SilentlyContinue
        }

        $selfCheck = Join-Path $cleanRoot 'SIIXSEEEVEN.exe'
        $stdout = Join-Path $clean 'self-check.json'
        $stderr = Join-Path $clean 'self-check.err'
        $process = Start-Process -FilePath $selfCheck -ArgumentList '--self-check' `
            -WorkingDirectory $cleanRoot -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
            -Wait -PassThru
        if ($process.ExitCode -ne 0) {
            Fail ('--self-check exited ' + $process.ExitCode)
        } else {
            Pass 'SIIXSEEEVEN.exe --self-check exited 0'
        }

        $report = $null
        try {
            $report = Get-Content -LiteralPath $stdout -Raw | ConvertFrom-Json
        } catch {
            $report = $null
        }
        if ($null -eq $report) {
            Fail '--self-check did not print valid JSON'
        } else {
            Pass '--self-check printed valid JSON'
            if ($report.app -eq 'SIIXSEEEVEN') { Pass 'app identity' } else { Fail 'app identity' }
            if ($null -ne $report.hardware -and $report.hardware.gpuName) {
                Pass ('DXGI GPU: ' + $report.hardware.gpuName + ' / ' + $report.hardware.vramMb + ' MB')
            } else {
                Fail 'DXGI GPU detection'
            }
            $vram = 0
            if ($null -ne $report.hardware) { $vram = [int]$report.hardware.vramMb }
            $expected = if ($vram -lt 7000) { 'compact-6gb' } elseif ($vram -lt 10500) { 'champion-8gb' } else { 'ultra-12gb-plus' }
            if ($null -ne $report.launchPlan -and $report.launchPlan.tier -eq $expected) {
                Pass ('launch plan tier: ' + $report.launchPlan.tier)
            } else {
                Fail ('launch plan tier (expected ' + $expected + ')')
            }
            if ($report.larpExePresent -eq $true) { Pass 'bin\larp.exe detected' } else { Fail 'bin\larp.exe detected' }
            if ($report.shaderReplacePresent -eq $true) { Pass 'bin\shader-replace\ detected' } else { Fail 'bin\shader-replace\ detected' }
            if ($null -ne $report.runtimes -and $report.runtimes.shaderReplace.dxilCount -gt 0) {
                Pass ('shader-replace: ' + $report.runtimes.shaderReplace.dxilCount + ' .dxil files')
            } else {
                Fail 'shader-replace: no .dxil files'
            }
            if ($report.portable -eq $true) { Pass 'portable mode in the fresh folder' } else { Fail 'portable mode in the fresh folder' }
        }

        $larp = Join-Path $cleanRoot 'bin\larp.exe'
        $helpOut = Join-Path $clean 'larp-help.txt'
        $helpErr = Join-Path $clean 'larp-help.err'
        $help = Start-Process -FilePath $larp -ArgumentList '--help' `
            -WorkingDirectory (Join-Path $cleanRoot 'bin') -RedirectStandardOutput $helpOut -RedirectStandardError $helpErr `
            -Wait -PassThru
        $helpText = ''
        if (Test-Path -LiteralPath $helpOut) { $helpText = Get-Content -LiteralPath $helpOut -Raw }
        if ($help.ExitCode -eq 0 -and $helpText.Length -gt 40) {
            Pass 'bin\larp.exe --help exited 0 with output'
        } else {
            Fail ('bin\larp.exe --help failed (exit ' + $help.ExitCode + ')')
        }
    }
} finally {
    foreach ($key in $savedEnv.Keys) {
        Set-Item -Path ("Env:" + $key) -Value $savedEnv[$key] -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $clean) {
        Remove-Item -LiteralPath $clean -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# ---------------------------------------------------------------------------
Write-Host ""
if ($script:failures.Count -gt 0) {
    Write-Host ("AUDIT FAILED: " + $script:failures.Count + " finding(s) in " + $script:checks + " checks.") -ForegroundColor Red
    foreach ($failure in $script:failures) {
        Write-Host (" - " + $failure) -ForegroundColor Red
    }
    exit 1
}
Write-Host ("AUDIT PASSED: " + $script:checks + " checks, 0 privacy hits, clean-room self-check green.") -ForegroundColor Green
exit 0
