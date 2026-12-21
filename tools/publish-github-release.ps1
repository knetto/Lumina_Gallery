<#
.SYNOPSIS
    Builds, verifies, generates smart binary delta patches (.lpatch), and publishes Lumina Gallery
    to GitHub Releases.
.DESCRIPTION
    By default builds the slim APK (~88-90 MB) whose heavyweight Flagship AI models live permanently
    in the decoupled `ai-models-v2` pack on-device (`noBackupFilesDir/models/`). Automatically
    generates & self-verifies bit-exact `LMNDLT01` delta patches (~6-8 MB) against up to the last
    4 published releases cached in `build/release-history/` so phones only download changed code
    and UI bytes!
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [Parameter(Mandatory = $true)]
    [string]$Title,

    [Parameter(Mandatory = $true)]
    [string]$Notes,

    [switch]$IncludeFlagshipModels,
    [switch]$SkipTests,
    [switch]$BuildOnly,
    [switch]$UseExistingApk,
    [switch]$CleanKotlin,
    [switch]$NoDaemon,
    [switch]$StopDaemonAfter
)

$ErrorActionPreference = 'Stop'
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:JAVA_HOME = 'C:\Users\corne\.jdks\jdk-21.0.13.1+2'
$javaExe = Join-Path $env:JAVA_HOME 'bin\java.exe'
$gradleArgs = @()
if ($NoDaemon) {
    $gradleArgs += '--no-daemon'
}

function Invoke-GradleLogged {
    param(
        [string[]]$TasksAndArgs,
        [string]$LogPath
    )
    if (Test-Path $LogPath) {
        Remove-Item -Force -ErrorAction SilentlyContinue $LogPath
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & .\gradlew.bat @TasksAndArgs 2>&1 | Tee-Object -FilePath $LogPath | Out-Host
        return [int]$LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

if (-not $UseExistingApk) {
    $gradleLog = Join-Path $env:TEMP 'lumina-release-gradle.log'
    try {
        if (-not $SkipTests) {
            Write-Host '==> Running unit tests (:app:testDebugUnitTest) on warm Gradle daemon...' -ForegroundColor Cyan
            $testArgs = @(':app:testDebugUnitTest') + $gradleArgs
            $testExit = Invoke-GradleLogged -TasksAndArgs $testArgs -LogPath $gradleLog
            if ($testExit -ne 0) { throw "Unit tests failed with exit code $testExit" }
        }

        Write-Host '==> Staging stripped arm64-v8a llama.cpp runtime...' -ForegroundColor Cyan
        & (Join-Path $PSScriptRoot 'fetch-llama-android-runtime.ps1')

        $flagshipFlag = if ($IncludeFlagshipModels) { 'true' } else { 'false' }
        if ($IncludeFlagshipModels) {
            Write-Host '==> Staging monolithic flagship AI models into APK...' -ForegroundColor Cyan
            & (Join-Path $PSScriptRoot 'fetch-flagship-models.ps1')
        } else {
            Write-Host '==> Building slim release APK (flagship AI models stay decoupled in ai-models-v2)...' -ForegroundColor Cyan
        }

        $buildArgs = @(':app:assembleRelease', "-Plumina.flagshipModels=$flagshipFlag") + $gradleArgs
        $kotlincReleaseCache = Join-Path $repoRoot 'app\build\intermediates\built_in_kotlinc\release'
        if ($CleanKotlin) {
            Write-Host '==> -CleanKotlin specified; wiping release Kotlin cache and disabling incremental compilation...' -ForegroundColor Yellow
            if (Test-Path $kotlincReleaseCache) {
                Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $kotlincReleaseCache
            }
            $buildArgs += '-Pkotlin.incremental=false'
        }

        $gradleExit = Invoke-GradleLogged -TasksAndArgs $buildArgs -LogPath $gradleLog
        if ($gradleExit -ne 0 -and -not $CleanKotlin) {
            $logText = if (Test-Path $gradleLog) { Get-Content -Path $gradleLog -Raw -ErrorAction SilentlyContinue } else { '' }
            if ($logText -match 'AccessDeniedException|Unable to delete|Could not close incremental caches|FileSystemException') {
                Write-Host '==> [WARN] Detected Windows incremental cache lock; stopping daemon, clearing release Kotlin cache, and retrying once...' -ForegroundColor Yellow
                & .\gradlew.bat --stop | Out-Null
                if (Test-Path $kotlincReleaseCache) {
                    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $kotlincReleaseCache
                }
                $retryArgs = @($buildArgs) + @('-Pkotlin.incremental=false')
                $gradleExit = Invoke-GradleLogged -TasksAndArgs $retryArgs -LogPath $gradleLog
            }
        }
        if ($gradleExit -ne 0) { throw "assembleRelease failed with exit code $gradleExit" }
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $gradleLog
    }
} else {
    Write-Host '==> -UseExistingApk specified; verifying already-built release APK...' -ForegroundColor Cyan
}

$apkPath = Join-Path $repoRoot 'app\build\outputs\apk\release\app-release.apk'
if (-not (Test-Path $apkPath)) { throw "Release APK not found at $apkPath" }

$sizeBytes = (Get-Item $apkPath).Length
$sizeMb = [math]::Round($sizeBytes / 1MB, 2)
Write-Host "==> Built APK: $sizeMb MB ($sizeBytes bytes)" -ForegroundColor Green
if ($sizeBytes -ge 2147483648) {
    throw "APK exceeds GitHub Releases 2 GB asset limit ($sizeMb MB)"
}

# Verify package ID via aapt2
$buildToolsRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk\build-tools'
$latestBt = Get-ChildItem $buildToolsRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $latestBt) { throw "Android SDK build-tools not found under $buildToolsRoot" }

$aapt2 = Join-Path $latestBt.FullName 'aapt2.exe'
$apksigner = Join-Path $latestBt.FullName 'apksigner.bat'

Write-Host '==> Verifying package ID with aapt2...' -ForegroundColor Cyan
$badging = & $aapt2 dump badging $apkPath | Select-Object -First 3
$badgingLine = ($badging | Where-Object { $_ -like "package:*" } | Select-Object -First 1)
Write-Host "    $badgingLine"
if ($badgingLine -notlike "*name='com.luminagallery.drive'*") {
    throw "Unexpected package ID in APK: $badgingLine"
}

Write-Host '==> Verifying signing certificate with apksigner...' -ForegroundColor Cyan
$sigOut = & $apksigner verify --print-certs $apkPath
$sigOut | ForEach-Object { Write-Host "    $_" }
if ($LASTEXITCODE -ne 0) { throw "apksigner verification failed" }

$sha256 = (Get-FileHash -Path $apkPath -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "==> APK SHA-256: $sha256" -ForegroundColor Green

$stagingDir = Join-Path $repoRoot 'build\release-upload'
New-Item -ItemType Directory -Force -Path $stagingDir | Out-Null
# Clean stale delta files from previous runs
Get-ChildItem -Path $stagingDir -Filter '*.lpatch' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

$namedApk = Join-Path $stagingDir 'Lumina-Gallery.apk'
Copy-Item -Force $apkPath $namedApk
Write-Host "==> Staged APK: $namedApk ($sizeMb MB)" -ForegroundColor Green

# Build & self-verify bit-exact smart delta patches (.lpatch) from up to the last 4 cached release APKs
$historyDir = Join-Path $repoRoot 'build\release-history'
New-Item -ItemType Directory -Force -Path $historyDir | Out-Null
$deltaBuilder = Join-Path $PSScriptRoot 'ApkDeltaBuilder.java'
$deltaAssets = @()
$deltaLines = @()

$prevApks = Get-ChildItem -Path $historyDir -Filter '*.apk' -File -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTimeUtc -Descending |
    Select-Object -First 4

foreach ($prev in $prevApks) {
    $prevSha = (Get-FileHash -Path $prev.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($prevSha -eq $sha256) { continue }

    $baseShort = $prevSha.Substring(0, 12)
    $patchName = "Lumina-Gallery-delta-$baseShort.lpatch"
    $patchPath = Join-Path $stagingDir $patchName
    Write-Host "==> Building & verifying smart delta from $($prev.Name) -> $patchName..." -ForegroundColor Cyan
    $out = & $javaExe $deltaBuilder $prev.FullName $namedApk $patchPath --verify
    if ($LASTEXITCODE -ne 0) {
        Write-Host "    [WARN] Delta build failed for $($prev.Name); skipping." -ForegroundColor Yellow
        Remove-Item -Force -ErrorAction SilentlyContinue $patchPath
        continue
    }
    $kv = @{}
    foreach ($line in $out) {
        if ($line -match '^([A-Z0-9_]+)=(.+)$') { $kv[$matches[1]] = $matches[2] }
    }
    $patchSize = [int64]$kv['PATCH_SIZE']
    $patchSha = $kv['PATCH_SHA256']
    $patchMb = [math]::Round($patchSize / 1MB, 2)
    $savedMb = [math]::Round(($sizeBytes - $patchSize) / 1MB, 2)
    if ($patchSize -gt 0 -and $patchSize -lt [int64]($sizeBytes * 0.85)) {
        Write-Host "    [OK] Verified delta: $patchName ($patchMb MB, saves $savedMb MB!)" -ForegroundColor Green
        $deltaAssets += $patchPath
        $deltaLines += "DELTA:${prevSha}:${patchSha}:${patchName}"
    } else {
        Write-Host "    [SKIP] Delta ($patchMb MB) not significantly smaller than full APK ($sizeMb MB)." -ForegroundColor Yellow
        Remove-Item -Force -ErrorAction SilentlyContinue $patchPath
    }
}

if ($BuildOnly) {
    if ($StopDaemonAfter) {
        Write-Host '==> Stopping Gradle daemon (-StopDaemonAfter)...' -ForegroundColor Cyan
        & .\gradlew.bat --stop | Out-Null
    }
    $stopwatch.Stop()
    $elapsed = [math]::Round($stopwatch.Elapsed.TotalSeconds, 1)
    Write-Host '==> -BuildOnly specified; skipping GitHub Release upload.' -ForegroundColor Yellow
    Write-Host "    Staged APK: $namedApk ($sizeMb MB), Deltas: $($deltaAssets.Count), Elapsed: ${elapsed}s" -ForegroundColor Yellow
    exit 0
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI ('gh') is not installed. Install via: winget install --id GitHub.cli ; then run: gh auth login"
}

$metaBlock = @("SHA256:$sha256") + $deltaLines
$fullNotes = "$Notes`n`n" + ($metaBlock -join "`n")
$notesFile = Join-Path $stagingDir 'release-notes.tmp.md'
Set-Content -Path $notesFile -Value $fullNotes -Encoding UTF8

try {
    $uploadFiles = @($namedApk) + $deltaAssets
    Write-Host "==> Publishing GitHub Release '$Tag' (APK $sizeMb MB + $($deltaAssets.Count) smart delta(s))..." -ForegroundColor Cyan
    & gh release create $Tag @uploadFiles --title $Title --notes-file $notesFile --latest
    if ($LASTEXITCODE -ne 0) { throw "gh release create failed with exit code $LASTEXITCODE" }

    # Cache this published APK in build/release-history/ so future releases auto-build tiny ~6-8 MB deltas from it!
    $safeTag = ($Tag -replace '[^A-Za-z0-9._-]', '_')
    $histFile = Join-Path $historyDir "${safeTag}__$($sha256.Substring(0, 12)).apk"
    Copy-Item -Force $apkPath $histFile
    # Retain only the 5 newest history APKs locally
    Get-ChildItem -Path $historyDir -Filter '*.apk' -File |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -Skip 5 |
        Remove-Item -Force -ErrorAction SilentlyContinue

    if ($StopDaemonAfter) {
        Write-Host '==> Stopping Gradle daemon (-StopDaemonAfter)...' -ForegroundColor Cyan
        & .\gradlew.bat --stop | Out-Null
    }
    $stopwatch.Stop()
    $elapsed = [math]::Round($stopwatch.Elapsed.TotalSeconds, 1)
    Write-Host "==> Published GitHub Release '$Tag' successfully in ${elapsed}s! Cached base APK for future delta patches." -ForegroundColor Green
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $notesFile
    Remove-Item -Force -ErrorAction SilentlyContinue $namedApk
    foreach ($d in $deltaAssets) {
        Remove-Item -Force -ErrorAction SilentlyContinue $d
    }
}
