<#
.SYNOPSIS
    Builds, verifies, and publishes Lumina Gallery's release APK (up to 2 GB) to GitHub Releases.
.DESCRIPTION
    Supports large on-device AI models (SCRFD-10G, ArcFace ResNet50, DINOv2-Small, U2-Net-P, YOLO11-seg)
    that exceed GitHub's 100 MB Git file limit. Embeds the exact SHA-256 digest in the release notes
    (alongside GitHub Releases' native asset digest) so AppUpdateManager on phones verifies integrity
    and never loops.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [Parameter(Mandatory = $true)]
    [string]$Title,

    [Parameter(Mandatory = $true)]
    [string]$Notes,

    [switch]$SkipTests,
    [switch]$BuildOnly,
    [switch]$UseExistingApk
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:JAVA_HOME = 'C:\Users\corne\.jdks\jdk-21.0.13.1+2'
$gradleArgs = @(
    '-Dorg.gradle.jvmargs=-Xmx2304m',
    '-Dkotlin.daemon.jvmargs=-Xmx1024m',
    '--no-daemon',
    '--max-workers=1'
)

if (-not $UseExistingApk) {
    if (-not $SkipTests) {
        Write-Host '==> Running unit tests (testDebugUnitTest)...' -ForegroundColor Cyan
        & .\gradlew.bat testDebugUnitTest @gradleArgs
        if ($LASTEXITCODE -ne 0) { throw "Unit tests failed with exit code $LASTEXITCODE" }
    }

    Write-Host '==> Ensuring flagship AI models (SCRFD-10G, ArcFace ResNet50, DINOv2-Small) are staged...' -ForegroundColor Cyan
    & (Join-Path $PSScriptRoot 'fetch-flagship-models.ps1')

    Write-Host '==> Building minified flagship release APK (assembleRelease -Plumina.flagshipModels=true)...' -ForegroundColor Cyan
    $kotlincReleaseCache = Join-Path $repoRoot 'app\build\intermediates\built_in_kotlinc\release'
    if (Test-Path $kotlincReleaseCache) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $kotlincReleaseCache
    }
    & .\gradlew.bat assembleRelease '-Plumina.flagshipModels=true' '-Pkotlin.incremental=false' @gradleArgs
    if ($LASTEXITCODE -ne 0) { throw "assembleRelease failed with exit code $LASTEXITCODE" }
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
$namedApk = Join-Path $stagingDir 'Lumina-Gallery.apk'
Copy-Item -Force $apkPath $namedApk
Write-Host "==> Staged Flagship APK: $namedApk ($sizeMb MB)" -ForegroundColor Green

if ($BuildOnly) {
    Write-Host '==> -BuildOnly specified; skipping GitHub Release upload.' -ForegroundColor Yellow
    Write-Host "    Upload $namedApk to GitHub Releases and include 'SHA256:$sha256' in the release notes." -ForegroundColor Yellow
    exit 0
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI ('gh') is not installed. Install via: winget install --id GitHub.cli ; then run: gh auth login"
}

$fullNotes = "$Notes`n`nSHA256:$sha256"
$notesFile = Join-Path $stagingDir 'release-notes.tmp.md'
Set-Content -Path $notesFile -Value $fullNotes -Encoding UTF8

try {
    Write-Host "==> Publishing GitHub Release '$Tag' (Lumina-Gallery.apk, $sizeMb MB)..." -ForegroundColor Cyan
    & gh release create $Tag $namedApk --title $Title --notes-file $notesFile --latest
    if ($LASTEXITCODE -ne 0) { throw "gh release create failed with exit code $LASTEXITCODE" }
    Write-Host "==> Published GitHub Release '$Tag' successfully!" -ForegroundColor Green
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $notesFile
    Remove-Item -Force -ErrorAction SilentlyContinue $namedApk
}
