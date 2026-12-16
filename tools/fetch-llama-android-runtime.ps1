<#
.SYNOPSIS
    Stages and strips universal arm64-v8a llama.cpp (b13304) server + libmtmd binaries into
    app/src/main/jniLibs/arm64-v8a/ for Android 15/16/17 (16 KB page-aligned, W^X compliant).
#>
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$jniDir = Join-Path $repoRoot 'app\src\main\jniLibs\arm64-v8a'
$tmpDir = Join-Path $repoRoot 'build\tmp\llama-android-b13304'

$tag = 'b13304'
$assetName = "llama-$tag-bin-android-arm64.tar.gz"
$assetUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$assetName"
$expectedSha256 = 'b2b442fdee57872a9d1cce542f3aeb481a4562a2051e3399eea1879359e46723'
$tarPath = Join-Path $repoRoot "build\tmp\$assetName"
$stampPath = Join-Path $jniDir '.llama-runtime-stamp'
$expectedStamp = "${tag}:$expectedSha256"

$vulkanLibPath = Join-Path $jniDir 'libggml-vulkan.so'
if ((Test-Path $vulkanLibPath) -and (Test-Path $stampPath) -and ((Get-Content $stampPath -Raw).Trim() -match '-vulkan-')) {
    $vkStamp = (Get-Content $stampPath -Raw).Trim()
    $vkTotalMb = [math]::Round(((Get-ChildItem -Path $jniDir -File -Filter '*.so' | Measure-Object -Property Length -Sum).Sum) / 1MB, 2)
    Write-Host "[OK] Preserving custom Vulkan llama.cpp runtime ($vkStamp, $vkTotalMb MB raw)." -ForegroundColor Green
    exit 0
}

$requiredFiles = @(
    'libllama_server.so',
    'libllama-server-impl.so',
    'libllama-common.so',
    'libmtmd.so',
    'libllama.so',
    'libggml.so',
    'libggml-base.so',
    'libggml-cpu-android_armv8.0_1.so',
    'libggml-cpu-android_armv8.2_1.so',
    'libggml-cpu-android_armv8.2_2.so',
    'libggml-cpu-android_armv8.6_1.so',
    'libggml-cpu-android_armv9.0_1.so',
    'libggml-cpu-android_armv9.2_1.so',
    'libggml-cpu-android_armv9.2_2.so'
)

$allPresent = (Test-Path $stampPath) -and ((Get-Content $stampPath -Raw).Trim() -eq $expectedStamp) -and (
    ($requiredFiles | Where-Object { -not (Test-Path (Join-Path $jniDir $_)) }).Count -eq 0
)
if ($allPresent) {
    $totMb = [math]::Round((($requiredFiles | ForEach-Object { (Get-Item (Join-Path $jniDir $_)).Length } | Measure-Object -Sum).Sum) / 1MB, 2)
    Write-Host "[OK] llama.cpp $tag arm64-v8a stripped binaries already staged ($totMb MB raw)." -ForegroundColor Green
    exit 0
}

# Locate Android NDK llvm-strip
$ndkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk\ndk'
$llvmStrip = $null
if (Test-Path $ndkRoot) {
    $llvmStrip = Get-ChildItem -Path $ndkRoot -Recurse -Filter 'llvm-strip.exe' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $llvmStrip) {
    throw "Android NDK llvm-strip.exe not found under $ndkRoot. Install an NDK via Android SDK Manager (e.g. ndk;28.2.13676358)."
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $tarPath) | Out-Null
New-Item -ItemType Directory -Force -Path $jniDir | Out-Null

$needDownload = $true
if (Test-Path $tarPath) {
    $actual = (Get-FileHash -Path $tarPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -eq $expectedSha256) {
        $needDownload = $false
    } else {
        Remove-Item -Force -ErrorAction SilentlyContinue $tarPath
    }
}
if ($needDownload) {
    Write-Host "==> Downloading $assetName (87.2 MB)..." -ForegroundColor Cyan
    $part = "$tarPath.part"
    Invoke-WebRequest -Uri $assetUrl -OutFile $part -UseBasicParsing
    $actual = (Get-FileHash -Path $part -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expectedSha256) {
        Remove-Item -Force -ErrorAction SilentlyContinue $part
        throw "SHA-256 mismatch for $assetName (got $actual, expected $expectedSha256)"
    }
    Move-Item -Force $part $tarPath
}

if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

Write-Host "==> Extracting minimal llama-server + libmtmd runtime..." -ForegroundColor Cyan
& tar -xzf $tarPath -C $tmpDir
if ($LASTEXITCODE -ne 0) { throw "tar extraction failed with exit code $LASTEXITCODE" }

$extractedRoot = Get-ChildItem -Path $tmpDir -Directory | Select-Object -First 1
if (-not $extractedRoot) { throw "Unexpected archive layout in $tarPath" }

$copyMap = @{
    'llama-server'                      = 'libllama_server.so'
    'libllama-server-impl.so'           = 'libllama-server-impl.so'
    'libllama-common.so'                = 'libllama-common.so'
    'libmtmd.so'                        = 'libmtmd.so'
    'libllama.so'                       = 'libllama.so'
    'libggml.so'                        = 'libggml.so'
    'libggml-base.so'                   = 'libggml-base.so'
    'libggml-cpu-android_armv8.0_1.so'  = 'libggml-cpu-android_armv8.0_1.so'
    'libggml-cpu-android_armv8.2_1.so'  = 'libggml-cpu-android_armv8.2_1.so'
    'libggml-cpu-android_armv8.2_2.so'  = 'libggml-cpu-android_armv8.2_2.so'
    'libggml-cpu-android_armv8.6_1.so'  = 'libggml-cpu-android_armv8.6_1.so'
    'libggml-cpu-android_armv9.0_1.so'  = 'libggml-cpu-android_armv9.0_1.so'
    'libggml-cpu-android_armv9.2_1.so'  = 'libggml-cpu-android_armv9.2_1.so'
    'libggml-cpu-android_armv9.2_2.so'  = 'libggml-cpu-android_armv9.2_2.so'
}

foreach ($srcName in $copyMap.Keys) {
    $srcFile = Join-Path $extractedRoot.FullName $srcName
    if (-not (Test-Path $srcFile)) { throw "Missing expected binary in archive: $srcName" }
    $dstFile = Join-Path $jniDir $copyMap[$srcName]
    Copy-Item -Force $srcFile $dstFile
    & $llvmStrip --strip-unneeded $dstFile
    if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed on $($copyMap[$srcName])" }
}

Set-Content -Path $stampPath -Value $expectedStamp -Encoding ASCII -NoNewline
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir

$totBytes = ($requiredFiles | ForEach-Object { (Get-Item (Join-Path $jniDir $_)).Length } | Measure-Object -Sum).Sum
$totMb = [math]::Round($totBytes / 1MB, 2)
Write-Host "[OK] Staged & stripped $($requiredFiles.Count) arm64-v8a binaries into app/src/main/jniLibs/arm64-v8a/ ($totMb MB uncompressed)." -ForegroundColor Green
