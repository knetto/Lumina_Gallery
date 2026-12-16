<#
.SYNOPSIS
    Cross-compiles llama.cpp b13335 for Android arm64-v8a with Universal Vulkan GPU support
    (libggml-vulkan.so) + all CPU backend variants, 16 KB page-aligned for Android 15/16/17.
#>
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$srcDir = Join-Path $repoRoot 'build\tmp\llama.cpp-src'
$buildDir = Join-Path $repoRoot 'build\tmp\llama-vulkan-build'
$installDir = Join-Path $repoRoot 'build\tmp\llama-vulkan-install'
$jniDir = Join-Path $repoRoot 'app\src\main\jniLibs\arm64-v8a'

$ndkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk\ndk\28.2.13676358'
if (-not (Test-Path $ndkRoot)) {
    throw "NDK 28.2.13676358 not found at $ndkRoot"
}
$toolchain = Join-Path $ndkRoot 'build\cmake\android.toolchain.cmake'
$llvmStrip = Join-Path $ndkRoot 'toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe'
$llvmReadelf = Join-Path $ndkRoot 'toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-readelf.exe'
$glslc = Join-Path $ndkRoot 'shader-tools\windows-x86_64\glslc.exe'
$ndkSysroot = Join-Path $ndkRoot 'toolchains\llvm\prebuilt\windows-x86_64\sysroot'
$ndkVkInc = Join-Path $ndkSysroot 'usr\include'
$vulkanInclude = Join-Path $repoRoot 'build\tmp\vulkan-android-include'
$vulkanLib = Join-Path $ndkSysroot 'usr\lib\aarch64-linux-android\28\libvulkan.so'

if (-not (Test-Path (Join-Path $vulkanInclude 'vulkan\vulkan.hpp'))) {
    $vkHppSrc = Join-Path $repoRoot 'build\tmp\Vulkan-Hpp-src'
    if (-not (Test-Path $vkHppSrc)) {
        git clone --depth 1 --branch v1.3.275 https://github.com/KhronosGroup/Vulkan-Hpp.git $vkHppSrc
        if ($LASTEXITCODE -ne 0) { throw "Failed to clone Vulkan-Hpp v1.3.275" }
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $vulkanInclude 'vulkan') | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $vulkanInclude 'vk_video') | Out-Null
    Copy-Item -Force (Join-Path $ndkVkInc 'vulkan\*') (Join-Path $vulkanInclude 'vulkan')
    Copy-Item -Force (Join-Path $vkHppSrc 'vulkan\*.hpp') (Join-Path $vulkanInclude 'vulkan')
    Copy-Item -Force (Join-Path $ndkVkInc 'vk_video\*') (Join-Path $vulkanInclude 'vk_video') -ErrorAction SilentlyContinue
}

$vsBase = 'C:\Program Files\Microsoft Visual Studio\2022\Community'
$cmake = Join-Path $vsBase 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja = Join-Path $vsBase 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$vcvars = Join-Path $vsBase 'VC\Auxiliary\Build\vcvars64.bat'

foreach ($req in @($srcDir, $toolchain, $llvmStrip, $llvmReadelf, $glslc, $vulkanInclude, $vulkanLib, $cmake, $ninja, $vcvars)) {
    if (-not (Test-Path $req)) { throw "Required path missing: $req" }
}

if (Test-Path $installDir) { Remove-Item -Recurse -Force $installDir }
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
New-Item -ItemType Directory -Force -Path $installDir | Out-Null
New-Item -ItemType Directory -Force -Path $jniDir | Out-Null

# Normalize slashes for CMake
$cSrc = $srcDir -replace '\\', '/'
$cBld = $buildDir -replace '\\', '/'
$cIns = $installDir -replace '\\', '/'
$cTc = $toolchain -replace '\\', '/'
$cNinja = $ninja -replace '\\', '/'
$cGlslc = $glslc -replace '\\', '/'
$cVkInc = $vulkanInclude -replace '\\', '/'
$cVkLib = $vulkanLib -replace '\\', '/'

$cmdScript = @"
call "$vcvars" || exit /b 1
set PATH=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
"$cmake" -S "$cSrc" -B "$cBld" -G Ninja ^
  -DCMAKE_MAKE_PROGRAM="$cNinja" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE="$cTc" ^
  -DANDROID_ABI=arm64-v8a ^
  -DANDROID_PLATFORM=android-28 ^
  -DCMAKE_INSTALL_PREFIX="$cIns" ^
  -DCMAKE_INSTALL_RPATH=`$ORIGIN ^
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON ^
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384" ^
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,max-page-size=16384" ^
  -DBUILD_SHARED_LIBS=ON ^
  -DGGML_BACKEND_DL=ON ^
  -DGGML_NATIVE=OFF ^
  -DGGML_CPU_ALL_VARIANTS=ON ^
  -DGGML_VULKAN=ON ^
  -DGGML_OPENMP=OFF ^
  -DGGML_LLAMAFILE=OFF ^
  -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_TOOLS=ON ^
  -DLLAMA_OPENSSL=OFF ^
  -DVulkan_GLSLC_EXECUTABLE="$cGlslc" ^
  -DVulkan_INCLUDE_DIR="$cVkInc" ^
  -DVulkan_LIBRARY="$cVkLib" || exit /b 1
"$cmake" --build "$cBld" -j %NUMBER_OF_PROCESSORS% || exit /b 1
"$cmake" --install "$cBld" || exit /b 1
"@

$batPath = Join-Path $buildDir 'run_build.cmd'
Set-Content -Path $batPath -Value $cmdScript -Encoding ASCII
Write-Host "==> Configuring & building llama.cpp b13335 (arm64-v8a + Vulkan, c++_static)..." -ForegroundColor Cyan
& cmd.exe /c $batPath
if ($LASTEXITCODE -ne 0) { throw "CMake/Ninja Vulkan build failed ($LASTEXITCODE)" }

$installBin = Join-Path $installDir 'bin'
$installLib = Join-Path $installDir 'lib'
$serverSrc = Join-Path $installBin 'llama-server'
if (-not (Test-Path $serverSrc)) { throw "Missing built llama-server at $serverSrc" }

$soFiles = @()
if (Test-Path $installBin) { $soFiles += Get-ChildItem -Path $installBin -File -Filter '*.so' }
if (Test-Path $installLib) { $soFiles += Get-ChildItem -Path $installLib -File -Filter '*.so' }
if (-not ($soFiles | Where-Object { $_.Name -eq 'libggml-vulkan.so' })) {
    $fallbackVk = Get-ChildItem -Path $buildDir -Recurse -File -Filter 'libggml-vulkan.so' | Select-Object -First 1
    if ($fallbackVk) { $soFiles += $fallbackVk } else { throw "libggml-vulkan.so was not built!" }
}

$backupDir = Join-Path $repoRoot 'build\tmp\jniLibs-b13304-backup'
if (-not (Test-Path $backupDir) -and (Test-Path $jniDir)) {
    $existingSo = Get-ChildItem -Path $jniDir -File -ErrorAction SilentlyContinue
    if ($existingSo.Count -gt 0) {
        New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
        Copy-Item -Force -Path (Join-Path $jniDir '*') -Destination $backupDir -ErrorAction SilentlyContinue
        Write-Host "==> Backed up previous jniLibs to $backupDir" -ForegroundColor DarkGray
    }
}

Write-Host "==> Cleaning stale llama/ggml/mtmd .so files and staging Vulkan binaries into $jniDir..." -ForegroundColor Cyan
Get-ChildItem -Path $jniDir -File -Filter '*.so' -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^(lib(llama|mtmd|ggml).*|libc\+\+_shared)\.so$' } |
    Remove-Item -Force -ErrorAction SilentlyContinue

Copy-Item -Force $serverSrc (Join-Path $jniDir 'libllama_server.so')
& $llvmStrip --strip-unneeded (Join-Path $jniDir 'libllama_server.so')
if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed on libllama_server.so" }

$staged = @('libllama_server.so')
foreach ($f in ($soFiles | Sort-Object Name -Unique)) {
    if ($f.Name -match '^(libllama(-server-impl|-common)?|libmtmd|libggml(-base|-cpu.*|-vulkan)?)\.so$') {
        $dst = Join-Path $jniDir $f.Name
        Copy-Item -Force $f.FullName $dst
        & $llvmStrip --strip-unneeded $dst
        if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed on $($f.Name)" }
        $staged += $f.Name
    }
}

Write-Host "==> Verifying 16 KB (0x4000) ELF LOAD alignment & zero libc++_shared.so..." -ForegroundColor Cyan
foreach ($name in ($staged | Sort-Object -Unique)) {
    $p = Join-Path $jniDir $name
    $ph = & $llvmReadelf -l -d $p
    $loads = $ph | Select-String -Pattern '^\s*LOAD\s+'
    $badAlign = $loads | Where-Object { $_.Line -notmatch '0x4000|0x10000' }
    $needed = ($ph | Select-String -Pattern '\(NEEDED\).*\[([^\]]+)\]' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    if ($needed -contains 'libc++_shared.so') {
        throw "$name unexpectedly depends on libc++_shared.so!"
    }
    $szMb = [math]::Round((Get-Item $p).Length / 1MB, 2)
    Write-Host ("  {0,-36} {1,6:N2} MB | align_ok={2} | needed=[{3}]" -f $name, $szMb, ($badAlign.Count -eq 0), ($needed -join ', '))
    if ($badAlign.Count -gt 0) {
        throw "$name is not 16 KB aligned: $badAlign"
    }
}

Set-Content -Path (Join-Path $jniDir '.llama-runtime-stamp') -Value 'b13335-vulkan-ndk28' -Encoding ASCII -NoNewline
Write-Host "==> Staged $($staged.Count) 16-KB-aligned binaries (including libggml-vulkan.so) successfully." -ForegroundColor Green
