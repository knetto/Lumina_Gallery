<#
.SYNOPSIS
    Populates app/src/main/flagship_assets/ with the heavyweight on-device AI models for GitHub Releases APKs (up to 2 GB).
#>
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$destDir = Join-Path $repoRoot 'app\src\main\flagship_assets'
$cacheDir = Join-Path $repoRoot 'build\eval\models'
New-Item -ItemType Directory -Force -Path $destDir | Out-Null

$models = @(
    @{
        Name = 'face_detection_scrfd_10g.onnx'
        Cache = Join-Path $cacheDir 'det_10g.onnx'
        Url = 'https://huggingface.co/yolkailtd/face-swap-models/resolve/main/insightface/models/buffalo_l/det_10g.onnx'
        MinBytes = 15000000
    },
    @{
        Name = 'glintr100.onnx'
        Cache = Join-Path $cacheDir 'glintr100.onnx'
        Url = 'https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx'
        MinBytes = 240000000
    },
    @{
        Name = 'depth_anything_v2_vits_int8.onnx'
        Cache = Join-Path $cacheDir 'depth_anything_v2_vits_int8.onnx'
        Url = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_int8.onnx'
        MinBytes = 24000000
    },
    @{
        Name = 'yolo11m-seg-int8.tflite'
        Cache = Join-Path $cacheDir 'yolo11m-seg-int8.tflite'
        Url = 'https://huggingface.co/EdgeFirst/yolo11-seg/resolve/main/tflite/yolo11m-seg-int8.tflite'
        MinBytes = 20000000
    },
    @{
        Name = 'pet_embedder_dinov2_small_int8.onnx'
        Cache = Join-Path $cacheDir 'dinov2_small_int8.onnx'
        Url = 'https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_int8.onnx'
        MinBytes = 20000000
    },
    @{
        Name = 'mobileclip_s0_vision.onnx'
        Cache = Join-Path $cacheDir 'mobileclip_s0\vision_model.onnx'
        Url = 'https://huggingface.co/Xenova/mobileclip_s0/resolve/main/onnx/vision_model.onnx'
        MinBytes = 40000000
    },
    @{
        Name = 'mobileclip_s0_text_int8.onnx'
        Cache = Join-Path $cacheDir 'mobileclip_s0\text_model_int8.onnx'
        Url = 'https://huggingface.co/Xenova/mobileclip_s0/resolve/main/onnx/text_model_int8.onnx'
        MinBytes = 38000000
    }
)

# Remove superseded flagship assets (e.g. w600k_r50.onnx) so stale models never bloat the APK
$activeNames = $models | ForEach-Object { $_.Name }
Get-ChildItem -Path $destDir -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin $activeNames } | ForEach-Object {
    Write-Host "  [PRUNE] Removing superseded flagship asset: $($_.Name)" -ForegroundColor Yellow
    Remove-Item -Force $_.FullName
}

foreach ($m in $models) {
    $dst = Join-Path $destDir $m.Name
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $m.MinBytes)) {
        $mb = [math]::Round((Get-Item $dst).Length / 1MB, 1)
        Write-Host "  [OK] $($m.Name) ($mb MB)" -ForegroundColor Green
        continue
    }
    if ((Test-Path $m.Cache) -and ((Get-Item $m.Cache).Length -ge $m.MinBytes)) {
        Write-Host "  [COPY] $($m.Name) from local cache..." -ForegroundColor Cyan
        Copy-Item -Force $m.Cache $dst
        continue
    }
    Write-Host "  [DOWNLOAD] $($m.Name)..." -ForegroundColor Cyan
    $tmp = "$dst.tmp"
    Invoke-WebRequest -Uri $m.Url -OutFile $tmp -UseBasicParsing
    if ((Get-Item $tmp).Length -lt $m.MinBytes) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
        throw "Downloaded $($m.Name) looks truncated"
    }
    Move-Item -Force $tmp $dst
    $mb = [math]::Round((Get-Item $dst).Length / 1MB, 1)
    Write-Host "  [OK] $($m.Name) ($mb MB)" -ForegroundColor Green
}
Write-Host 'All flagship AI models ready in app/src/main/flagship_assets/.' -ForegroundColor Green
