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
        Name = 'adaface_ir_101_fp16.onnx'
        Cache = Join-Path $cacheDir 'adaface_ir_101_fp16.onnx'
        Url = 'https://github.com/knetto/Lumina_Gallery/releases/download/ai-models-v2/adaface_ir_101_fp16.onnx'
        MinBytes = 120000000
    },
    @{
        Name = 'depth_anything_v2_vits_int8.onnx'
        Cache = Join-Path $cacheDir 'depth_anything_v2_vits_uint8.onnx'
        Url = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_uint8.onnx'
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
        Cache = Join-Path $cacheDir 'dinov2_small_uint8.onnx'
        Url = 'https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_uint8.onnx'
        MinBytes = 20000000
    },
    @{
        Name = 'pet_landmarks_rtmpose_m_ap10k_fp16.onnx'
        Cache = Join-Path $cacheDir 'pet_landmarks_rtmpose_m_ap10k_fp16.onnx'
        Url = 'https://github.com/knetto/Lumina_Gallery/releases/download/ai-models-v2/pet_landmarks_rtmpose_m_ap10k_fp16.onnx'
        MinBytes = 20000000
    },
    @{
        Name = 'pet_embedder_open_noodle_base_q4.onnx'
        Cache = Join-Path $cacheDir 'pet_embedder_open_noodle_base_q4.onnx'
        Url = 'https://github.com/knetto/Lumina_Gallery/releases/download/ai-models-v2/pet_embedder_open_noodle_base_q4.onnx'
        MinBytes = 55000000
    },
    @{
        Name = 'pet_embedder_megadescriptor_b_224_q4.onnx'
        Cache = Join-Path $cacheDir 'pet_embedder_megadescriptor_b_224_q4.onnx'
        Url = 'https://github.com/knetto/Lumina_Gallery/releases/download/ai-models-v2/pet_embedder_megadescriptor_b_224_q4.onnx'
        MinBytes = 55000000
    },
    @{
        Name = 'siglip2_base_256_vision_int8.onnx'
        Cache = Join-Path $cacheDir 'siglip2_base_256_vision_uint8.onnx'
        Url = 'https://huggingface.co/onnx-community/siglip2-base-patch16-256-ONNX/resolve/main/onnx/vision_model_uint8.onnx'
        MinBytes = 85000000
    },
    @{
        Name = 'siglip2_base_256_text_int8.onnx'
        Cache = Join-Path $cacheDir 'siglip2_base_256_text_int8.onnx'
        Url = 'https://huggingface.co/onnx-community/siglip2-base-patch16-256-ONNX/resolve/main/onnx/text_model_int8.onnx'
        MinBytes = 250000000
    },
    @{
        Name = 'siglip2_tokenizer.model'
        Cache = Join-Path $cacheDir 'siglip2_tokenizer.model'
        Url = 'https://huggingface.co/onnx-community/siglip2-base-patch16-256-ONNX/resolve/main/tokenizer.model'
        MinBytes = 3500000
    },
    @{
        Name = 'edge_sam_3x_encoder.onnx'
        Cache = Join-Path $cacheDir 'edge_sam_3x_encoder.onnx'
        Url = 'https://huggingface.co/chongzhou/EdgeSAM/resolve/main/edge_sam_3x_encoder.onnx'
        MinBytes = 20000000
    },
    @{
        Name = 'edge_sam_3x_decoder.onnx'
        Cache = Join-Path $cacheDir 'edge_sam_3x_decoder.onnx'
        Url = 'https://huggingface.co/chongzhou/EdgeSAM/resolve/main/edge_sam_3x_decoder.onnx'
        MinBytes = 14000000
    },
    @{
        Name = 'selfie_multiclass_256x256.tflite'
        Cache = Join-Path $cacheDir 'selfie_multiclass_256x256.tflite'
        Url = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite'
        MinBytes = 14000000
    },
    @{
        Name = 'rmbg_1_4_uint8.onnx'
        Cache = Join-Path $cacheDir 'rmbg_1_4_uint8.onnx'
        Url = 'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx'
        MinBytes = 40000000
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
