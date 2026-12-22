<#
.SYNOPSIS
    Publishes Lumina Gallery's decoupled Flagship AI Model Pack to GitHub Releases (`ai-models-v2`)
    without overwriting `/releases/latest`.
.DESCRIPTION
    Stages all 11 flagship models via fetch-flagship-models.ps1, computes exact byte lengths and
    SHA-256 digests, writes ai-models-manifest.json, and uploads everything to the dedicated
    `ai-models-v2` release (`--latest=false`) so phones store the models ONCE permanently in
    `noBackupFilesDir/models/` across all future app updates.
#>
param(
    [string]$Tag = 'ai-models-v2',
    [switch]$ManifestOnly,
    [switch]$ForceUploadAll
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

Write-Host '==> Staging flagship AI models...' -ForegroundColor Cyan
& (Join-Path $PSScriptRoot 'fetch-flagship-models.ps1')

$optScript = Join-Path $PSScriptRoot 'optimize-flagship-onnx.py'
if (Test-Path $optScript) {
    $benchPy = Join-Path $repoRoot 'build\bench-python\python.exe'
    $pyExe = if (Test-Path $benchPy) { $benchPy } elseif (Get-Command python -ErrorAction SilentlyContinue) { 'python' } else { $null }
    if ($pyExe) {
        Write-Host '==> Applying lossless bit-exact ONNX graph optimizations (static Resize folding + FP32 PRelu)...' -ForegroundColor Cyan
        & $pyExe $optScript --models-dir (Join-Path $repoRoot 'app\src\main\flagship_assets')
        if ($LASTEXITCODE -ne 0) { throw "Lossless ONNX optimization failed (exit $LASTEXITCODE)" }
    } else {
        Write-Host '  [WARN] Python not found; skipping lossless ONNX graph optimization.' -ForegroundColor Yellow
    }
}

$modelsDir = Join-Path $repoRoot 'app\src\main\flagship_assets'
$displayNames = @{
    'siglip2_tokenizer.model'           = 'SigLIP 2 Tokenizer'
    'edge_sam_3x_decoder.onnx'          = 'EdgeSAM 3x Decoder'
    'selfie_multiclass_256x256.tflite'  = 'Selfie Multiclass Head Mask'
    'face_detection_scrfd_10g.onnx'     = 'SCRFD-10G Face Detector'
    'edge_sam_3x_encoder.onnx'          = 'EdgeSAM 3x Encoder'
    'yolo11m-seg-int8.tflite'           = 'YOLO11m-seg Object & Pet Masks'
    'depth_anything_v2_vits_int8.onnx'  = 'DepthAnything V2 Poster Guard'
    'rmbg_1_4_uint8.onnx'                        = 'BRIA RMBG-1.4 Studio Cutout'
    'pet_embedder_dinov2_small_int8.onnx'        = 'DINOv2-Small Body & Pet Re-ID'
    'pet_landmarks_rtmpose_m_ap10k_fp16.onnx'    = 'RTMPose-AP10K Pet Face Alignment (FP16)'
    'pet_embedder_open_noodle_base_q4.onnx'      = 'OpenNoodle-B Pet Re-ID (Q4)'
    'pet_embedder_megadescriptor_b_224_q4.onnx'  = 'MegaDescriptor-B Cat/Pet Re-ID (Q4)'
    'siglip2_base_256_vision_int8.onnx'          = 'SigLIP 2 Vision Search'
    'adaface_ir_101_fp16.onnx'                    = 'AdaFace IR101 Face Re-ID (FP16)'
    'siglip2_base_256_text_int8.onnx'            = 'SigLIP 2 Text Search'
}

$files = Get-ChildItem -Path $modelsDir -File | Sort-Object Length
if ($files.Count -lt 15) {
    throw "Expected 15 flagship model files in $modelsDir, found $($files.Count)"
}

$entries = @()
$totalBytes = [int64]0
foreach ($f in $files) {
    $sha = (Get-FileHash -Path $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $disp = if ($displayNames.ContainsKey($f.Name)) { $displayNames[$f.Name] } else { $f.Name }
    $totalBytes += $f.Length
    $entries += [ordered]@{
        fileName    = $f.Name
        displayName = $disp
        sizeBytes   = [int64]$f.Length
        sha256      = $sha
        downloadUrl = "https://github.com/knetto/Lumina_Gallery/releases/download/$Tag/$($f.Name)"
    }
    Write-Host ("  [HASH] {0,-36} {1,7:N1} MB  {2}" -f $f.Name, ($f.Length / 1MB), $sha.Substring(0, 12)) -ForegroundColor Gray
}

$stagingDir = Join-Path $repoRoot 'build\release-upload'
New-Item -ItemType Directory -Force -Path $stagingDir | Out-Null
$manifestPath = Join-Path $stagingDir 'ai-models-manifest.json'

$manifestObj = [ordered]@{
    tag         = $Tag
    generatedAt = (Get-Date).ToUniversalTime().ToString('o')
    totalBytes  = $totalBytes
    models      = $entries
}
$manifestObj | ConvertTo-Json -Depth 5 | Set-Content -Path $manifestPath -Encoding UTF8
Write-Host ("==> Generated manifest: {0} ({1} models, {2:N1} MB total)" -f $manifestPath, $entries.Count, ($totalBytes / 1MB)) -ForegroundColor Green

if ($ManifestOnly) {
    exit 0
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI ('gh') is not installed or not in PATH."
}

$notes = @"
Decoupled persistent Flagship On-Device AI Model Pack ($Tag) for Lumina Gallery v2.3.0+.

Models are downloaded once into persistent app storage and verified via exact SHA-256 checksums so app code updates only download tiny ~6-8 MB delta patches instead of re-downloading ~650 MB of unchanged AI weights.
"@
$notesFile = Join-Path $stagingDir 'ai-pack-notes.tmp.md'
Set-Content -Path $notesFile -Value $notes -Encoding UTF8

try {
    $exists = $true
    try {
        & gh release view $Tag --json tagName 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { $exists = $false }
    } catch {
        $exists = $false
    }

    if (-not $exists) {
        Write-Host "==> Creating GitHub Release '$Tag' (--latest=false so app /releases/latest stays intact)..." -ForegroundColor Cyan
        & gh release create $Tag --title "Lumina Gallery Flagship AI Model Pack ($Tag)" --notes-file $notesFile --latest=false
        if ($LASTEXITCODE -ne 0) { throw "Failed to create release '$Tag'" }
    } else {
        Write-Host "==> Release '$Tag' already exists; uploading/refreshing model assets..." -ForegroundColor Cyan
    }

    $existingSizes = @{}
    if ($exists -and -not $ForceUploadAll) {
        try {
            $relInfo = & gh release view $Tag --json assets | ConvertFrom-Json
            foreach ($a in $relInfo.assets) {
                $existingSizes[$a.name] = [int64]$a.size
            }
        } catch { }
    }

    # Upload manifest + each new/changed model individually so large uploads are resilient and fast
    Write-Host '  [UPLOAD] ai-models-manifest.json...' -ForegroundColor Cyan
    & gh release upload $Tag $manifestPath --clobber
    if ($LASTEXITCODE -ne 0) { throw "Failed to upload ai-models-manifest.json" }

    foreach ($f in $files) {
        $mb = [math]::Round($f.Length / 1MB, 1)
        if ($existingSizes.ContainsKey($f.Name) -and $existingSizes[$f.Name] -eq [int64]$f.Length) {
            Write-Host "  [SKIP]   $($f.Name) ($mb MB already on $Tag)" -ForegroundColor DarkGray
            continue
        }
        Write-Host "  [UPLOAD] $($f.Name) ($mb MB)..." -ForegroundColor Cyan
        & gh release upload $Tag $f.FullName --clobber
        if ($LASTEXITCODE -ne 0) { throw "Failed to upload $($f.Name)" }
    }

    Write-Host "==> Flagship AI Model Pack '$Tag' published successfully!" -ForegroundColor Green
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $notesFile
}
