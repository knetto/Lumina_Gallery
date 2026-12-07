<#
.SYNOPSIS
    Prepares real-image recognition regression fixtures for the emulator RecognitionBenchmark.
.DESCRIPTION
    - Crops the photo area out of phone screenshots (removes status bar, viewer chrome, thumbnail strip).
    - Copies + downsizes positive-control photos (real people) to <= 2048 px JPEGs.
    - Writes build/recognition-fixtures/<Set>/expectations.json describing what each photo MUST produce.
#>
param(
    [string]$Set = 'user',
    [string]$ScreenshotDir = "$env:USERPROFILE\.gemini\antigravity\brain\cc1b046a-cd12-4b71-887c-cd2c366d0d75\.user_uploaded",
    [string]$PositiveDir = "$env:USERPROFILE\Pictures\stage\Kinderen\Kinderen",
    [int]$PositiveCount = 10
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$repo = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $repo "build\recognition-fixtures\$Set"
if (Test-Path $outDir) { Remove-Item -Recurse -Force $outDir }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Save-Jpeg([System.Drawing.Bitmap]$bmp, [string]$path) {
    $codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object { $_.MimeType -eq 'image/jpeg' }
    $params = New-Object System.Drawing.Imaging.EncoderParameters 1
    $params.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter ([System.Drawing.Imaging.Encoder]::Quality, [long]95)
    $bmp.Save($path, $codec, $params)
}

function Crop-PhotoArea([string]$src, [string]$dst) {
    $img = [System.Drawing.Bitmap]::FromFile($src)
    try {
        $w = $img.Width; $h = $img.Height
        $isContent = New-Object bool[] $h
        for ($y = 0; $y -lt $h; $y++) {
            $bright = 0
            for ($x = 0; $x -lt $w; $x += 3) {
                $c = $img.GetPixel($x, $y)
                if ((0.299 * $c.R + 0.587 * $c.G + 0.114 * $c.B) -gt 22) { $bright++ }
            }
            $isContent[$y] = ($bright / [math]::Ceiling($w / 3)) -gt 0.30
        }
        # Longest contiguous content run between y=100 (below status/top bar) and y=h-140 (above bottom chrome)
        $bestStart = 0; $bestLen = 0; $curStart = -1
        for ($y = 100; $y -lt ($h - 140); $y++) {
            if ($isContent[$y]) {
                if ($curStart -lt 0) { $curStart = $y }
                $len = $y - $curStart + 1
                if ($len -gt $bestLen) { $bestLen = $len; $bestStart = $curStart }
            } else { $curStart = -1 }
        }
        if ($bestLen -lt 80) { throw "No photo area found in $src" }
        $rect = New-Object System.Drawing.Rectangle 0, $bestStart, $w, $bestLen
        $crop = $img.Clone($rect, $img.PixelFormat)
        # Upscale 2x (bicubic) so tiny faces stay above detector minimum sizes like the original photo would
        $up = New-Object System.Drawing.Bitmap ($w * 2), ($bestLen * 2)
        $g = [System.Drawing.Graphics]::FromImage($up)
        $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $g.DrawImage($crop, 0, 0, $up.Width, $up.Height)
        $g.Dispose(); $crop.Dispose()
        Save-Jpeg $up $dst
        $up.Dispose()
        Write-Host ("  cropped {0} -> {1} (y {2}..{3})" -f (Split-Path $src -Leaf), (Split-Path $dst -Leaf), $bestStart, ($bestStart + $bestLen))
    } finally { $img.Dispose() }
}

function Copy-Resized([string]$src, [string]$dst, [int]$maxDim = 2048) {
    $img = [System.Drawing.Bitmap]::FromFile($src)
    try {
        $scale = [math]::Min(1.0, $maxDim / [math]::Max($img.Width, $img.Height))
        $nw = [int]($img.Width * $scale); $nh = [int]($img.Height * $scale)
        $out = New-Object System.Drawing.Bitmap $nw, $nh
        $g = [System.Drawing.Graphics]::FromImage($out)
        $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $g.DrawImage($img, 0, 0, $nw, $nh)
        $g.Dispose()
        Save-Jpeg $out $dst
        $out.Dispose()
    } finally { $img.Dispose() }
}

$expect = [ordered]@{}

# --- Problem cases from the user's phone (negatives / dedup) -------------------------------------
$cases = @(
    @{ src = 'media_1796634880029_3db0c626.jpg'; name = 'neg-witcher-book-cover.jpg';   humansMax = 0; petsMax = 0; note = 'Painted illustration on a book cover' },
    @{ src = 'media_1796634880040_a1790bf9.jpg'; name = 'neg-swarovski-poster.jpg';     humansMax = 0; petsMax = 0; note = 'Model on a storefront poster' },
    @{ src = 'media_1796634880040_5d2ecd42.jpg'; name = 'neg-efteling-pig-statue.jpg';  humansMax = 0; petsMax = 0; note = 'Theme-park pig figure at night' },
    @{ src = 'media_1796634880048_7eb2924c.jpg'; name = 'mix-snow-cutouts-arjo.jpg';    humansMax = 1; petsMax = 0; note = 'Two cardboard cutouts + one real child (Arjo)' },
    @{ src = 'media_1796634880055_b64f1075.jpg'; name = 'neg-zoo-langur-monkeys.jpg';   humansMax = 0; petsMax = 0; note = 'Zoo monkeys must never become pets' },
    @{ src = 'media_1796634880059_6daa4adc.jpg'; name = 'dup-boys-magnifier.jpg';       humansMax = 2; petsMax = 0; noDuplicates = $true; note = 'Right boy must be ONE face (no double tag)' },
    @{ src = 'media_1796593756299_30172fdb.jpg'; name = 'neg-holstein-cows-a.jpg';      humansMax = 0; petsMax = 0; note = 'Cows must never become pets' },
    @{ src = 'media_1796593758764_3dac2d81.jpg'; name = 'neg-holstein-cows-b.jpg';      humansMax = 0; petsMax = 0; note = 'Cows must never become pets' }
)
Write-Host "==> Cropping $($cases.Count) phone screenshots"
foreach ($c in $cases) {
    Crop-PhotoArea (Join-Path $ScreenshotDir $c.src) (Join-Path $outDir $c.name)
    $expect[$c.name] = [ordered]@{
        humansMin = 0; humansMax = $c.humansMax; petsMax = $c.petsMax
        noDuplicates = [bool]$c.noDuplicates; note = $c.note
    }
}

# --- Positive controls: real people (must keep every clear face) ---------------------------------
if (Test-Path $PositiveDir) {
    $pos = Get-ChildItem $PositiveDir -File -Include *.jpg, *.jpeg -Recurse | Sort-Object Name | Select-Object -First $PositiveCount
    Write-Host "==> Copying $($pos.Count) real-person control photos"
    $i = 0
    foreach ($p in $pos) {
        $name = ('pos-real-person-{0:D2}.jpg' -f $i)
        Copy-Resized $p.FullName (Join-Path $outDir $name)
        $expect[$name] = [ordered]@{ humansMin = 1; humansMax = 99; petsMax = 0; noDuplicates = $true; note = "Real person control: $($p.Name)" }
        $i++
    }
}

$expect | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $outDir 'expectations.json')
Write-Host "==> Fixtures ready in $outDir ($($expect.Count) photos)" -ForegroundColor Green
