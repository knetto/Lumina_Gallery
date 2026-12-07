<#
.SYNOPSIS
    Compares baseline vs after JSONL recognition runs, produces a markdown diff report,
    and saves cropped thumbnails of every added/removed face or pet for visual verification.
#>
param(
    [Parameter(Mandatory = $true)][string]$BaselineJsonl,
    [Parameter(Mandatory = $true)][string]$AfterJsonl,
    [Parameter(Mandatory = $true)][string]$FixtureDir,
    [Parameter(Mandatory = $true)][string]$OutReportMd,
    [string]$ThumbDir = ''
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function Load-JsonlMap([string]$Path) {
    $map = @{}
    foreach ($line in (Get-Content $Path -Encoding UTF8)) {
        if (-not $line.Trim()) { continue }
        $obj = $line | ConvertFrom-Json
        $map[$obj.file] = $obj
    }
    return $map
}

function Box-IoU($a, $b) {
    $ax0 = [double]$a[0]; $ay0 = [double]$a[1]; $ax1 = [double]$a[2]; $ay1 = [double]$a[3]
    $bx0 = [double]$b[0]; $by0 = [double]$b[1]; $bx1 = [double]$b[2]; $by1 = [double]$b[3]
    $iw = [math]::Max(0.0, [math]::Min($ax1, $bx1) - [math]::Max($ax0, $bx0))
    $ih = [math]::Max(0.0, [math]::Min($ay1, $by1) - [math]::Max($ay0, $by0))
    $inter = $iw * $ih
    $areaA = [math]::Max(0.0, ($ax1 - $ax0) * ($ay1 - $ay0))
    $areaB = [math]::Max(0.0, ($bx1 - $bx0) * ($by1 - $by0))
    $union = $areaA + $areaB - $inter
    if ($union -le 1e-6) { return 0.0 }
    return $inter / $union
}

function Save-SubjectThumb([string]$PhotoPath, $Box, [string]$OutPath) {
    if (-not (Test-Path $PhotoPath)) { return $false }
    $img = [System.Drawing.Image]::FromFile($PhotoPath)
    try {
        # Apply EXIF orientation if present
        $orientProp = $img.PropertyItems | Where-Object { $_.Id -eq 274 } | Select-Object -First 1
        if ($orientProp) {
            switch ([BitConverter]::ToUInt16($orientProp.Value, 0)) {
                3 { $img.RotateFlip([System.Drawing.RotateFlipType]::Rotate180FlipNone) }
                6 { $img.RotateFlip([System.Drawing.RotateFlipType]::Rotate90FlipNone) }
                8 { $img.RotateFlip([System.Drawing.RotateFlipType]::Rotate270FlipNone) }
            }
        }
        $w = $img.Width; $h = $img.Height
        $bw = ($Box[2] - $Box[0]) * $w
        $bh = ($Box[3] - $Box[1]) * $h
        $pad = [math]::Max($bw, $bh) * 0.55
        $x0 = [int][math]::Max(0, [math]::Floor($Box[0] * $w - $pad))
        $y0 = [int][math]::Max(0, [math]::Floor($Box[1] * $h - $pad))
        $x1 = [int][math]::Min($w, [math]::Ceiling($Box[2] * $w + $pad))
        $y1 = [int][math]::Min($h, [math]::Ceiling($Box[3] * $h + $pad))
        $cw = [math]::Max(2, $x1 - $x0)
        $ch = [math]::Max(2, $y1 - $y0)
        $scale = [math]::Min(1.0, 220.0 / [math]::Max($cw, $ch))
        $dw = [math]::Max(32, [int][math]::Round($cw * $scale))
        $dh = [math]::Max(32, [int][math]::Round($ch * $scale))
        $bmp = New-Object System.Drawing.Bitmap($dw, $dh)
        try {
            $g = [System.Drawing.Graphics]::FromImage($bmp)
            try {
                $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                $g.DrawImage($img, (New-Object System.Drawing.Rectangle(0, 0, $dw, $dh)), (New-Object System.Drawing.Rectangle($x0, $y0, $cw, $ch)), [System.Drawing.GraphicsUnit]::Pixel)
                # Draw red box for exact detection location
                $rx = [int][math]::Round(($Box[0] * $w - $x0) * $scale)
                $ry = [int][math]::Round(($Box[1] * $h - $y0) * $scale)
                $rw = [int][math]::Round($bw * $scale)
                $rh = [int][math]::Round($bh * $scale)
                $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(220, 255, 64, 64), 2)
                try { $g.DrawRectangle($pen, $rx, $ry, $rw, $rh) } finally { $pen.Dispose() }
            } finally { $g.Dispose() }
            $bmp.Save($OutPath, [System.Drawing.Imaging.ImageFormat]::Jpeg)
        } finally { $bmp.Dispose() }
        return $true
    } finally { $img.Dispose() }
}

$baseMap = Load-JsonlMap $BaselineJsonl
$afterMap = Load-JsonlMap $AfterJsonl
$manifestPath = Join-Path $FixtureDir 'manifest.json'
$manifestByFile = @{}
if (Test-Path $manifestPath) {
    foreach ($m in (Get-Content $manifestPath -Raw | ConvertFrom-Json)) {
        $manifestByFile[$m.staged] = $m
    }
}
if ($ThumbDir) { New-Item -ItemType Directory -Force -Path $ThumbDir | Out-Null }

$allFiles = @($baseMap.Keys + $afterMap.Keys | Sort-Object -Unique)
$baseHumansTotal = 0; $afterHumansTotal = 0
$basePetsTotal = 0; $afterPetsTotal = 0
$bucketStats = @{}
$changes = @()
$thumbIdx = 0

foreach ($f in $allFiles) {
    $bRow = $baseMap[$f]; $aRow = $afterMap[$f]
    $bSubs = @(if ($bRow -and $bRow.subjects) { $bRow.subjects })
    $aSubs = @(if ($aRow -and $aRow.subjects) { $aRow.subjects })
    $bH = @($bSubs | Where-Object { -not $_.pet })
    $aH = @($aSubs | Where-Object { -not $_.pet })
    $bP = @($bSubs | Where-Object { $_.pet })
    $aP = @($aSubs | Where-Object { $_.pet })

    $baseHumansTotal += $bH.Count; $afterHumansTotal += $aH.Count
    $basePetsTotal += $bP.Count; $afterPetsTotal += $aP.Count

    $bucket = if ($manifestByFile.ContainsKey($f)) { $manifestByFile[$f].bucket } else { 'other' }
    if (-not $bucketStats.ContainsKey($bucket)) {
        $bucketStats[$bucket] = @{ Photos = 0; BaseH = 0; AfterH = 0; BaseP = 0; AfterP = 0; RemovedH = 0; AddedH = 0; RemovedP = 0; AddedP = 0 }
    }
    $bs = $bucketStats[$bucket]
    $bs.Photos++; $bs.BaseH += $bH.Count; $bs.AfterH += $aH.Count; $bs.BaseP += $bP.Count; $bs.AfterP += $aP.Count

    $photoPath = Join-Path $FixtureDir $f
    # Match baseline vs after subjects by IoU + pet flag
    $matchedAfter = New-Object 'System.Collections.Generic.HashSet[int]'
    $removed = @()
    foreach ($sub in $bSubs) {
        $foundIdx = -1; $bestIou = 0.0
        for ($j = 0; $j -lt $aSubs.Count; $j++) {
            if ($matchedAfter.Contains($j)) { continue }
            if ([bool]$aSubs[$j].pet -ne [bool]$sub.pet) { continue }
            $iou = Box-IoU $sub.box $aSubs[$j].box
            if ($iou -ge 0.35 -and $iou -gt $bestIou) { $bestIou = $iou; $foundIdx = $j }
        }
        if ($foundIdx -ge 0) {
            [void]$matchedAfter.Add($foundIdx)
        } else {
            $removed += $sub
            if ($sub.pet) { $bs.RemovedP++ } else { $bs.RemovedH++ }
        }
    }
    $added = @()
    for ($j = 0; $j -lt $aSubs.Count; $j++) {
        if (-not $matchedAfter.Contains($j)) {
            $added += $aSubs[$j]
            if ($aSubs[$j].pet) { $bs.AddedP++ } else { $bs.AddedH++ }
        }
    }

    if ($removed.Count -gt 0 -or $added.Count -gt 0) {
        $thumbPaths = @()
        foreach ($r in $removed) {
            $tp = ''
            if ($ThumbDir) {
                $tp = Join-Path $ThumbDir ("diff_{0:D3}_removed_{1}.jpg" -f $thumbIdx, $(if ($r.pet) { 'pet' } else { 'face' }))
                [void](Save-SubjectThumb $photoPath $r.box $tp)
                $thumbIdx++
            }
            $thumbPaths += [pscustomobject]@{ Change = 'REMOVED'; Kind = $r.kind; Pet = [bool]$r.pet; Box = ($r.box | ForEach-Object { [math]::Round($_, 2) }) -join ','; Thumb = $tp }
        }
        foreach ($a in $added) {
            $tp = ''
            if ($ThumbDir) {
                $tp = Join-Path $ThumbDir ("diff_{0:D3}_added_{1}.jpg" -f $thumbIdx, $(if ($a.pet) { 'pet' } else { 'face' }))
                [void](Save-SubjectThumb $photoPath $a.box $tp)
                $thumbIdx++
            }
            $thumbPaths += [pscustomobject]@{ Change = 'ADDED'; Kind = $a.kind; Pet = [bool]$a.pet; Box = ($a.box | ForEach-Object { [math]::Round($_, 2) }) -join ','; Thumb = $tp }
        }
        $changes += [pscustomobject]@{
            File = $f
            Bucket = $bucket
            Source = if ($manifestByFile.ContainsKey($f)) { $manifestByFile[$f].source } else { $photoPath }
            BaseH = $bH.Count; AfterH = $aH.Count
            BaseP = $bP.Count; AfterP = $aP.Count
            Items = $thumbPaths
        }
    }
}

$md = New-Object System.Text.StringBuilder
[void]$md.AppendLine("# Big Before/After Recognition Diff Report")
[void]$md.AppendLine("")
[void]$md.AppendLine("- **Photos tested:** $($allFiles.Count)")
[void]$md.AppendLine("- **Human faces:** $baseHumansTotal -> $afterHumansTotal (delta $($afterHumansTotal - $baseHumansTotal))")
[void]$md.AppendLine("- **Pets:** $basePetsTotal -> $afterPetsTotal (delta $($afterPetsTotal - $basePetsTotal))")
[void]$md.AppendLine("- **Photos with any change:** $($changes.Count) / $($allFiles.Count)")
[void]$md.AppendLine("")
[void]$md.AppendLine("## Breakdown by Folder Bucket")
[void]$md.AppendLine("")
[void]$md.AppendLine("| Bucket | Photos | Humans (Before -> After) | Pets (Before -> After) | Removed | Added |")
[void]$md.AppendLine("|---|---:|---:|---:|---:|---:|")
foreach ($k in ($bucketStats.Keys | Sort-Object)) {
    $bs = $bucketStats[$k]
    [void]$md.AppendLine("| $k | $($bs.Photos) | $($bs.BaseH) -> $($bs.AfterH) | $($bs.BaseP) -> $($bs.AfterP) | $($bs.RemovedH)H / $($bs.RemovedP)P | $($bs.AddedH)H / $($bs.AddedP)P |")
}
[void]$md.AppendLine("")
[void]$md.AppendLine("## Every Changed Detection ($($changes.Count) photos)")
[void]$md.AppendLine("")
if ($changes.Count -eq 0) {
    [void]$md.AppendLine("No detections changed.")
} else {
    foreach ($c in $changes) {
        [void]$md.AppendLine("### ``$($c.File)`` ($($c.Bucket)) - Humans $($c.BaseH)->$($c.AfterH), Pets $($c.BaseP)->$($c.AfterP)")
        foreach ($it in $c.Items) {
            [void]$md.AppendLine("- **$($it.Change)** ``$($it.Kind)`` box ``[$($it.Box)]``")
            if ($it.Thumb -and (Test-Path $it.Thumb)) {
                $norm = $it.Thumb.Replace('\', '/')
                [void]$md.AppendLine("  ![$($it.Change) $($it.Kind) in $($c.File)]($norm)")
            }
        }
        [void]$md.AppendLine("")
    }
}

[System.IO.File]::WriteAllText($OutReportMd, $md.ToString(), (New-Object System.Text.UTF8Encoding($false)))
Write-Host ("==> Wrote diff report to {0} ({1} changed photos, {2} thumbnails)" -f $OutReportMd, $changes.Count, $thumbIdx) -ForegroundColor Green
