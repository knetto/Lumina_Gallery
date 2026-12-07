<#
.SYNOPSIS
    Stages a deterministic, stratified sample of unseen local photos from C:\Users\corne\Pictures
    (excluding Screenshots) for big before/after recognition diff testing.
#>
param(
    [string]$PicturesRoot = 'C:\Users\corne\Pictures',
    [string]$OutDir = '',
    [int]$TotalTarget = 80
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $repo 'build\recognition-fixtures\big' }
if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Stratified buckets: real portraits, real kids, real candid/Lightroom photography, mixed real, AND AI posters/art
$buckets = @(
    @{ Tag = 'kinderen';    Rel = 'stage\Kinderen';                            Quota = [int][math]::Round($TotalTarget * 0.19) }
    @{ Tag = 'linkedin';    Rel = 'stage\linkedin';                            Quota = [int][math]::Round($TotalTarget * 0.14) }
    @{ Tag = 'onedrive';    Rel = 'stage\OneDrive_1_25-03-2026';               Quota = [int][math]::Round($TotalTarget * 0.12) }
    @{ Tag = 'onedrive2';   Rel = 'stage\OneDrive_1_27-02-2026';               Quota = [int][math]::Round($TotalTarget * 0.08) }
    @{ Tag = 'lightroom';   Rel = 'jaar 1\lightroom';                          Quota = [int][math]::Round($TotalTarget * 0.15) }
    @{ Tag = 'aiposter';    Rel = 'jaar 1\ai poster';                          Quota = [int][math]::Round($TotalTarget * 0.16) }
    @{ Tag = 'tempproc';    Rel = 'jaar 1\TempProcessMap-20240322T115221Z-001'; Quota = [int][math]::Round($TotalTarget * 0.08) }
    @{ Tag = 'drivedl';     Rel = 'drive-download-20240910T112048Z-001';       Quota = [int][math]::Round($TotalTarget * 0.08) }
)

# Exclude files already used in build\recognition-fixtures\user controls
$userExpPath = Join-Path $repo 'build\recognition-fixtures\user\expectations.json'
$excludeNames = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
if (Test-Path $userExpPath) {
    $expText = Get-Content $userExpPath -Raw
    foreach ($m in [regex]::Matches($expText, 'Real person control: ([^"]+)')) {
        [void]$excludeNames.Add($m.Groups[1].Value.Trim())
    }
}

$manifest = @()
$idx = 0
foreach ($b in $buckets) {
    $dir = Join-Path $PicturesRoot $b.Rel
    if (-not (Test-Path $dir)) { continue }
    $files = Get-ChildItem $dir -Recurse -File -Include *.jpg, *.jpeg, *.png -ErrorAction SilentlyContinue |
        Where-Object {
            $_.FullName -notmatch '\\Screenshots\\' -and
            $_.Length -ge 15KB -and
            -not $excludeNames.Contains($_.Name)
        } |
        Sort-Object FullName
    if ($files.Count -eq 0) { continue }
    $take = [math]::Min($b.Quota, $files.Count)
    # Evenly spaced deterministic sampling across the folder
    $picked = for ($k = 0; $k -lt $take; $k++) {
        $pos = if ($take -eq 1) { 0 } else { [int][math]::Floor($k * ($files.Count - 1) / [double]($take - 1)) }
        $files[$pos]
    }
    foreach ($f in ($picked | Sort-Object FullName -Unique)) {
        $ext = $f.Extension.ToLowerInvariant()
        $destName = ('{0:D3}-{1}-{2}{3}' -f $idx, $b.Tag, ($f.BaseName -replace '[^A-Za-z0-9_-]', '_').Substring(0, [math]::Min(28, ($f.BaseName -replace '[^A-Za-z0-9_-]', '_').Length)), $ext)
        Copy-Item -Force $f.FullName (Join-Path $OutDir $destName)
        $manifest += [pscustomobject]@{
            staged = $destName
            bucket = $b.Tag
            folder = $b.Rel
            source = $f.FullName
        }
        $idx++
    }
}

$manifest | ConvertTo-Json -Depth 3 | Set-Content -Encoding UTF8 (Join-Path $OutDir 'manifest.json')
Write-Host ("==> Staged {0} unseen local photos into {1}" -f $manifest.Count, $OutDir) -ForegroundColor Green
$manifest | Group-Object bucket | Select-Object Name, Count | Format-Table -AutoSize
