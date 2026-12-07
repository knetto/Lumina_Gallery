<#
.SYNOPSIS
    Runs real photos through the REAL Lumina recognition pipeline on the local emulator and scores them.
.DESCRIPTION
    1. Builds the x86_64 debug APK + androidTest APK (unless -NoBuild) and installs both on the emulator.
    2. Ensures the flagship AI model pack (SigLIP 2, glintr100, SCRFD-10G, YOLO11m, EdgeSAM...) is present in
       the app's persistent noBackupFilesDir/models (pushed once from app/src/main/flagship_assets).
    3. Stages fixture photos, runs `RecognitionBenchmark` instrumentation, pulls JSONL results.
    4. Scores results against expectations.json (if present) and writes a summary.
    Emulator only — never touches a USB phone.
#>
param(
    [string]$FixtureDir = '',
    [Parameter(Mandatory = $true)][string]$Tag,
    [switch]$NoBuild,
    [switch]$SkipOutlines,
    [int]$BatchSize = 60,
    [string]$AppApkPath = '',
    [string]$TestApkPath = ''
)

$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $FixtureDir) { $FixtureDir = Join-Path $repo 'build\recognition-fixtures\user' }
$adb = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
$pkg = 'com.luminagallery.drive.debug'
$remoteRoot = 'cache/shared_media/recognition-benchmark'
$outDir = Join-Path $repo "build\recognition-results"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Get-EmulatorSerial {
    $lines = & $adb devices 2>$null | Select-String '^emulator-\d+\s+device'
    if ($lines) { return ($lines[0].ToString() -split '\s+')[0] }
    return $null
}

$serial = Get-EmulatorSerial
if (-not $serial) {
    Write-Host '==> Starting emulator (no build, no photo sync)' -ForegroundColor Cyan
    & (Join-Path $PSScriptRoot 'dev-emulator.ps1') -NoBuild -SkipPhotos -NoAudio | Out-Host
    $serial = Get-EmulatorSerial
    if (-not $serial) { throw 'Emulator is not online.' }
}
Write-Host "==> Using $serial" -ForegroundColor Cyan
if (-not $serial.StartsWith('emulator-')) { throw 'Refusing to run on a non-emulator device.' }

if (-not $NoBuild) {
    Write-Host '==> Building x86_64 debug + androidTest APKs' -ForegroundColor Cyan
    Push-Location $repo
    try {
        $env:JAVA_HOME = 'C:\Users\corne\.jdks\jdk-21.0.13.1+2'
        & .\gradlew.bat assembleDebug assembleDebugAndroidTest '-Plumina.debug.abi=x86_64' `
            '-Dorg.gradle.jvmargs=-Xmx2048m -Dfile.encoding=UTF-8' --no-daemon --max-workers=2 --console=plain
        if ($LASTEXITCODE -ne 0) { throw 'Gradle build failed.' }
    } finally { Pop-Location }
}

$appApk = if ($AppApkPath) { Get-Item $AppApkPath } else { Get-ChildItem (Join-Path $repo 'app\build\outputs\apk\debug') -Filter '*.apk' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 }
$testApk = if ($TestApkPath) { Get-Item $TestApkPath } else { Get-ChildItem (Join-Path $repo 'app\build\outputs\apk\androidTest\debug') -Filter '*.apk' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 }
if (-not $appApk -or -not $testApk) { throw 'Debug or androidTest APK not found.' }
Write-Host "==> Installing $($appApk.Name) + $($testApk.Name)" -ForegroundColor Cyan
& $adb -s $serial install -r -t -g $appApk.FullName | Out-Host
& $adb -s $serial install -r -t $testApk.FullName | Out-Host

# ---- Ensure flagship models in persistent storage (verified by exact SHA-256) -------------------
$flagshipDir = Join-Path $repo 'app\src\main\flagship_assets'
$remoteModelHashes = @{}
$shaLines = & $adb -s $serial shell "run-as $pkg sh -c 'mkdir -p no_backup/models && sha256sum no_backup/models/* 2>/dev/null || true'" 2>$null
foreach ($line in $shaLines) {
    if ($line -match '^([0-9a-fA-F]{64})\s+no_backup/models/(.+)$') {
        $remoteModelHashes[$matches[2].Trim()] = $matches[1].ToLowerInvariant()
    }
}
foreach ($m in (Get-ChildItem $flagshipDir -File)) {
    $localSha = (Get-FileHash -Path $m.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($remoteModelHashes[$m.Name] -eq $localSha) { continue }
    Write-Host ("==> Pushing flagship model {0} ({1:N0} MB, sha {2})" -f $m.Name, ($m.Length / 1MB), $localSha.Substring(0, 8)) -ForegroundColor Cyan
    & $adb -s $serial push $m.FullName "/data/local/tmp/$($m.Name)" | Out-Null
    & $adb -s $serial shell "chmod 644 /data/local/tmp/$($m.Name); run-as $pkg cp /data/local/tmp/$($m.Name) no_backup/models/$($m.Name); rm /data/local/tmp/$($m.Name)" | Out-Host
}

# ---- Stage fixtures ------------------------------------------------------------------------------
$photos = Get-ChildItem $FixtureDir -File -Include *.jpg, *.jpeg, *.png -Recurse | Sort-Object FullName
if ($photos.Count -eq 0) { throw "No fixture photos in $FixtureDir" }
& $adb -s $serial shell "run-as $pkg sh -c 'rm -rf $remoteRoot && mkdir -p $remoteRoot'" | Out-Null
& $adb -s $serial shell "rm -rf /data/local/tmp/rb_src /data/local/tmp/rb_stage.sh" | Out-Null
Write-Host "==> Staging $($photos.Count) photos" -ForegroundColor Cyan
& $adb -s $serial push $FixtureDir /data/local/tmp/rb_src 2>$null | Out-Null
$staged = @()
foreach ($p in $photos) {
    $rel = $p.FullName.Substring($FixtureDir.TrimEnd('\').Length + 1).Replace('\', '/')
    $flat = ($rel -replace '[^A-Za-z0-9._-]', '_')
    $staged += [pscustomobject]@{ Name = $flat; Source = $p.FullName; Rel = $rel }
}
$scriptLines = @('set -e', "mkdir -p '$remoteRoot'")
foreach ($s in $staged) {
    $escapedRel = $s.Rel.Replace("'", "'\\''")
    $scriptLines += "cp '/data/local/tmp/rb_src/$escapedRel' '$remoteRoot/$($s.Name)'"
}
$localStageScript = Join-Path $outDir 'rb_stage.sh'
[System.IO.File]::WriteAllText($localStageScript, ($scriptLines -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))
& $adb -s $serial push $localStageScript /data/local/tmp/rb_stage.sh 2>$null | Out-Null
& $adb -s $serial shell "chmod -R 755 /data/local/tmp/rb_src /data/local/tmp/rb_stage.sh" | Out-Null
& $adb -s $serial shell "run-as $pkg sh /data/local/tmp/rb_stage.sh" | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'Failed to stage fixtures into app cache.' }

# ---- Run in batches ------------------------------------------------------------------------------
$resultsFile = Join-Path $outDir "$Tag.jsonl"
if (Test-Path $resultsFile) { Remove-Item $resultsFile }
$sw = [System.Diagnostics.Stopwatch]::StartNew()
for ($i = 0; $i -lt $staged.Count; $i += $BatchSize) {
    $batch = $staged[$i..([math]::Min($i + $BatchSize - 1, $staged.Count - 1))]
    $names = if ($i -eq 0 -and $batch.Count -eq $staged.Count) { '*' } else { ($batch | ForEach-Object Name) -join ',' }
    $listFile = Join-Path $env:TEMP 'rb_fixtures.txt'
    Write-Host ("==> Running batch {0}/{1} ({2} photos, {3:N0}s elapsed)" -f ([int]($i / $BatchSize) + 1), [math]::Ceiling($staged.Count / $BatchSize), $batch.Count, $sw.Elapsed.TotalSeconds) -ForegroundColor Cyan
    $skip = if ($SkipOutlines) { '-e skipOutlines true' } else { '' }
    $out = & $adb -s $serial shell "am instrument -w -r -e fixtures '$names' $skip -e results batch.jsonl $pkg.test/com.luminagallery.drive.RecognitionBenchmark" | Out-String
    if ($out -notmatch 'INSTRUMENTATION_CODE: -1') { Write-Host $out; throw 'Instrumentation did not complete.' }
    $raw = & $adb -s $serial exec-out run-as $pkg cat "$remoteRoot/batch.jsonl"
    $raw | Add-Content -Encoding UTF8 $resultsFile
}
Write-Host ("==> Finished {0} photos in {1:N0}s -> {2}" -f $staged.Count, $sw.Elapsed.TotalSeconds, $resultsFile) -ForegroundColor Green

# map back flat names -> relative source paths
$map = @{}; foreach ($s in $staged) { $map[$s.Name] = $s.Rel }
$map | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $outDir "$Tag.names.json")

# ---- Score vs expectations -----------------------------------------------------------------------
$expFile = Join-Path $FixtureDir 'expectations.json'
if (Test-Path $expFile) {
    $exp = Get-Content $expFile -Raw | ConvertFrom-Json
    $rows = Get-Content $resultsFile | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json }
    $pass = 0; $fail = 0
    $report = foreach ($r in $rows) {
        $e = $exp.($map[$r.file])
        if (-not $e) { $e = $exp.($r.file) }
        if (-not $e) { continue }
        $humans = @($r.subjects | Where-Object { -not $_.pet })
        $pets = @($r.subjects | Where-Object { $_.pet })
        $dup = $false
        for ($a = 0; $a -lt $humans.Count; $a++) {
            for ($b = $a + 1; $b -lt $humans.Count; $b++) {
                $ba = $humans[$a].box; $bb = $humans[$b].box
                $iw = [math]::Max(0, [math]::Min($ba[2], $bb[2]) - [math]::Max($ba[0], $bb[0]))
                $ih = [math]::Max(0, [math]::Min($ba[3], $bb[3]) - [math]::Max($ba[1], $bb[1]))
                $inter = $iw * $ih
                $minArea = [math]::Min(($ba[2] - $ba[0]) * ($ba[3] - $ba[1]), ($bb[2] - $bb[0]) * ($bb[3] - $bb[1]))
                if ($minArea -gt 0 -and ($inter / $minArea) -ge 0.35) { $dup = $true }
            }
        }
        $ok = ($humans.Count -ge $e.humansMin) -and ($humans.Count -le $e.humansMax) -and ($pets.Count -le $e.petsMax) -and -not ($e.noDuplicates -and $dup) -and -not $r.error
        if ($ok) { $pass++ } else { $fail++ }
        [pscustomobject]@{
            Result = if ($ok) { 'PASS' } else { 'FAIL' }
            Photo  = $r.file
            Humans = "$($humans.Count) (expect $($e.humansMin)-$($e.humansMax))"
            Pets   = "$($pets.Count) (max $($e.petsMax))"
            Dup    = if ($dup) { 'YES' } else { '' }
            Note   = if ($r.error) { "ERROR $($r.error)" } else { $e.note }
        }
    }
    $report | Format-Table -AutoSize | Out-String -Width 220 | Write-Host
    Write-Host "==> $Tag score: $pass passed, $fail failed" -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Yellow' })
    $report | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $outDir "$Tag.score.json")
}
