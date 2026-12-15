# An optimistic bound for choosing between fixed first-pass labels and cached Qwen actions.
# Ground truth is used only here to grant an oracle perfect routing, never for app decisions.
param([string]$EvalDir = (Join-Path $PSScriptRoot '..\build\eval'))
$ErrorActionPreference = 'Stop'
$file = Join-Path $EvalDir 'vlm_bench\results_qwen35_2b_q40_f16mm_v1json_768.jsonl'
$answers = @{}
Get-Content $file | ConvertFrom-Json | ForEach-Object {
    if ($answers.ContainsKey($_.photo_id)) { throw "Duplicate photo $($_.photo_id)" }
    $answers[$_.photo_id] = $_
}
$costs = @()
$wrong = 0
$absent = 0
$fixed = 0
foreach ($split in 'dev','holdout','aux') {
    $rows = Get-Content (Join-Path $EvalDir "replay_before_$split.jsonl") | ConvertFrom-Json
    $floor = 0
    foreach ($photo in ($rows | Group-Object photo_id)) {
        $reply = $answers[$photo.Name]
        if (!$reply) { throw "Missing $($photo.Name)" }
        $byIndex = @{}
        if (!$reply.skipped) {
            foreach ($mark in $reply.num_to_face_idx.psobject.Properties) {
                $number = $mark.Name
                $byIndex[[int]$mark.Value] = $reply.probs.$number
            }
        }
        $gain = 0
        foreach ($face in $photo.Group) {
            if ($face.label -eq 'AMBIGUOUS' -or $face.pred_primary -eq ($face.label -ne 'BYSTANDER')) { continue }
            $wrong++
            $prob = $byIndex[[int]$face.face_idx]
            if ($null -eq $prob) { $absent++ }
            elseif (($face.pred_primary -and $prob -le .50) -or (!$face.pred_primary -and $prob -ge .70)) {
                $gain++
            } else { $floor++ }
        }
        if ($gain -gt 0) { $costs += [pscustomobject]@{ gain=$gain; ms=[double]$reply.wall_ms } }
    }
    $fixed += $floor
    Write-Output "$split errors even with perfect routing of answered faces = $floor"
}
Write-Output "First pass errors = $wrong, fixed errors = $fixed, missing answers on errors = $absent"
# Minimum cost for each achievable correction count, using each whole-photo inference once.
# Give every missing answer a free correct prediction and ignore every harmful change.
$best = @{ 0 = 0.0 }
foreach ($entry in $costs) {
    foreach ($n in @($best.Keys | Sort-Object -Descending)) {
        $next = $n + $entry.gain
        $ms = $best[$n] + $entry.ms
        if (!$best.ContainsKey($next) -or $best[$next] -gt $ms) { $best[$next] = $ms }
    }
}
foreach ($errors in 97,95) {
    $need = $wrong - $errors - $absent
    $min = ($best.Keys | Where-Object { $_ -ge $need } | ForEach-Object { $best[$_] } | Measure-Object -Minimum).Minimum
    Write-Output "At most $errors errors requires at least $need paid corrections and $min cached ms"
}
