<#
.SYNOPSIS
    Fast JVM unit test runner using the unified warm Gradle daemon and parallel JUnit forks.
.EXAMPLES
    .\tools\fast-test.ps1                                  # run all unit tests (incremental)
    .\tools\fast-test.ps1 -Rerun                           # force rerun all unit tests without recompiling
    .\tools\fast-test.ps1 -FullRebuild                     # force full clean recompile + all unit tests
    .\tools\fast-test.ps1 AiClusterAuditExporterTest       # targeted single test class
    .\tools\fast-test.ps1 CrowdAndForeground -StopDaemon   # run targeted tests and free daemon RAM
#>
param(
    [string]$Filter = '',
    [switch]$Rerun,
    [switch]$FullRebuild,
    [switch]$StopDaemon,
    [switch]$NoDaemon
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
$env:JAVA_HOME = 'C:\Users\corne\.jdks\jdk-21.0.13.1+2'

$gradleArgs = @(':app:testDebugUnitTest')
if ($Rerun) {
    $gradleArgs += '--rerun'
}
if ($Filter) {
    $gradleArgs += @('--tests', "*$Filter*")
}
if ($FullRebuild) {
    $gradleArgs += '--rerun-tasks'
}
if ($NoDaemon) {
    $gradleArgs += '--no-daemon'
}
$gradleArgs += '--console=plain'

$startTime = Get-Date
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
& .\gradlew.bat @gradleArgs
$exitCode = $LASTEXITCODE
$stopwatch.Stop()
$elapsed = [math]::Round($stopwatch.Elapsed.TotalSeconds, 1)

$resultsDir = Join-Path $repoRoot 'app\build\test-results\testDebugUnitTest'
$totalTests = 0
$totalFailures = 0
$totalErrors = 0
$totalSkipped = 0
if (Test-Path $resultsDir) {
    Get-ChildItem -Path $resultsDir -Filter 'TEST-*.xml' -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -ge $startTime.AddSeconds(-2) } |
        ForEach-Object {
            try {
                [xml]$xml = Get-Content -Path $_.FullName -Raw
                $suite = $xml.testsuite
                if ($suite) {
                    $totalTests += [int]$suite.tests
                    $totalFailures += [int]$suite.failures
                    $totalErrors += [int]$suite.errors
                    $totalSkipped += [int]$suite.skipped
                }
            } catch {
                # Ignore unreadable/partial XML
            }
        }
}

$summaryColor = if ($exitCode -eq 0 -and $totalFailures -eq 0 -and $totalErrors -eq 0) { 'Green' } else { 'Red' }
$statusLabel = if ($exitCode -eq 0) { 'PASS' } else { 'FAIL' }
Write-Host "==> [$statusLabel] $totalTests tests, $totalFailures failures, $totalErrors errors, $totalSkipped skipped in ${elapsed}s" -ForegroundColor $summaryColor

if ($StopDaemon) {
    Write-Host '==> Stopping Gradle daemon (-StopDaemon)...' -ForegroundColor Cyan
    & .\gradlew.bat --stop | Out-Null
}

if ($exitCode -ne 0) {
    exit $exitCode
}
