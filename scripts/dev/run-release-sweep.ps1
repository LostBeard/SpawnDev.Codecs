# The release sweep: every class on every lane, lanes overlapped where they do not fight (2026-12-15, TJ: the serial
# sweep took 8 h 40 min on NV1080: CUDA 28 + OpenCL 40 + Velocity 68 + CPU 155 + browser 227 min, one after another).
#
#   Phase A, at once:
#     GPU stream:  CudaCodecsTests, then OpenCLCodecsTests (normal priority: their host threads must not starve)
#     CPU stream:  VelocityCodecsTests, then CpuCodecsTests, ONE process at a time (each already uses every core; two CPU
#                  lanes together starved each other into timeouts on NV1080: Data, 2026-10-29 / ILGPU 5.4.75 gate).
#                  run-desktop-tests.ps1 starts its test processes at BelowNormal.
#     Browser:     WebGPU + WebGL classes (PlaywrightMultiTest) once the GPU stream is done, beside the CPU stream (no heavy
#                  GPU desktop lane next to WebGPU: device-removed risk).
#   Phase B, alone: WasmCodecsTests (its workers' spin barriers starve next to other CPU work: ILGPU runs Wasm alone too).
#   Phase C, alone: every browser test that failed in A or B once more (rerun-*.log, RERUN_* in status.log). The first result
#                  stays in its own log: a test that passes only alone was starved by the overlap (1.1.18: one of 1712), and
#                  that is for the release to say, not for this script to hide.
# The desktop lanes run a COPY of the console build: PlaywrightMultiTest rebuilds the console project while the CPU stream is
# still running it (1.1.18: "Build SpawnDev.Codecs.DemoConsole" failed on the locked output). The copy stays inside the
# repository (bin\sweep): the oracle tests look for scripts/ above the exe and SKIP when it is not there.
#
#   pwsh -NoProfile -File scripts\dev\run-release-sweep.ps1 <outdir>
# status.log gets a line per lane start / end; each lane's log and results go under <outdir>.
# -Pattern / -PmtGpuFilter / -PmtWasmFilter narrow a run (a smoke test of the schedule: -Pattern 'Vp9Packets_'
# -PmtGpuFilter 'WebGPUCodecsTests.Vp9Packets_' -PmtWasmFilter 'WasmCodecsTests.Vp9Packets_'); the defaults are the full sweep.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Pattern = '.',
    [string]$PmtGpuFilter = 'WebGPUCodecsTests.,WebGLCodecsTests.',
    [string]$PmtWasmFilter = 'WasmCodecsTests.')

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $repo
$Out = [IO.Path]::GetFullPath($Out)
New-Item -ItemType Directory -Force $Out | Out-Null
if (-not $env:CODECS_PILLOW_PYTHON) { $env:CODECS_PILLOW_PYTHON = Join-Path $repo '..\_oracle-venv\Scripts\python.exe' }
$env:SPAWNDEV_IMG_PYTHON = $env:CODECS_PILLOW_PYTHON
$status = Join-Path $Out 'status.log'
function Stamp([string]$what) { Add-Content -Path $status -Value "$what $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" }

function Start-Lanes([string[]]$classes, [string]$name) {
    # one pwsh per stream, its lanes one after another (a script file: quoting a -Command line through Start-Process
    # mangles the inner quotes)
    $lines = foreach ($c in $classes) {
        "Add-Content -Path '$status' -Value (`"$c start `" + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
        "& pwsh -NoProfile -File '$repo\scripts\dev\run-desktop-tests.ps1' -Class $c -Pattern '$Pattern' -Exe '$exe' -TimeoutSec 3600 -OutDir '$Out\out_$c' -Batch *> '$Out\$c.log'"
        "Add-Content -Path '$status' -Value (`"$c end `" + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
    }
    $script = Join-Path $Out "stream-$name.ps1"
    Set-Content -Path $script -Value $lines
    Start-Process pwsh -ArgumentList '-NoProfile', '-File', $script -NoNewWindow -PassThru
}

function Start-Pmt([string]$filter, [string]$trx, [string]$log) {
    # PMT_FILTER is read from the environment the child inherits; output to files (no event handlers: they would run on
    # thread-pool threads without a PowerShell runspace and kill this script)
    $env:PMT_FILTER = $filter
    $p = Start-Process dotnet -ArgumentList 'test', 'PlaywrightMultiTest\PlaywrightMultiTest.csproj', '--logger', "`"trx;LogFileName=$trx`"",
        '--results-directory', "`"$Out`"" -WorkingDirectory $repo -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $Out $log) -RedirectStandardError (Join-Path $Out ($log -replace '\.log$', '.err.log'))
    Remove-Item Env:PMT_FILTER
    return $p
}

Stamp 'START'
pwsh -NoProfile -File scripts\dev\build-console.ps1 *> (Join-Path $Out 'build.log')
if ($LASTEXITCODE -ne 0) { Stamp 'BUILD_FAILED'; exit 1 }
$built = Join-Path $repo 'SpawnDev.Codecs.DemoConsole\bin\Release\net10.0'
$copy = Join-Path $repo 'SpawnDev.Codecs.DemoConsole\bin\sweep'
if (Test-Path $copy) { Remove-Item $copy -Recurse -Force }
New-Item -ItemType Directory -Force $copy | Out-Null
Get-ChildItem $built -Exclude 'publish' | Copy-Item -Destination $copy -Recurse
$exe = Join-Path $copy 'SpawnDev.Codecs.DemoConsole.exe'
if (-not (Test-Path $exe)) { Stamp 'COPY_FAILED'; exit 1 }
Stamp 'BUILD_OK'

# the failed tests of a PlaywrightMultiTest run (its trx); a run that left no trx counts as failed
function Get-Failed([string]$trx) {
    $path = Join-Path $Out $trx
    if (-not (Test-Path $path)) { return @("NO_TRX $trx") }
    @(([xml](Get-Content $path -Raw)).TestRun.Results.UnitTestResult | Where-Object { $_.outcome -eq 'Failed' } | ForEach-Object { $_.testName })
}

# Phase A
$gpu = Start-Lanes @('CudaCodecsTests', 'OpenCLCodecsTests') 'gpu'
$cpu = Start-Lanes @('VelocityCodecsTests', 'CpuCodecsTests') 'cpu'
$gpu.WaitForExit()
Stamp 'PMT_GPU_START'
$browser = Start-Pmt $PmtGpuFilter 'release-sweep-gpu.trx' 'pmt-gpu.log'
$browser.WaitForExit()
Stamp 'PMT_GPU_END'
$cpu.WaitForExit()

# Phase B
Stamp 'PMT_WASM_START'
$wasm = Start-Pmt $PmtWasmFilter 'release-sweep-wasm.trx' 'pmt-wasm.log'
$wasm.WaitForExit()
Stamp 'PMT_WASM_END'

# Phase C
$failed = @(Get-Failed 'release-sweep-gpu.trx') + @(Get-Failed 'release-sweep-wasm.trx')
foreach ($t in $failed) { Stamp "FAILED $t" }
$rerun = @($failed | Where-Object { $_ -notlike 'Build *' -and $_ -notlike 'NO_TRX *' } | Select-Object -Unique)
# build rows come first in every run, so any one test repeats them
if ($rerun.Count -eq 0 -and @($failed | Where-Object { $_ -like 'Build *' }).Count -gt 0) { $rerun = @('WebGPUCodecsTests.Vp9Packets_') }
if ($rerun.Count -gt 0) {
    Stamp 'RERUN_START'
    (Start-Pmt ($rerun -join ',') 'release-sweep-rerun.trx' 'rerun-pmt.log').WaitForExit()
    $again = @(Get-Failed 'release-sweep-rerun.trx')
    foreach ($t in $again) { Stamp "RERUN_FAILED $t" }
    Stamp "RERUN_END $($rerun.Count) rerun alone, $($again.Count) failed again"
}
Remove-Item $copy -Recurse -Force -ErrorAction SilentlyContinue
Stamp 'SWEEP_DONE'
