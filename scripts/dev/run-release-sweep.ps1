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
        "& pwsh -NoProfile -File '$repo\scripts\dev\run-desktop-tests.ps1' -Class $c -Pattern '$Pattern' -TimeoutSec 3600 -OutDir '$Out\out_$c' -Batch *> '$Out\$c.log'"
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
Stamp 'BUILD_OK'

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
Stamp 'SWEEP_DONE'
