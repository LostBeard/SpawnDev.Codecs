@echo off
@REM The release sweep: every class on every lane, lanes overlapped where they do not fight (run-release-sweep.ps1 has the
@REM schedule: the GPU lanes beside the CPU lanes, the WebGPU / WebGL classes after the GPU lanes, Wasm alone at the end).
@REM   scripts\dev\run-release-sweep.cmd <outdir>
@REM Holds the GPU, the CPU and the Codecs PMT ports for hours: mark the board and tell the crew first. Launch it outside
@REM the agent shell (WMI Win32_Process Create, hidden window) so it outlives the session's job object. The command line
@REM needs the extra outer quotes (cmd /c strips the first and last quote of the line when it holds more than two):
@REM   cmd.exe /c ""<repo>\scripts\dev\run-release-sweep.cmd" "<outdir>""
@REM Serial (until 2026-12-15): 8 h 40 min on NV1080 (1.1.16), 3 h 37 min here on 2026-11-17.
@REM The oracle tests need Pillow 13 / libwebp 1.6.0: CODECS_PILLOW_PYTHON defaults to _oracle-venv in the folder that
@REM holds this repo (a venv outside every session scratchpad: py -3.13 -m venv + pip install pillow==13.0.0 numpy soundfile psd-tools).
setlocal
if "%~1" == "" ( echo usage: run-release-sweep.cmd ^<outdir^> & exit /b 2 )
pwsh -NoProfile -File "%~dp0run-release-sweep.ps1" "%~f1"
exit /b %errorlevel%
