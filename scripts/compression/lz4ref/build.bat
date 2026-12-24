@echo off
rem lz4ref.dll from lz4ref.c and LZ4's library: build.bat <lz4-1.10.0\lib folder> <output folder>
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~2" || exit /b 1
cl /nologo /O2 /LD /MT /I "%~1" "%~dp0lz4ref.c" "%~1\lz4.c" "%~1\lz4hc.c" "%~1\lz4frame.c" "%~1\xxhash.c" /Fe:lz4ref.dll || (popd & exit /b 1)
popd
