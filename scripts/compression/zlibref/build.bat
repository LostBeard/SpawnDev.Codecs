@echo off
rem zlibref.dll from zlibref.c and zlib's sources: build.bat <zlib-1.3.1 folder> <output folder>
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~2" || exit /b 1
cl /nologo /O2 /LD /MT /I "%~1" "%~dp0zlibref.c" "%~1\adler32.c" "%~1\crc32.c" "%~1\deflate.c" "%~1\trees.c" "%~1\zutil.c" /Fe:zlibref.dll || (popd & exit /b 1)
popd
