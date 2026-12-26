@echo off
rem webpref.dll from webpref.c and libwebp's Windows build: build.bat <libwebp-1.6.0-windows-x64> <output folder>
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cl /nologo /O2 /LD /MT /I "%~1\include" "%~dp0webpref.c" /Fe:"%~2\webpref.dll" /Fo:"%~2\webpref.obj" /link "%~1\lib\libwebp.lib" || exit /b 1
