@echo off
rem gdeflateref.dll from gdeflateref.cpp and the reference's sources: build.bat <DirectStorage\GDeflate\GDeflate> <NVIDIA libdeflate> <output folder>
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~3" || exit /b 1
set L=%~2\lib
cl /nologo /O2 /MT /c /w /I "%~2" "%L%\adler32.c" "%L%\crc32.c" "%L%\deflate_compress.c" "%L%\deflate_decompress.c" "%L%\gdeflate_compress.c" "%L%\gdeflate_decompress.c" "%L%\utils.c" "%L%\x86\cpu_features.c" || (popd & exit /b 1)
cl /nologo /O2 /MT /EHsc /std:c++17 /LD /w /I "%~2" /I "%~1" "%~dp0gdeflateref.cpp" "%~1\GDeflateCompress.cpp" "%~1\GDeflateDecompress.cpp" adler32.obj crc32.obj deflate_compress.obj deflate_decompress.obj gdeflate_compress.obj gdeflate_decompress.obj utils.obj cpu_features.obj /Fe:gdeflateref.dll || (popd & exit /b 1)
popd
