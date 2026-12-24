@echo off
rem build.bat <folder with libFLAC's sources, e.g. flac-1.5.0> <folder for flacref.dll>
rem Needs Visual Studio's C compiler (cl) on the PATH (vcvars64.bat).
set S=%~f1
set L=%S%\src\libFLAC
set D=%~dp0driver.c
if not exist "%~2" mkdir "%~2"
cd /d "%~2"
if not exist obj mkdir obj
cl /nologo /LD /O2 /fp:precise /W0 /DFLAC__NO_DLL /DFLAC__HAS_OGG=0 /DPACKAGE_VERSION=\"1.5.0\" /D_CRT_SECURE_NO_WARNINGS /DNDEBUG /I"%L%\include" /I"%S%\include" "%D%" "%L%\bitmath.c" "%L%\bitreader.c" "%L%\bitwriter.c" "%L%\cpu.c" "%L%\crc.c" "%L%\fixed.c" "%L%\fixed_intrin_sse2.c" "%L%\fixed_intrin_ssse3.c" "%L%\fixed_intrin_sse42.c" "%L%\fixed_intrin_avx2.c" "%L%\float.c" "%L%\format.c" "%L%\lpc.c" "%L%\lpc_intrin_sse2.c" "%L%\lpc_intrin_sse41.c" "%L%\lpc_intrin_avx2.c" "%L%\lpc_intrin_fma.c" "%L%\md5.c" "%L%\memory.c" "%L%\metadata_object.c" "%L%\stream_decoder.c" "%L%\stream_encoder.c" "%L%\stream_encoder_framing.c" "%L%\stream_encoder_intrin_sse2.c" "%L%\stream_encoder_intrin_ssse3.c" "%L%\stream_encoder_intrin_avx2.c" "%L%\window.c" /Fe:flacref.dll /Fo.\obj\ /link /NOLOGO
