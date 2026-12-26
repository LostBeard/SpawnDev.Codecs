@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set V=..\libvorbis-1.3.7
set O=..\libogg-1.3.5
cl /nologo /LD /O2 /fp:precise /W0 /D_CRT_SECURE_NO_WARNINGS /FIprefix.h /I. /I%V%\lib /I%V%\include /I%O%\include driver.c mapping0_taps.c %O%\src\framing.c %O%\src\bitwise.c %V%\lib\mdct.c %V%\lib\smallft.c %V%\lib\block.c %V%\lib\envelope.c %V%\lib\window.c %V%\lib\lsp.c %V%\lib\lpc.c %V%\lib\analysis.c %V%\lib\synthesis.c %V%\lib\psy.c %V%\lib\info.c %V%\lib\floor1.c %V%\lib\floor0.c %V%\lib\res0.c %V%\lib\registry.c %V%\lib\codebook.c %V%\lib\sharedbook.c %V%\lib\lookup.c %V%\lib\bitrate.c %V%\lib\vorbisenc.c /Fe:vorbisref.dll /Fo.\obj\ /link /NOLOGO
