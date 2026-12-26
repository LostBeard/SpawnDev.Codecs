@echo off
rem bcref.dll from bcref.cpp and the reference's sources: build.bat <bc7enc_rdo> <output folder>
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~2" || exit /b 1
py -3 -I "%~dp0bc7e_to_cpp.py" "%~1\bc7e.ispc" bc7e.cpp || (popd & exit /b 1)
cl /nologo /O2 /MT /EHsc /std:c++17 /LD /w /I "%~1" /I . "%~dp0bcref.cpp" "%~1\bc7enc.cpp" "%~1\ert.cpp" "%~1\utils.cpp" "%~1\lodepng.cpp" "%~1\bc7decomp.cpp" "%~1\bc7decomp_ref.cpp" "%~1\rgbcx.cpp" /Fe:bcref.dll || (popd & exit /b 1)
popd
