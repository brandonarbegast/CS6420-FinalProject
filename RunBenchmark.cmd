@echo off
setlocal
cd /d "%~dp0"

set "VCPKG_ROOT=C:\vcpkg"
set "TOOLCHAIN=%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake"
if not exist "%TOOLCHAIN%" (
    echo Could not find vcpkg at "%VCPKG_ROOT%".
    echo Set VCPKG_ROOT to the location of your existing vcpkg installation.
    goto failed
)

where py >nul 2>&1
if errorlevel 1 (
    python GetImages.py
) else (
    py -3 GetImages.py
)
if errorlevel 1 goto failed

cmake --fresh -S . -B build-benchmark -G "Visual Studio 18 2026" -A x64 "-DCMAKE_TOOLCHAIN_FILE=%TOOLCHAIN%"
if errorlevel 1 goto failed
cmake --build build-benchmark --config Release --parallel 4
if errorlevel 1 goto failed
ctest --test-dir build-benchmark -C Release --output-on-failure
if errorlevel 1 goto failed

set "BENCHMARK=build-benchmark\Release\prog1.exe"
"%BENCHMARK%" dataset --set 1
if errorlevel 1 goto failed
"%BENCHMARK%" dataset --set 2
if errorlevel 1 goto failed
"%BENCHMARK%" scaling --max-width 192 --ek-limit 2 > "results\solver-scaling.txt"
if errorlevel 1 goto failed

echo.
echo Visual reports are in results\set-1 and results\set-2.
echo Solver comparison is in results\solver-scaling.txt.
start "" "%CD%\results\set-1\index.html"
pause
exit /b 0

:failed
echo.
echo Setup or benchmark failed. See the error above.
pause
exit /b 1
