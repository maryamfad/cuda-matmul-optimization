@echo off
rem ==========================================================================
rem Build script for cuda-matmul-optimization
rem Toolchain: CUDA 11.0 + MSVC toolset 14.29 (v142), target GPU sm_50.
rem Usage (from cmd or PowerShell, any directory): scripts\build.bat
rem ==========================================================================
setlocal

rem ---- Toolchain configuration (see docs/environment.md) -------------------
set "VS_ROOT=C:\Program Files\Microsoft Visual Studio\2022\Community"
set "MSVC_VER=14.29.30133"
set "CUDA_ARCH=sm_50"
set "BUILD_TMP=D:\cuda_tmp"

rem ---- Run from the project root (parent of this script's directory) ------
pushd "%~dp0.." || exit /b 1

rem vcvars64.bat breaks if PATH contains double quotes; strip them (this script only).
set "PATH=%PATH:"=%"

rem ---- Set up the MSVC 14.29 environment ----------------------------------
call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.29 >nul
if errorlevel 1 (
    echo [build] ERROR: vcvars64.bat failed.
    goto :fail
)

rem CUDA 11.0 only supports MSVC 19.2x; refuse to build with anything else.
cl 2>&1 | findstr /c:"Version 19.29" >nul
if errorlevel 1 (
    echo [build] ERROR: host compiler is not MSVC 19.29.
    goto :fail
)

rem ---- Keep nvcc temporary files off the system drive ---------------------
if not exist "%BUILD_TMP%" mkdir "%BUILD_TMP%"
set "TEMP=%BUILD_TMP%"
set "TMP=%BUILD_TMP%"

if not exist build mkdir build

set NVCC_FLAGS=-arch=%CUDA_ARCH% -Wno-deprecated-gpu-targets -lineinfo ^
 --use-local-env -ccbin "%VS_ROOT%\VC\Tools\MSVC\%MSVC_VER%\bin\Hostx64\x64" ^
 -I include

rem ---- Targets -------------------------------------------------------------
echo [build] env_test
nvcc %NVCC_FLAGS% tools\env_test.cu -o build\env_test.exe
if errorlevel 1 goto :fail

echo [build] matmul
nvcc %NVCC_FLAGS% src\main.cu src\kernels\naive.cu -o build\matmul.exe
if errorlevel 1 goto :fail

rem ---- Done ----------------------------------------------------------------
popd
echo [build] OK
exit /b 0

:fail
popd
echo [build] FAILED
exit /b 1