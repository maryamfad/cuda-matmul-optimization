# Development Environment

All measurements in this project were taken on the system described below.
Results are specific to this hardware and should be interpreted in that context.

## Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce 940MX (laptop, Optimus) |
| Architecture | Maxwell (GM108) |
| Compute capability | 5.0 |
| Streaming multiprocessors | 3 (128 CUDA cores each, 384 total) |
| Core clock (max reported) | 1242 MHz |
| Memory | 2048 MiB DDR3, 64-bit bus, 900 MHz |
| L2 cache | 1024 KiB |
| Shared memory | 48 KiB per block, 64 KiB per SM |
| Registers | 65536 per block, 65536 per SM |
| Max threads | 1024 per block, 2048 per SM |
| Warp size | 32 |
| Driver mode | WDDM (kernel execution timeout enabled) |
| Tensor Cores | None |

Values were read with `tools/env_test.cu` via `cudaGetDeviceProperties`.

## Software

| Item | Version |
|---|---|
| OS | Windows 10 (build 19045) |
| NVIDIA driver | 451.67 (supports up to CUDA 11.0) |
| CUDA Toolkit / nvcc | 11.0 (V11.0.194) |
| Host compiler | MSVC toolset 14.29.30133, cl 19.29.30159 |
| IDE | Visual Studio 2022 Community 17.14 (v142 toolset installed as a component) |
| Profiler | nvprof 11.0.194 |
| Python | 3.14.6 |
| NumPy | 2.5.5 |
| Git | 2.35.1 |

## Theoretical peak performance

These are upper bounds derived from device properties, not measurements.

- **Peak FP32 throughput:** 384 cores × 2 FLOP per FMA × 1.242 GHz ≈ **954 GFLOP/s**
- **Peak DRAM bandwidth:** 900 MHz × 2 (DDR) × 64 bit / 8 ≈ **14.4 GB/s**
- **Ridge point:** 954 / 14.4 ≈ **66 FLOP/byte**

A kernel needs an arithmetic intensity of roughly 66 FLOP per byte of DRAM
traffic to become compute-bound on this GPU. The low memory bandwidth of the
DDR3 variant of the 940MX is expected to be the dominant bottleneck.

Sustained clocks may be lower than the reported maximum because of laptop
thermal and power limits. Achievable bandwidth will be measured separately.

## Build configuration

CUDA 11.0 does not support the MSVC 14.4x toolset that ships with Visual Studio 2022,
so the v142 (14.29) toolset is selected explicitly.

The whole setup is automated in `scripts/build.bat`, which can be run from any
directory in `cmd` or PowerShell:

```bat
scripts\build.bat
```

The script runs `vcvars64.bat -vcvars_ver=14.29` inside `setlocal` (so the caller's
environment is not modified), verifies that the host compiler is MSVC 19.29,
redirects temporary files to `D:`, and stops at the first error.
It also strips double quotes from `PATH` before calling `vcvars64.bat`, which fails
with "... was unexpected at this time" when a `PATH` entry is quoted.

The equivalent manual steps are:

From `cmd.exe`:

```bat
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.29
set TEMP=D:\cuda_tmp
set TMP=D:\cuda_tmp
nvcc -arch=sm_50 -Wno-deprecated-gpu-targets --use-local-env ^
     -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64" ^
     -I include tools\env_test.cu -o build\env_test.exe
```

| Flag | Reason |
|---|---|
| `-arch=sm_50` | Required. The CUDA 11.0 default target is `sm_52`, which cannot run on a 5.0 device. |
| `-Wno-deprecated-gpu-targets` | `sm_50` is deprecated in CUDA 11.0 but still supported; the warning is suppressed to keep build output readable. |
| `--use-local-env` | Uses the environment set up by `vcvars64.bat` (14.29) instead of letting nvcc locate Visual Studio itself. |
| `-ccbin` | Points nvcc to the 14.29 host compiler explicitly. |

`TEMP`/`TMP` are redirected to `D:` because nvcc intermediate files filled the system drive.

On Windows the linker also emits `env_test.lib` and `env_test.exp` next to the executable.
They are a side effect of the CUDA runtime exporting a symbol for Optimus GPU selection
and are not used by the project.

## Verification experiment: missing architecture flag

Building `tools/env_test.cu` **without** `-arch=sm_50` compiles successfully,
but the kernel launch fails at runtime:

```
CUDA error cudaErrorNoKernelImageForDevice at tools/env_test.cu:62:
no kernel image is available for execution on the device
```

The error is caught by the `cudaGetLastError()` check directly after the launch
(a launch/configuration error), not by the later `cudaDeviceSynchronize()`.
Device property queries still succeed because they do not require device code.
Without error checking, the program would have silently produced invalid output.

## Platform constraints that affect benchmarking

- **WDDM timeout (TDR):** Windows resets the driver if a kernel runs longer than ~2 s.
  Matrix sizes are chosen so that the slowest kernel stays below this limit
  (estimated N ≈ 2048 for the naive kernel; to be confirmed by measurement).
  The TDR registry setting was intentionally left at its default.
- **Memory limit:** Three N×N FP32 matrices must fit in ~1.7 GB of usable memory,
  giving N ≲ 11900. In practice TDR is the tighter limit.
- **Power states:** The idle GPU runs in P8. Clocks ramp up only under load,
  so warm-up iterations are required before timing.
- **Other processes:** Other GPU-using applications are closed during benchmarks.
- **FMA and floating point:** The GPU fuses multiply-add (single rounding), so results
  are compared to the CPU reference with a tolerance, not bit-exact equality.

## Tooling notes

- `nvidia-smi` is located at `C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe`
  (not on `PATH` for this driver version).
- `nvprof` requires `%CUDA_PATH%\extras\CUPTI\lib64` on `PATH`; otherwise it exits
  with `0xC0000135` (DLL not found). The directory was added to the user `PATH`.
- Nsight Compute does not support Maxwell; `nvprof` is used for profiling.
- `nvprof` summary profiling works without administrator rights. Hardware metric
  collection (`--metrics`) has not been tested yet.

## First profiling observation

Profiling `tools/env_test.cu` with `nvprof` showed:

| Operation | Time |
|---|---|
| First `cudaMalloc` | ~267 ms |
| `write_global_index` kernel (GPU) | ~1.9 µs |
| Device-to-host copy of 4000 bytes (GPU) | ~2.5 µs |
| `cudaLaunchKernel` (host API) | ~110 µs |
| `cudaDeviceSynchronize` (host API) | ~187 µs |

The first `cudaMalloc` is slow because it triggers lazy CUDA context creation.
For small workloads, launch and synchronization overhead is roughly 100× larger
than the kernel itself. Benchmarks therefore:

- exclude the first CUDA call from timing,
- run warm-up iterations before measuring,
- report kernel time (CUDA Events) separately from end-to-end time,
- avoid deriving bandwidth from very small transfers, which are latency-dominated.