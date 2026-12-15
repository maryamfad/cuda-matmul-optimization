#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wraps a CUDA runtime call and aborts with file/line info on failure.
#define CUDA_CHECK(call)                                             \
    do                                                               \
    {                                                                \
        cudaError_t err_ = (call);                                   \
        if (err_ != cudaSuccess)                                     \
        {                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",     \
                         cudaGetErrorName(err_), __FILE__, __LINE__, \
                         cudaGetErrorString(err_));                  \
            std::exit(EXIT_FAILURE);                                 \
        }                                                            \
    } while (0)

// Kernel launches return no status; launch errors are queried separately.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())