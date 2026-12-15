#include <cstdio>
#include <vector>
#include "cuda_check.h"

// Each thread writes its global index. The bounds check is required because
// the grid is rounded up and may contain more threads than elements.
__global__ void write_global_index(int *out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = i;
    }
}

static void print_device_info(int device)
{
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));

    std::printf("Device %d: %s\n", device, p.name);
    std::printf("  Compute capability       : %d.%d\n", p.major, p.minor);
    std::printf("  Multiprocessors (SMs)    : %d\n", p.multiProcessorCount);
    std::printf("  Core clock               : %.0f MHz\n", p.clockRate / 1000.0);
    std::printf("  Memory clock             : %.0f MHz\n", p.memoryClockRate / 1000.0);
    std::printf("  Memory bus width         : %d bits\n", p.memoryBusWidth);
    std::printf("  Global memory            : %.0f MiB\n", p.totalGlobalMem / (1024.0 * 1024.0));
    std::printf("  L2 cache                 : %d KiB\n", p.l2CacheSize / 1024);
    std::printf("  Shared memory per block  : %zu KiB\n", p.sharedMemPerBlock / 1024);
    std::printf("  Shared memory per SM     : %zu KiB\n", p.sharedMemPerMultiprocessor / 1024);
    std::printf("  Registers per block      : %d\n", p.regsPerBlock);
    std::printf("  Registers per SM         : %d\n", p.regsPerMultiprocessor);
    std::printf("  Max threads per block    : %d\n", p.maxThreadsPerBlock);
    std::printf("  Max threads per SM       : %d\n", p.maxThreadsPerMultiProcessor);
    std::printf("  Warp size                : %d\n", p.warpSize);
    std::printf("  Kernel timeout (WDDM/TDR): %s\n", p.kernelExecTimeoutEnabled ? "yes" : "no");
}

int main()
{
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0)
    {
        std::fprintf(stderr, "No CUDA device found.\n");
        return EXIT_FAILURE;
    }

    const int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    print_device_info(device);

    // Kernel smoke test with a size that is not a multiple of the block size.
    const int n = 1000;
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size; // ceil(n / block_size)

    int *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));

    write_global_index<<<grid_size, block_size>>>(d_out, n);
    CUDA_CHECK_LAUNCH();                 // configuration / launch errors
    CUDA_CHECK(cudaDeviceSynchronize()); // errors raised during execution

    std::vector<int> h_out(n, -1);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    int mismatches = 0;
    for (int i = 0; i < n; ++i)
    {
        if (h_out[i] != i)
        {
            if (mismatches < 10)
            {
                std::fprintf(stderr, "  mismatch at %d: got %d\n", i, h_out[i]);
            }
            ++mismatches;
        }
    }

    std::printf("\nKernel test: grid=%d, block=%d, n=%d -> %s (%d mismatches)\n",
                grid_size, block_size, n, mismatches == 0 ? "PASS" : "FAIL", mismatches);

    return mismatches == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}