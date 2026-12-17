// Benchmark harness: loads A and B, runs one kernel with warm-up and repeated
// timing, validates nothing itself (see python/validate.py), and saves C.
//
// Usage: matmul <data_dir> <kernel> [--warmup N] [--reps N]

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "matmul_kernels.cuh"
#include "matrix_io.h"

namespace
{

    using LaunchFn = void (*)(const float *, const float *, float *, int, int, int);

    struct KernelEntry
    {
        const char *name;
        LaunchFn launch;
    };

    const KernelEntry kKernels[] = {
        {"naive", launch_matmul_naive},
        {"naive_uncoalesced", launch_matmul_naive_uncoalesced},
    };

    struct Options
    {
        std::string data_dir;
        std::string kernel;
        int warmup = 3;
        int reps = 10;
    };

    const KernelEntry *find_kernel(const std::string &name)
    {
        for (const KernelEntry &k : kKernels)
        {
            if (name == k.name)
            {
                return &k;
            }
        }
        return nullptr;
    }

    void print_usage(const char *prog)
    {
        std::fprintf(stderr, "Usage: %s <data_dir> <kernel> [--warmup N] [--reps N]\n", prog);
        std::fprintf(stderr, "Kernels:");
        for (const KernelEntry &k : kKernels)
        {
            std::fprintf(stderr, " %s", k.name);
        }
        std::fprintf(stderr, "\n");
    }

    bool parse_int(const char *text, int min_value, int *out)
    {
        char *end = nullptr;
        const long value = std::strtol(text, &end, 10);
        if (end == text || *end != '\0' || value < min_value || value > 100000)
        {
            return false;
        }
        *out = static_cast<int>(value);
        return true;
    }

    bool parse_args(int argc, char **argv, Options *opt)
    {
        if (argc < 3)
        {
            return false;
        }
        opt->data_dir = argv[1];
        opt->kernel = argv[2];
        for (int i = 3; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--warmup" && i + 1 < argc)
            {
                if (!parse_int(argv[++i], 0, &opt->warmup))
                    return false;
            }
            else if (arg == "--reps" && i + 1 < argc)
            {
                if (!parse_int(argv[++i], 1, &opt->reps))
                    return false;
            }
            else
            {
                return false;
            }
        }
        return true;
    }

    double median(std::vector<double> values)
    {
        std::sort(values.begin(), values.end());
        const size_t n = values.size();
        return (n % 2 == 1) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    double min_of(const std::vector<double> &values)
    {
        return *std::min_element(values.begin(), values.end());
    }

} // namespace

int main(int argc, char **argv)
{
    Options opt;
    if (!parse_args(argc, argv, &opt))
    {
        print_usage(argv[0]);
        return 2;
    }
    const KernelEntry *kernel = find_kernel(opt.kernel);
    if (kernel == nullptr)
    {
        std::fprintf(stderr, "ERROR: unknown kernel '%s'\n", opt.kernel.c_str());
        print_usage(argv[0]);
        return 2;
    }

    // ---- Load and check inputs ----------------------------------------------
    Matrix A, B;
    try
    {
        A = read_matrix(opt.data_dir + "/A.bin");
        B = read_matrix(opt.data_dir + "/B.bin");
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
    if (A.cols != B.rows)
    {
        std::fprintf(stderr, "ERROR: A is %ux%u but B is %ux%u\n", A.rows, A.cols, B.rows, B.cols);
        return 2;
    }
    // Kernels index with int; make sure no index can overflow.
    const long long max_elems = std::max({1LL * A.rows * A.cols, 1LL * B.rows * B.cols,
                                          1LL * A.rows * B.cols});
    if (max_elems > INT_MAX)
    {
        std::fprintf(stderr, "ERROR: matrices too large for 32-bit indexing\n");
        return 2;
    }
    const int M = static_cast<int>(A.rows);
    const int K = static_cast<int>(A.cols);
    const int N = static_cast<int>(B.cols);

    Matrix C;
    C.rows = A.rows;
    C.cols = B.cols;
    C.data.resize(static_cast<size_t>(M) * N);

    const size_t bytes_a = A.data.size() * sizeof(float);
    const size_t bytes_b = B.data.size() * sizeof(float);
    const size_t bytes_c = C.data.size() * sizeof(float);

    // ---- CUDA setup (outside every timed region) ----------------------------
    CUDA_CHECK(cudaFree(0)); // forces lazy context creation now

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_a));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_b));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_c));

    // Fill C with NaN (all bits set): elements a buggy kernel never writes
    // stay NaN and are guaranteed to fail validation.
    CUDA_CHECK(cudaMemset(d_C, 0xFF, bytes_c));

    CUDA_CHECK(cudaMemcpy(d_A, A.data.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data.data(), bytes_b, cudaMemcpyHostToDevice));

    // ---- Warm-up: clocks ramp up from idle, caches and launch path warm -----
    for (int i = 0; i < opt.warmup; ++i)
    {
        kernel->launch(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK_LAUNCH();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- Kernel time: measured on the GPU with CUDA events ------------------
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> kernel_ms;
    for (int i = 0; i < opt.reps; ++i)
    {
        CUDA_CHECK(cudaEventRecord(start));
        kernel->launch(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        kernel_ms.push_back(ms);
    }

    // ---- End-to-end time: host clock around upload + kernel + download ------
    std::vector<double> e2e_ms;
    for (int i = 0; i < opt.reps; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(d_A, A.data.data(), bytes_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, B.data.data(), bytes_b, cudaMemcpyHostToDevice));
        kernel->launch(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK_LAUNCH();
        // Blocking copy: returns only after the kernel has finished.
        CUDA_CHECK(cudaMemcpy(C.data.data(), d_C, bytes_c, cudaMemcpyDeviceToHost));
        const auto t1 = std::chrono::steady_clock::now();
        e2e_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    // ---- Save result --------------------------------------------------------
    const std::string out_path = opt.data_dir + "/C_" + kernel->name + ".bin";
    try
    {
        write_matrix(out_path, C);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }

    // ---- Report -------------------------------------------------------------
    const double k_median = median(kernel_ms);
    const double k_min = min_of(kernel_ms);
    const double e2e_median = median(e2e_ms);
    const double gflops = 2.0 * M * N * K / (k_median * 1.0e6); // ms -> GFLOP/s

    std::printf("Device      : %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("Kernel      : %s\n", kernel->name);
    std::printf("Matrices    : A %dx%d, B %dx%d, C %dx%d\n", M, K, K, N, M, N);
    std::printf("Runs        : %d warm-up, %d timed\n", opt.warmup, opt.reps);
    std::printf("Kernel time : median %.3f ms, min %.3f ms\n", k_median, k_min);
    std::printf("End-to-end  : median %.3f ms (upload A, B + kernel + download C)\n", e2e_median);
    std::printf("Throughput  : %.2f GFLOP/s (median kernel time)\n", gflops);
    std::printf("Output      : %s\n", out_path.c_str());
    std::printf("RESULT kernel=%s m=%d n=%d k=%d warmup=%d reps=%d "
                "kernel_ms_median=%.4f kernel_ms_min=%.4f end_to_end_ms_median=%.4f gflops=%.3f\n",
                kernel->name, M, N, K, opt.warmup, opt.reps,
                k_median, k_min, e2e_median, gflops);
    return 0;
}