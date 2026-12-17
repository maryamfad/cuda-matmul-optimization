#include "matmul_kernels.cuh"

namespace
{

    constexpr int kBlockDim = 16; // 16 x 16 = 256 threads per block

    unsigned int ceil_div(int a, int b)
    {
        return static_cast<unsigned int>((a + b - 1) / b);
    }

    // One thread per element of C; threadIdx.x -> column.
    //
    // Within a warp (two rows of 16 threads), in each iteration of k:
    //   A[row * K + k] : same address for all threads of a row -> broadcast
    //   B[k * N + col] : consecutive columns                    -> coalesced
    //   C[row * N + col] (final store): consecutive columns     -> coalesced
    __global__ void matmul_naive_kernel(const float *A, const float *B, float *C,
                                        int M, int N, int K)
    {
        const int row = blockIdx.y * blockDim.y + threadIdx.y;
        const int col = blockIdx.x * blockDim.x + threadIdx.x;

        if (row < M && col < N)
        {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }

    // Identical computation; threadIdx.x -> row.
    //
    // Within a warp, consecutive threads now have consecutive rows:
    //   A[row * K + k] : stride of K floats between threads -> uncoalesced
    //   B[k * N + col] : same address for the whole row     -> broadcast
    //   C[row * N + col]: stride of N floats between threads -> uncoalesced
    __global__ void matmul_naive_uncoalesced_kernel(const float *A, const float *B, float *C,
                                                    int M, int N, int K)
    {
        const int row = blockIdx.x * blockDim.x + threadIdx.x;
        const int col = blockIdx.y * blockDim.y + threadIdx.y;

        if (row < M && col < N)
        {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }

} // namespace

void launch_matmul_naive(const float *A, const float *B, float *C, int M, int N, int K)
{
    const dim3 block(kBlockDim, kBlockDim);
    const dim3 grid(ceil_div(N, kBlockDim), ceil_div(M, kBlockDim)); // x covers columns
    matmul_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

void launch_matmul_naive_uncoalesced(const float *A, const float *B, float *C, int M, int N, int K)
{
    const dim3 block(kBlockDim, kBlockDim);
    const dim3 grid(ceil_div(M, kBlockDim), ceil_div(N, kBlockDim)); // x covers rows
    matmul_naive_uncoalesced_kernel<<<grid, block>>>(A, B, C, M, N, K);
}