#pragma once

// Launchers for all matrix multiplication kernels.
//
// Every launcher computes C (M x N) = A (M x K) * B (K x N) with row-major
// matrices in device memory. Launchers only enqueue work: they do not
// synchronize and do not check for errors (the caller does both).

void launch_matmul_naive(const float *A, const float *B, float *C, int M, int N, int K);

// Same algorithm with threadIdx.x mapped to rows instead of columns.
// Kept as a controlled experiment on global memory coalescing.
void launch_matmul_naive_uncoalesced(const float *A, const float *B, float *C, int M, int N, int K);