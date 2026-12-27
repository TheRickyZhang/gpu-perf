#pragma once

#include <cuda_runtime.h>

// The interface every variant meets: queue work on `stream` that writes the
// product of a and b into c. All three are n by n, row-major (element
// (row, col) is at [row * n + col]), and are device pointers. Nothing is
// waited on.
using Launcher = void (*)(const float* a, const float* b, float* c, int n, cudaStream_t stream);

void launch_naive(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// The number is how many steps of k the block does per round (per barrier).
void launch_shared_128(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// Each thread owns a 4 by 4 patch of c. The number is again steps of k per
// round.
void launch_patch_50(const float* a, const float* b, float* c, int n, cudaStream_t stream);
void launch_patch_24(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// The kernel of patch_50, built with at most 40 registers per thread so that
// two blocks fit on an SM. The number is again steps of k per round.
void launch_deadend_capped_32(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// Loading and computing overlap: some warps only load, and two buffers swap
// each round. 24 steps of k per round. Here the number is how many of a
// block's 32 warps are loaders; the rest compute.
void launch_deadend_overlap_8loaders(const float* a, const float* b, float* c, int n, cudaStream_t stream);
void launch_deadend_overlap_12loaders(const float* a, const float* b, float* c, int n, cudaStream_t stream);
void launch_deadend_overlap_16loaders(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// The kernel of patch_50 with a block of 32 by 32 threads, the most a block
// can have. The number is again steps of k per round.
void launch_full_48(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// The kernel of full_48, with each thread's global loads four values wide and
// all sent before the first store. n must be a multiple of 4.
void launch_batched_48(const float* a, const float* b, float* c, int n, cudaStream_t stream);

// The kernel of batched_48, with each thread writing c four values at a time.
// n must be a multiple of 4.
void launch_wide_store_48(const float* a, const float* b, float* c, int n, cudaStream_t stream);
