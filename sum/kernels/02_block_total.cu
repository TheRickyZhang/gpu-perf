#include "interface.hpp"

static constexpr int block_threads = 256;  // must be a power of two for the halving loop

// Variant 2: still one thread per element, but a block first adds its elements
// together in shared memory, so the global total sees one atomic add per block
// instead of one per element.
__global__ void sum_block_total(const unsigned int* x, int n, unsigned long long* total) {
    __shared__ unsigned int partial[block_threads];
    int t = threadIdx.x;
    int i = blockIdx.x * block_threads + t;

    // Phase 1: every thread stores its own element.
    partial[t] = i < n ? x[i] : 0;
    __syncthreads();

    // Phase 2: fold the upper half onto the lower half until one value is left.
    for (int half = block_threads / 2; half > 0; half /= 2) {
        if (t < half) partial[t] += partial[t + half];
        __syncthreads();
    }

    if (t == 0) atomicAdd(total, static_cast<unsigned long long>(partial[0]));
}

void launch_block_total(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream) {
    sum_block_total<<<(n + block_threads - 1) / block_threads, block_threads, 0, stream>>>(x, n, total);
}
