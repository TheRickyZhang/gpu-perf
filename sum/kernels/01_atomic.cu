#include "interface.hpp"

// Variant 1, the baseline: one thread per element, and every thread adds its
// element straight into the single global total.
__global__ void sum_atomic(const unsigned int* x, int n, unsigned long long* total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(total, static_cast<unsigned long long>(x[i]));
}

void launch_atomic(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream) {
    const int block_threads = 256;
    sum_atomic<<<(n + block_threads - 1) / block_threads, block_threads, 0, stream>>>(x, n, total);
}
