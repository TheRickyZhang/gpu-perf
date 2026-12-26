#include "interface.hpp"

static constexpr int block_threads = 256;  // must be a power of two for the halving loop
static constexpr int elements_per_thread = 16;
static constexpr int block_elements = block_threads * elements_per_thread;

// Variant 3: the same block total as variant 2, but each thread first adds up
// several elements in a register, so there are fewer blocks and the shared
// memory fold is paid once per 4096 elements instead of once per 256.
__global__ void sum_multi_element(const unsigned int* x, int n, unsigned long long* total) {
    __shared__ unsigned int partial[block_threads];
    int t = threadIdx.x;
    int block_start = blockIdx.x * block_elements;

    // On step s the block reads elements [s * 256, s * 256 + 256) of its range,
    // one per thread. Neighbouring threads read neighbouring elements, so each
    // warp's read is coalesced.
    unsigned int mine = 0;
    for (int s = 0; s < elements_per_thread; ++s) {
        int i = block_start + s * block_threads + t;
        if (i < n) mine += x[i];
    }
    partial[t] = mine;
    __syncthreads();

    for (int half = block_threads / 2; half > 0; half /= 2) {
        if (t < half) partial[t] += partial[t + half];
        __syncthreads();
    }

    if (t == 0) atomicAdd(total, static_cast<unsigned long long>(partial[0]));
}

void launch_multi_element(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream) {
    sum_multi_element<<<(n + block_elements - 1) / block_elements, block_threads, 0, stream>>>(x, n, total);
}
