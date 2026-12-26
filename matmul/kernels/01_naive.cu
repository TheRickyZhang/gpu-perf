#include "interface.hpp"

// Variant 1, the baseline: one thread per element of c. Each thread walks a
// row of a and a column of b, reading both straight from global memory.
__global__ void matmul_naive(const float* a, const float* b, float* c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0;
    for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}

void launch_naive(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    const int block_side = 16;  // 16 by 16 threads per block
    const int grid_side = (n + block_side - 1) / block_side;
    dim3 block(block_side, block_side);
    dim3 grid(grid_side, grid_side);
    matmul_naive<<<grid, block, 0, stream>>>(a, b, c, n);
}
