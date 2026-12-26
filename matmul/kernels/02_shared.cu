#include "interface.hpp"

// 32 across, so each warp is one row of the block. 24 down, so two blocks
// fill the 48 warps an SM holds.
static constexpr int block_cols = 32;
static constexpr int block_rows = 24;

// Variant 2: each block loads what it needs from global memory once, into
// shared memory, and every thread computes from there. The work goes in
// rounds of `round_steps` steps of k:
//   1. load:    the block's 24 rows of a and 32 columns of b, for the
//               round's steps of k, go into shared memory
//   2. barrier
//   3. compute: each thread does round_steps multiply-adds from shared memory
//   4. barrier, so no thread starts loading the next round's values over
//               ones another thread is still using
template <int round_steps>
__global__ void matmul_shared(const float* a, const float* b, float* c, int n) {
    __shared__ float a_rows[block_rows][round_steps];  // [y][s] is a[row][k0 + s]
    __shared__ float b_cols[round_steps][block_cols];  // [s][x] is b[k0 + s][col]

    int x = threadIdx.x;
    int y = threadIdx.y;
    int row = blockIdx.y * block_rows + y;
    int col = blockIdx.x * block_cols + x;

    float sum = 0;
    for (int k0 = 0; k0 < n; k0 += round_steps) {
        // The warp for row y of the block loads row y of a_rows, 32 steps at
        // a time, so its threads read neighbouring elements of a's row.
        // Slots past the edge of the matrix get zero, which adds nothing.
        for (int s = x; s < round_steps; s += block_cols) {
            int k = k0 + s;
            a_rows[y][s] = (row < n && k < n) ? a[row * n + k] : 0.0f;
        }
        // The same warp loads rows y, y + 24, y + 48, ... of b_cols. Each is
        // 32 neighbouring elements of one row of b.
        for (int s = y; s < round_steps; s += block_rows) {
            int k = k0 + s;
            b_cols[s][x] = (col < n && k < n) ? b[k * n + col] : 0.0f;
        }
        __syncthreads();

        for (int s = 0; s < round_steps; ++s) sum += a_rows[y][s] * b_cols[s][x];
        __syncthreads();
    }

    if (row < n && col < n) c[row * n + col] = sum;
}

template <int round_steps>
static void launch_shared(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    dim3 block(block_cols, block_rows);
    dim3 grid((n + block_cols - 1) / block_cols, (n + block_rows - 1) / block_rows);
    matmul_shared<round_steps><<<grid, block, 0, stream>>>(a, b, c, n);
}

void launch_shared_128(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_shared<128>(a, b, c, n, stream);
}
