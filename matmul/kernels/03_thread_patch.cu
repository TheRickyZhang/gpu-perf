#include "interface.hpp"

// Threads per block: 32 across, so each warp is one row of the block, and
// 24 down, so two blocks fill the 48 warps an SM holds. Same as variant 2.
static constexpr int block_cols = 32;
static constexpr int block_rows = 24;

// Each thread owns a patch by patch square of cells of c, so one block
// covers a tile of 96 rows by 128 columns.
static constexpr int patch = 4;
static constexpr int tile_cols = block_cols * patch;
static constexpr int tile_rows = block_rows * patch;
static constexpr int block_threads = block_cols * block_rows;

// Variant 3: the rounds of variant 2 (load, barrier, compute, barrier), but
// each thread computes 16 cells instead of 1. On one step of k it loads 4
// values of a and 4 of b from shared memory into registers and does 16
// multiply-adds with them, so each loaded value is used 4 times.
template <int round_steps>
__global__ void matmul_patch(const float* a, const float* b, float* c, int n) {
    __shared__ float a_rows[tile_rows][round_steps];  // [r][s] is a[tile_row0 + r][k0 + s]
    __shared__ float b_cols[round_steps][tile_cols];  // [s][q] is b[k0 + s][tile_col0 + q]

    int x = threadIdx.x;
    int y = threadIdx.y;
    int thread = y * block_cols + x;
    int tile_row0 = blockIdx.y * tile_rows;
    int tile_col0 = blockIdx.x * tile_cols;

    float sum[patch][patch] = {};
    for (int k0 = 0; k0 < n; k0 += round_steps) {
        // Each tile is filled as one long line of slots, dealt out to the
        // block's threads in order, so neighbouring threads read neighbouring
        // elements. Slots past the edge of the matrix get zero, which adds
        // nothing.
        for (int slot = thread; slot < tile_rows * round_steps; slot += block_threads) {
            int r = slot / round_steps;
            int s = slot % round_steps;
            int row = tile_row0 + r;
            int k = k0 + s;
            a_rows[r][s] = (row < n && k < n) ? a[row * n + k] : 0.0f;
        }
        for (int slot = thread; slot < round_steps * tile_cols; slot += block_threads) {
            int s = slot / tile_cols;
            int q = slot % tile_cols;
            int col = tile_col0 + q;
            int k = k0 + s;
            b_cols[s][q] = (col < n && k < n) ? b[k * n + col] : 0.0f;
        }
        __syncthreads();

        for (int s = 0; s < round_steps; ++s) {
            float a_value[patch];
            float b_value[patch];
#pragma unroll
            for (int i = 0; i < patch; ++i) a_value[i] = a_rows[y * patch + i][s];
#pragma unroll
            for (int j = 0; j < patch; ++j) b_value[j] = b_cols[s][x * patch + j];
#pragma unroll
            for (int i = 0; i < patch; ++i) {
#pragma unroll
                for (int j = 0; j < patch; ++j) sum[i][j] += a_value[i] * b_value[j];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < patch; ++i) {
#pragma unroll
        for (int j = 0; j < patch; ++j) {
            int row = tile_row0 + y * patch + i;
            int col = tile_col0 + x * patch + j;
            if (row < n && col < n) c[row * n + col] = sum[i][j];
        }
    }
}

template <int round_steps>
static void launch_patch(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    dim3 block(block_cols, block_rows);
    dim3 grid((n + tile_cols - 1) / tile_cols, (n + tile_rows - 1) / tile_rows);
    matmul_patch<round_steps><<<grid, block, 0, stream>>>(a, b, c, n);
}

void launch_patch_50(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_patch<50>(a, b, c, n, stream);
}
// The control for variant 5: this kernel at variant 5's steps per round.
void launch_patch_24(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_patch<24>(a, b, c, n, stream);
}
