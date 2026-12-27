#include "interface.hpp"

// Threads per block: 32 across, so each warp is one row of the block, and 32
// down. That is 1,024 threads, the most a block can have.
static constexpr int block_cols = 32;
static constexpr int block_rows = 32;

// Each thread owns a patch by patch square of cells of c, so one block
// covers a tile of 128 rows by 128 columns.
static constexpr int patch = 4;
static constexpr int tile_cols = block_cols * patch;
static constexpr int tile_rows = block_rows * patch;
static constexpr int block_threads = block_cols * block_rows;

// Variant 6: the kernel of variant 3 with two sizes changed.
//   - 32 compute warps, not 24. Variant 3 left room for 8 more, and a bigger
//     tile gets more multiply-adds out of each value it loads.
//   - round_steps is 48, not 50. Every row of a_rows then starts on a 16 byte
//     boundary, so the compiler can fetch four neighbouring floats with one
//     shared load. 48 steps also take exactly 48 KB of shared memory.
template <int round_steps>
__global__ void matmul_full(const float* a, const float* b, float* c, int n) {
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
static void launch_full(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    dim3 block(block_cols, block_rows);
    dim3 grid((n + tile_cols - 1) / tile_cols, (n + tile_rows - 1) / tile_rows);
    matmul_full<round_steps><<<grid, block, 0, stream>>>(a, b, c, n);
}

void launch_full_48(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_full<48>(a, b, c, n, stream);
}
