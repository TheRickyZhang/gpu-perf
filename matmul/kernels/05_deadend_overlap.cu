#include "interface.hpp"

// Threads per block: 32 across, so each warp is one row of the block, and 32
// warps, the most a block can have (1,024 threads) and the most the register
// pool seats at up to 64 registers a thread. The first compute_warps of them
// compute, as in variant 3. The rest only load.
static constexpr int block_cols = 32;
static constexpr int block_warps = 32;

// Each compute thread owns a patch by patch square of cells of c, so a block
// with 24 compute warps covers a tile of 96 rows by 128 columns, as variant 3
// does. Fewer compute warps means a tile with fewer rows.
static constexpr int patch = 4;
static constexpr int tile_cols = block_cols * patch;

// Steps of k per round. With 24 compute warps, two buffers of 24 steps take
// 43 KB of shared memory, about what variant 3's one buffer of 50 steps took.
// 24 and not 25, so that every row of a buffer starts on a 16 byte boundary
// and the compiler can fetch four neighbouring floats with one load.
static constexpr int round_steps = 24;
static_assert(round_steps <= block_cols, "a loader warp loads one row of a's tile per instruction");

// A row of b's tile is 128 values, so a loader warp takes it in 4 pieces of 32.
static constexpr int b_pieces_per_row = tile_cols / block_cols;
static constexpr int b_pieces = round_steps * b_pieces_per_row;

// Fills one buffer with the tiles for the steps of k that start at k0. One
// instruction of a loader warp moves either one row of a's tile (round_steps
// values) or one piece of a row of b's tile (32 values). Rows and pieces are
// dealt out to the block's loader warps in turn. Slots past the edge of the
// matrix get zero, which adds nothing.
template <int tile_rows, int loader_warps>
__device__ inline void load_round(const float* a, const float* b, int n, int tile_row0, int tile_col0,
                                  int k0, float (*a_rows)[round_steps], float (*b_cols)[tile_cols],
                                  int loader, int x) {
    for (int r = loader; r < tile_rows; r += loader_warps) {
        int row = tile_row0 + r;
        int k = k0 + x;
        if (x < round_steps) a_rows[r][x] = (row < n && k < n) ? a[row * n + k] : 0.0f;
    }
    for (int piece = loader; piece < b_pieces; piece += loader_warps) {
        int s = piece / b_pieces_per_row;
        int q = (piece % b_pieces_per_row) * block_cols + x;
        int col = tile_col0 + q;
        int k = k0 + s;
        b_cols[s][q] = (col < n && k < n) ? b[k * n + col] : 0.0f;
    }
}

// Variant 5: loading and computing overlap. There are two buffers in shared
// memory. In each round the compute warps work from one buffer while the
// loader warps fill the other with the next round's values, and at the
// barrier they swap. So while loader warps wait on global memory, the
// schedulers still have compute warps to run.
template <int compute_warps>
__global__ void matmul_deadend_overlap(const float* a, const float* b, float* c, int n) {
    constexpr int loader_warps = block_warps - compute_warps;
    constexpr int tile_rows = compute_warps * patch;

    __shared__ float a_rows[2][tile_rows][round_steps];  // [buffer][r][s] is a[tile_row0 + r][k0 + s]
    __shared__ float b_cols[2][round_steps][tile_cols];  // [buffer][s][q] is b[k0 + s][tile_col0 + q]

    int x = threadIdx.x;
    int y = threadIdx.y;
    int tile_row0 = blockIdx.y * tile_rows;
    int tile_col0 = blockIdx.x * tile_cols;
    int loader = y - compute_warps;  // which loader warp this is; negative for compute warps
    int rounds = (n + round_steps - 1) / round_steps;

    // Before the first round there is nothing to compute: the loaders fill
    // buffer 0 and the compute warps wait at the barrier.
    if (loader >= 0) {
        load_round<tile_rows, loader_warps>(a, b, n, tile_row0, tile_col0, 0, a_rows[0], b_cols[0], loader, x);
    }
    __syncthreads();

    float sum[patch][patch] = {};
    for (int round = 0; round < rounds; ++round) {
        int current = round % 2;
        if (loader >= 0) {
            int next = 1 - current;
            int k0 = (round + 1) * round_steps;
            if (round + 1 < rounds) {
                load_round<tile_rows, loader_warps>(a, b, n, tile_row0, tile_col0, k0, a_rows[next], b_cols[next],
                                                    loader, x);
            }
        } else {
            // Unrolled over the whole round. Then the compiler fetches four
            // neighbouring floats with one load, for a as well as for b:
            // 2 loads per step of k, the same as patch_24.
#pragma unroll round_steps
            for (int s = 0; s < round_steps; ++s) {
                float a_value[patch];
                float b_value[patch];
#pragma unroll
                for (int i = 0; i < patch; ++i) a_value[i] = a_rows[current][y * patch + i][s];
#pragma unroll
                for (int j = 0; j < patch; ++j) b_value[j] = b_cols[current][s][x * patch + j];
#pragma unroll
                for (int i = 0; i < patch; ++i) {
#pragma unroll
                    for (int j = 0; j < patch; ++j) sum[i][j] += a_value[i] * b_value[j];
                }
            }
        }
        // One barrier per round: the compute warps are done with the current
        // buffer and the loaders are done filling the next one.
        __syncthreads();
    }

    if (loader >= 0) return;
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

template <int compute_warps>
static void launch_deadend_overlap(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    constexpr int tile_rows = compute_warps * patch;
    dim3 block(block_cols, block_warps);
    dim3 grid((n + tile_cols - 1) / tile_cols, (n + tile_rows - 1) / tile_rows);
    matmul_deadend_overlap<compute_warps><<<grid, block, 0, stream>>>(a, b, c, n);
}

// 24 compute warps and 8 loaders: variant 3's tile.
void launch_deadend_overlap_8loaders(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_deadend_overlap<24>(a, b, c, n, stream);
}
// More loaders means fewer compute warps, since a block has 32 warps in all.
void launch_deadend_overlap_12loaders(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_deadend_overlap<20>(a, b, c, n, stream);
}
void launch_deadend_overlap_16loaders(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_deadend_overlap<16>(a, b, c, n, stream);
}
