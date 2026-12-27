#include "interface.hpp"

#include <cstdio>
#include <cstdlib>

// Block, patch and tile: same as variants 6 and 7.
static constexpr int block_cols = 32;
static constexpr int block_rows = 32;
static constexpr int patch = 4;
static constexpr int tile_cols = block_cols * patch;
static constexpr int tile_rows = block_rows * patch;
static constexpr int block_threads = block_cols * block_rows;

// Values moved by one load or store: four neighbouring floats, as a float4.
// A row of a thread's patch is exactly that wide.
static constexpr int load_width = 4;
static_assert(patch == load_width, "one store must cover one row of a thread's patch");

// Variant 8: the kernel of variant 7 with a wider store of c at the end.
//   - Each thread writes a row of its patch, four neighbouring floats, with
//     one store. Variant 7 writes them one float at a time, and neighbouring
//     threads are four floats apart, so one of its store instructions fills
//     a quarter of every 32 byte sector it touches.
// Like the loads, a float4 store needs a 16 byte boundary, so n must be a
// multiple of 4.
template <int round_steps>
__global__ void matmul_wide_store(const float* a, const float* b, float* c, int n) {
    static_assert(round_steps % load_width == 0, "every row of a_rows must hold whole float4s");
    __shared__ __align__(16) float a_rows[tile_rows][round_steps];  // [r][s] is a[tile_row0 + r][k0 + s]
    __shared__ __align__(16) float b_cols[round_steps][tile_cols];  // [s][q] is b[k0 + s][tile_col0 + q]

    // The slots of variant 6, now four values each.
    constexpr int a_slots = tile_rows * round_steps / load_width;
    constexpr int b_slots = round_steps * tile_cols / load_width;
    constexpr int a_loads = (a_slots + block_threads - 1) / block_threads;  // per thread
    constexpr int b_loads = (b_slots + block_threads - 1) / block_threads;

    int x = threadIdx.x;
    int y = threadIdx.y;
    int thread = y * block_cols + x;
    int tile_row0 = blockIdx.y * tile_rows;
    int tile_col0 = blockIdx.x * tile_cols;

    float sum[patch][patch] = {};
    for (int k0 = 0; k0 < n; k0 += round_steps) {
        // Slots past the edge of the matrix get zero, which adds nothing.
        float4 a_loaded[a_loads];
        float4 b_loaded[b_loads];
#pragma unroll
        for (int i = 0; i < a_loads; ++i) {
            int slot = thread + i * block_threads;
            int row = tile_row0 + slot * load_width / round_steps;
            int k = k0 + slot * load_width % round_steps;
            bool inside = slot < a_slots && row < n && k < n;
            a_loaded[i] = inside ? *reinterpret_cast<const float4*>(&a[row * n + k]) : float4{};
        }
#pragma unroll
        for (int i = 0; i < b_loads; ++i) {
            int slot = thread + i * block_threads;
            int k = k0 + slot * load_width / tile_cols;
            int col = tile_col0 + slot * load_width % tile_cols;
            bool inside = slot < b_slots && col < n && k < n;
            b_loaded[i] = inside ? *reinterpret_cast<const float4*>(&b[k * n + col]) : float4{};
        }
#pragma unroll
        for (int i = 0; i < a_loads; ++i) {
            int slot = thread + i * block_threads;
            int r = slot * load_width / round_steps;
            int s = slot * load_width % round_steps;
            if (slot < a_slots) *reinterpret_cast<float4*>(&a_rows[r][s]) = a_loaded[i];
        }
#pragma unroll
        for (int i = 0; i < b_loads; ++i) {
            int slot = thread + i * block_threads;
            int s = slot * load_width / tile_cols;
            int q = slot * load_width % tile_cols;
            if (slot < b_slots) *reinterpret_cast<float4*>(&b_cols[s][q]) = b_loaded[i];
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

    // n and col are multiples of 4, so a row of the patch that starts inside
    // the matrix also ends inside it.
#pragma unroll
    for (int i = 0; i < patch; ++i) {
        int row = tile_row0 + y * patch + i;
        int col = tile_col0 + x * patch;
        if (row < n && col < n) {
            *reinterpret_cast<float4*>(&c[row * n + col]) = make_float4(sum[i][0], sum[i][1], sum[i][2], sum[i][3]);
        }
    }
}

template <int round_steps>
static void launch_wide_store(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    if (n % load_width != 0) {
        std::fprintf(stderr, "wide_store_%d: n must be a multiple of %d, got %d\n", round_steps, load_width, n);
        std::exit(1);
    }
    dim3 block(block_cols, block_rows);
    dim3 grid((n + tile_cols - 1) / tile_cols, (n + tile_rows - 1) / tile_rows);
    matmul_wide_store<round_steps><<<grid, block, 0, stream>>>(a, b, c, n);
}

void launch_wide_store_48(const float* a, const float* b, float* c, int n, cudaStream_t stream) {
    launch_wide_store<48>(a, b, c, n, stream);
}
