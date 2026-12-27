// A .cu file only by nvbench convention: this file uses the CUDA runtime API
// (cudaMalloc, streams) but no kernels, device functions or <<<>>> launches,
// so nothing in it strictly needs nvcc.

#include "interface.hpp"

#include <cstdio>
#include <cstdlib>
#include <nvbench/nvbench.cuh>
#include <string>
#include <vector>

static void require(cudaError_t err, const char* call) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(err));
    std::exit(1);
}

// The workload. Values vary by position, so a kernel that mixes up rows,
// columns or elements gets a wrong product. They are small whole numbers
// (a under 7, b under 5), so every sum a kernel can form is a whole number
// below 2^24, which a float holds exactly: the right answer is the same in
// any order of addition, and the check below can demand exact equality.
static void fill(float* a, float* b, int n) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            a[row * n + col] = static_cast<float>((row + 2 * col) % 7);
            b[row * n + col] = static_cast<float>((3 * row + col) % 5);
        }
    }
}

// Checks c = a * b without doing a second n^3 multiply on the host. It picks
// a vector v and compares c * v with a * (b * v), which is n^2 work. A wrong
// element in row i of c changes entry i of c * v, unless several wrong
// elements in that row happen to cancel.
static void require_product(const float* a, const float* b, const float* c, const char* kernel, int n) {
    std::vector<long long> v(n), bv(n);
    for (int col = 0; col < n; ++col) v[col] = 1 + col % 13;
    for (int row = 0; row < n; ++row) {
        long long entry = 0;
        for (int col = 0; col < n; ++col) entry += static_cast<long long>(b[row * n + col]) * v[col];
        bv[row] = entry;
    }
    for (int row = 0; row < n; ++row) {
        long long expected = 0, got = 0;
        for (int col = 0; col < n; ++col) {
            expected += static_cast<long long>(a[row * n + col]) * bv[col];
            got += static_cast<long long>(c[row * n + col]) * v[col];
        }
        if (got == expected) continue;
        std::fprintf(stderr, "%s, n = %d: row %d of c is wrong (c * v is %lld, expected %lld)\n", kernel, n, row,
                     got, expected);
        std::exit(1);
    }
}

static Launcher launcher_named(const std::string& kernel) {
    if (kernel == "naive") return launch_naive;
    if (kernel == "shared_128") return launch_shared_128;
    if (kernel == "patch_50") return launch_patch_50;
    if (kernel == "patch_24") return launch_patch_24;
    if (kernel == "deadend_capped_32") return launch_deadend_capped_32;
    if (kernel == "deadend_overlap_8loaders") return launch_deadend_overlap_8loaders;
    if (kernel == "deadend_overlap_12loaders") return launch_deadend_overlap_12loaders;
    if (kernel == "deadend_overlap_16loaders") return launch_deadend_overlap_16loaders;
    if (kernel == "full_48") return launch_full_48;
    if (kernel == "batched_48") return launch_batched_48;
    if (kernel == "wide_store_48") return launch_wide_store_48;
    std::fprintf(stderr, "no kernel named %s\n", kernel.c_str());
    std::exit(1);
}

// The one benchmark. It runs once per (kernel, n) pair; the kernel is an axis
// just like the size is. Timed scope: the kernel alone. The inputs are already
// on the device and the product stays there.
void bench_matmul(nvbench::state& state) {
    const std::string& kernel = state.get_string("kernel");
    const Launcher launch_kernel = launcher_named(kernel);
    const int n = static_cast<int>(state.get_int64("n"));
    const size_t elements = static_cast<size_t>(n) * n;
    const size_t bytes = elements * sizeof(float);

    std::vector<float> host_a(elements), host_b(elements), host_c(elements);
    fill(host_a.data(), host_b.data(), n);

    float *a, *b, *c;
    require(cudaMalloc(&a, bytes), "cudaMalloc");
    require(cudaMalloc(&b, bytes), "cudaMalloc");
    require(cudaMalloc(&c, bytes), "cudaMalloc");
    require(cudaMemcpy(a, host_a.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    require(cudaMemcpy(b, host_b.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");

    // The work is n^3 multiplies and n^3 adds, so with this count nvbench's
    // Elem/s column is floating point operations per second.
    state.add_element_count(2 * elements * n);

    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
        cudaStream_t stream = launch.get_stream();

        timer.start();
        launch_kernel(a, b, c, n, stream);
        timer.stop();

        require(cudaGetLastError(), "kernel launch");
    });

    // Checks the last sample. nvbench has already waited for it.
    require(cudaMemcpy(host_c.data(), c, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    require_product(host_a.data(), host_b.data(), host_c.data(), kernel.c_str(), n);

    require(cudaFree(a), "cudaFree");
    require(cudaFree(b), "cudaFree");
    require(cudaFree(c), "cudaFree");
}
NVBENCH_BENCH(bench_matmul)
    .set_name("matmul")
    .add_string_axis("kernel", {"naive", "shared_128", "patch_50", "patch_24", "deadend_overlap_8loaders",
                                "deadend_overlap_12loaders", "deadend_overlap_16loaders", "full_48", "batched_48",
                                "wide_store_48"})
    .add_int64_power_of_two_axis("n", {8, 10, 11});
