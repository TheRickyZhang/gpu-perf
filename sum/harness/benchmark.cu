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

// The workload. Values vary by position, so a kernel that skips an element or
// reads one twice gets the wrong total, and they stay under 251 so that a
// block's partial sums fit in 32 bits.
static void fill(unsigned int* x, int n) {
    for (int i = 0; i < n; ++i) x[i] = i % 251;
}

static unsigned long long host_sum(const unsigned int* x, int n) {
    unsigned long long total = 0;
    for (int i = 0; i < n; ++i) total += x[i];
    return total;
}

static void require_total(unsigned long long total, unsigned long long expected, const char* kernel, int n) {
    if (total == expected) return;
    std::fprintf(stderr, "%s, n = %d: total is %llu, expected %llu\n", kernel, n, total, expected);
    std::exit(1);
}

static Launcher launcher_named(const std::string& kernel) {
    if (kernel == "atomic") return launch_atomic;
    if (kernel == "block_total") return launch_block_total;
    if (kernel == "multi_element") return launch_multi_element;
    std::fprintf(stderr, "no kernel named %s\n", kernel.c_str());
    std::exit(1);
}

// The one benchmark. It runs once per (kernel, n) pair; the kernel is an axis
// just like the size is. Timed scope: the kernel alone. The input is already
// on the device and the total stays there.
void bench_sum(nvbench::state& state) {
    const std::string& kernel = state.get_string("kernel");
    const Launcher launch_kernel = launcher_named(kernel);
    const int n = static_cast<int>(state.get_int64("n"));
    const size_t bytes = n * sizeof(unsigned int);

    std::vector<unsigned int> host_x(n);
    fill(host_x.data(), n);
    const unsigned long long expected = host_sum(host_x.data(), n);

    unsigned int* x;
    unsigned long long* total;
    require(cudaMalloc(&x, bytes), "cudaMalloc");
    require(cudaMalloc(&total, sizeof *total), "cudaMalloc");
    require(cudaMemcpy(x, host_x.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");

    // Adds the elem/s column and, from the bytes read, a memory bandwidth column.
    state.add_element_count(n);
    state.add_global_memory_reads<unsigned int>(n);

    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
        cudaStream_t stream = launch.get_stream();
        require(cudaMemsetAsync(total, 0, sizeof *total, stream), "cudaMemsetAsync");

        timer.start();
        launch_kernel(x, n, total, stream);
        timer.stop();

        require(cudaGetLastError(), "kernel launch");
    });

    // Checks the last sample. nvbench has already waited for it.
    unsigned long long host_total;
    require(cudaMemcpy(&host_total, total, sizeof host_total, cudaMemcpyDeviceToHost), "cudaMemcpy");
    require_total(host_total, expected, kernel.c_str(), n);

    require(cudaFree(x), "cudaFree");
    require(cudaFree(total), "cudaFree");
}
NVBENCH_BENCH(bench_sum)
    .set_name("sum")
    .add_string_axis("kernel", {"atomic", "block_total", "multi_element"})
    .add_int64_power_of_two_axis("n", {16, 20, 24});
