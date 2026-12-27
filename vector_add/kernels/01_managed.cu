#include "harness.hpp"

#include <nvbench/nvbench.cuh>

__global__ void add_managed(int n, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + y[i];
}

// Reads one element per page so the driver migrates the whole result back to the host.
static void touch_pages(const float* y, int n) {
    volatile float sink;
    for (int i = 0; i < n; i += 4096 / sizeof(float)) sink = y[i];
}

void bench_managed(nvbench::state& state) {
    const int n = static_cast<int>(state.get_int64("n"));
    const size_t bytes = n * sizeof(float);
    state.add_element_count(n);

    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
        // Allocated per sample: reusing one allocation measured 9x slower at n = 2^20,
        // because its pages then bounce between host and device on every sample.
        float *x, *y;
        require(cudaMallocManaged(&x, bytes), "cudaMallocManaged");
        require(cudaMallocManaged(&y, bytes), "cudaMallocManaged");
        fill(x, y, n);

        timer.start();
        add_managed<<<(n + 255) / 256, 256, 0, launch.get_stream()>>>(n, x, y);
        require(cudaStreamSynchronize(launch.get_stream()), "cudaStreamSynchronize");
        touch_pages(y, n);
        timer.stop();

        require_result(y, n, "managed");
        require(cudaFree(x), "cudaFree");
        require(cudaFree(y), "cudaFree");
    });
}
NVBENCH_BENCH(bench_managed).set_name("managed").add_int64_power_of_two_axis("n", {16, 20, 24});
