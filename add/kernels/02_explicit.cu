#include "harness.hpp"

#include <nvbench/nvbench.cuh>

__global__ void add_explicit(int n, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + y[i];
}

void bench_explicit(nvbench::state& state) {
    const int n = static_cast<int>(state.get_int64("n"));
    const size_t bytes = n * sizeof(float);
    float* host_x = new float[n];
    float* host_y = new float[n];
    float *device_x, *device_y;
    require(cudaMalloc(&device_x, bytes), "cudaMalloc");
    require(cudaMalloc(&device_y, bytes), "cudaMalloc");
    state.add_element_count(n);

    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
        cudaStream_t stream = launch.get_stream();
        fill(host_x, host_y, n);

        timer.start();
        require(cudaMemcpyAsync(device_x, host_x, bytes, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        require(cudaMemcpyAsync(device_y, host_y, bytes, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        add_explicit<<<(n + 255) / 256, 256, 0, stream>>>(n, device_x, device_y);
        require(cudaMemcpyAsync(host_y, device_y, bytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
        require(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        timer.stop();
    });

    require_result(host_y, n, "explicit");
    require(cudaFree(device_x), "cudaFree");
    require(cudaFree(device_y), "cudaFree");
    delete[] host_x;
    delete[] host_y;
}
NVBENCH_BENCH(bench_explicit).set_name("explicit").add_int64_power_of_two_axis("n", {16, 20, 24});
