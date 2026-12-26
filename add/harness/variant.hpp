#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <memory>

// Owns the arrays for one run. The harness fills host_x and host_y, then calls
// to_device, launch and to_host in that order, then reads host_y.
class Variant {
public:
    virtual ~Variant() = default;
    virtual float* host_x() = 0;
    virtual float* host_y() = 0;
    virtual void to_device() = 0;
    virtual void launch() = 0;
    virtual void to_host() = 0;
};

// Defined once per kernel file; each binary links exactly one.
std::unique_ptr<Variant> make_variant(int n);

inline void require(cudaError_t err, const char* call) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(err));
    std::exit(1);
}
