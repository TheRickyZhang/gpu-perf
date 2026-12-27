#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

inline void require(cudaError_t err, const char* call) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(err));
    std::exit(1);
}

inline void fill(float* x, float* y, int n) {
    for (int i = 0; i < n; ++i) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }
}

inline void require_result(const float* y, int n, const char* benchmark) {
    int wrong = 0;
    for (int i = 0; i < n; ++i) wrong += y[i] != 3.0f;
    if (wrong == 0) return;
    std::fprintf(stderr, "%s: %d of %d elements are not 3.0\n", benchmark, wrong, n);
    std::exit(1);
}
