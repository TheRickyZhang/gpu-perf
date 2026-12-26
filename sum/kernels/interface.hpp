#pragma once

#include <cuda_runtime.h>

// The interface every variant meets: queue work on `stream` that adds the n
// elements of x into *total. *total must already hold zero. x and total are
// device pointers. Nothing is waited on.
using Launcher = void (*)(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream);

void launch_atomic(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream);
void launch_block_total(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream);
void launch_multi_element(const unsigned int* x, int n, unsigned long long* total, cudaStream_t stream);
