// Clean-room lightweight NVIDIA CUDA compute kernel to transition GPU from idle P-state
// into active compute P-state for loaded memory/core clock snapshot probing.
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void prl_clock_probe(
    uint32_t* __restrict__ scratch,
    uint32_t               iterations
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = gid ^ 0x9E3779B9u;
    for (uint32_t i = 0; i < iterations; ++i) {
        acc = (acc * 1664525u + 1013904223u) ^ (acc >> 13);
    }
    if (scratch != nullptr) {
        scratch[gid] = acc;
    }
}
