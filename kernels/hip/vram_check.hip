// Clean-room 4-pass post-fault VRAM quarantine stress kernels (Doc 02 §7.1).
// Uses non-temporal global memory ops so writes and reads bypass L1/L2 caches
// and exercise physical GDDR6/HBM cells directly.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "common/pearl_math.h"

using tominer::pearl::mix32;

__device__ __forceinline__ uint32_t vram_pattern(uint32_t pass_index, uint64_t global_word_idx) {
    switch (pass_index) {
        case 0u:
            return 0x55555555u;
        case 1u:
            return 0xAAAAAAAAu;
        case 2u:
            return mix32(static_cast<uint32_t>(global_word_idx ^ 0xA5A55A5Aull));
        default:
            return ~mix32(static_cast<uint32_t>(global_word_idx ^ 0xA5A55A5Aull));
    }
}

extern "C" __global__ void prl_vram_check_write(
    uint32_t* __restrict__ slab_ptr,
    uint64_t               n_words,
    uint32_t               pass_index,
    uint64_t               global_word_base
) {
    uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = gid; i < n_words; i += stride) {
        uint32_t pat = vram_pattern(pass_index, global_word_base + i);
        __builtin_nontemporal_store(pat, slab_ptr + i);
    }
}

extern "C" __global__ void prl_vram_check_verify(
    const uint32_t* __restrict__ slab_ptr,
    uint64_t                     n_words,
    uint32_t                     pass_index,
    uint64_t                     global_word_base,
    uint32_t*       __restrict__ bad_block_flags,
    uint32_t                     slab_index
) {
    uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_errors = 0u;
    for (uint64_t i = gid; i < n_words; i += stride) {
        uint32_t expected = vram_pattern(pass_index, global_word_base + i);
        uint32_t got = __builtin_nontemporal_load(slab_ptr + i);
        if (got != expected) {
            ++local_errors;
        }
    }
    if (local_errors != 0u) {
        atomicAdd(&bad_block_flags[slab_index], local_errors);
    }
}
