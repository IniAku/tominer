// Clean-room NVIDIA CUDA GPU BLAKE3 solver for Pearl Stratum `pearl.challenge` anti-bot PoW.
// Cooperative cancellation via host-mapped cancel_flag (ld.global.cv.u32) and early exit on found_flag.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/pearl_math.cuh"

using namespace tominer::blake3;
using tominer::pearl::ld_global_cv_u32;

__device__ __forceinline__ bool meets_leading_zero_bits(
    const uint8_t hash[32],
    uint32_t difficulty
) {
    uint32_t full_bytes = difficulty >> 3;
    uint32_t rem_bits = difficulty & 7u;
    for (uint32_t i = 0; i < full_bytes && i < 32u; ++i) {
        if (hash[i] != 0u) {
            return false;
        }
    }
    if (rem_bits > 0u && full_bytes < 32u) {
        uint8_t mask = static_cast<uint8_t>(0xFFu << (8u - rem_bits));
        if ((hash[full_bytes] & mask) != 0u) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void prl_challenge_blake3_search(
    const uint8_t*  __restrict__ seed,
    uint32_t                     seed_len,
    uint32_t                     difficulty,
    uint64_t                     nonce_start,
    uint64_t                     nonces_per_thread,
    const uint32_t* __restrict__ cancel_flag,
    uint32_t*       __restrict__ found_flag,
    uint64_t*       __restrict__ out_nonce,
    uint8_t*        __restrict__ out_hash
) {
    if (seed_len == 0u || seed_len > 256u || difficulty > 256u) {
        return;
    }

    __shared__ uint8_t s_seed[256];
    for (uint32_t i = threadIdx.x; i < seed_len; i += blockDim.x) {
        s_seed[i] = seed[i];
    }
    __syncthreads();

    uint8_t msg[264];
    for (uint32_t i = 0; i < seed_len; ++i) {
        msg[i] = s_seed[i];
    }

    uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t my_start = nonce_start + gid * nonces_per_thread;
    uint32_t total_len = seed_len + 8u;

    for (uint64_t i = 0; i < nonces_per_thread; ++i) {
        if ((i & 63ull) == 0ull) {
            if (cancel_flag != nullptr && ld_global_cv_u32(cancel_flag) != 0u) {
                return;
            }
            if (ld_global_cv_u32(found_flag) != 0u) {
                return;
            }
        }

        uint64_t nonce = my_start + i;
        store_le64(msg + seed_len, nonce);

        uint8_t digest[32];
        blake3_hash_unkeyed_short(msg, total_len, digest);

        if (meets_leading_zero_bits(digest, difficulty)) {
            if (atomicExch(found_flag, 1u) == 0u) {
                *out_nonce = nonce;
                #pragma unroll
                for (uint32_t b = 0; b < 32u; ++b) {
                    out_hash[b] = digest[b];
                }
            }
            return;
        }
    }
}
