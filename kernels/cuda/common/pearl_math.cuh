// Clean-room PearlHash / NoisyGEMM mathematical constants, low-rank noise primitives,
// jackpot transcript hashing, little-endian U256 bound comparison, PTX cache-bypass helpers,
// and host/device HitRecord ABI.
// Exact bit-for-bit mirror of `kernels/hip/common/pearl_math.h` and `pow_ref.rs`.
#ifndef TOMINER_CUDA_PEARL_MATH_CUH
#define TOMINER_CUDA_PEARL_MATH_CUH

#include <stdint.h>
#include "common/blake3_device.cuh"

namespace tominer {
namespace pearl {

// Padded 32-byte seed labels ("A_tensor\0..." and "B_tensor\0...") as 8 little-endian u32 words.
static __device__ constexpr uint32_t SEED_LABEL_A_WORDS[8] = {
    0x65745F41u, 0x726F736Eu, 0u, 0u, 0u, 0u, 0u, 0u
};
static __device__ constexpr uint32_t SEED_LABEL_B_WORDS[8] = {
    0x65745F42u, 0x726F736Eu, 0u, 0u, 0u, 0u, 0u, 0u
};

__device__ __forceinline__ uint32_t rotl32(uint32_t v, uint32_t s) {
    s &= 31u;
    return s ? ((v << s) | (v >> (32u - s))) : v;
}

__device__ __forceinline__ uint32_t mul_hi_u32(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

// Kept for `vram_check.cu` non-temporal DRAM pattern stress testing.
__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint32_t shfl_xor_u32(uint32_t mask, uint32_t val, int lane_mask) {
#if defined(__CUDA_ARCH__)
    uint32_t ret;
    asm volatile(
        "shfl.sync.bfly.b32 %0, %1, %2, 31, %3;"
        : "=r"(ret)
        : "r"(val), "r"(lane_mask), "r"(mask)
    );
    return ret;
#else
    (void)mask;
    (void)lane_mask;
    return val;
#endif
}

__device__ __forceinline__ void sync_warp(uint32_t mask = 0xFFFFFFFFu) {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.warp.sync %0;" :: "r"(mask) : "memory");
#else
    (void)mask;
#endif
}

// Keyed BLAKE3 block generator matching `pow_ref::get_random_hash`.
__device__ __forceinline__ void get_random_hash_words(
    uint32_t       index,
    uint32_t       is_b,
    const uint32_t key_words[8],
    uint32_t       prepend_index,
    uint32_t       out_words[8]
) {
    uint32_t msg_words[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        msg_words[i] = 0u;
    }
    msg_words[prepend_index] = 1u + index;
    msg_words[8] = is_b ? SEED_LABEL_B_WORDS[0] : SEED_LABEL_A_WORDS[0];
    msg_words[9] = SEED_LABEL_A_WORDS[1];
    #pragma unroll
    for (uint32_t i = 10u; i < 16u; ++i) {
        msg_words[i] = 0u;
    }
    blake3::blake3_keyed_64b(key_words, msg_words, out_words);
}

// Little-endian U256 comparison: returns true iff U256(hash_words) <= U256(bound_le_words).
__device__ __forceinline__ bool meets_bound_le(
    const uint32_t hash_words[8],
    const uint32_t bound_le_words[8]
) {
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (hash_words[i] < bound_le_words[i]) {
            return true;
        }
        if (hash_words[i] > bound_le_words[i]) {
            return false;
        }
    }
    return true;
}

// Cache-volatile global load bypassing L1 for host-pinned cancel_epoch / DRAM verify.
__device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    asm volatile("ld.global.cv.u32 %0, [%1];\n" : "=r"(val) : "l"(ptr));
    return val;
#else
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

// Write-through global store bypassing L1 for physical DRAM stress verification.
__device__ __forceinline__ void st_global_wt_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

// Host/device shared hit record appended atomically to the pinned hit ring.
// `ticket_digest` holds the 32-byte `hash_jackpot`; `sample_words` holds `jackpot_msg[0..8]`.
struct alignas(8) HitRecord {
    uint64_t nonce;
    uint32_t tile_row;
    uint32_t tile_col;
    uint8_t  ticket_digest[32];
    int32_t  sample_words[8];
    uint64_t job_gen;
    uint64_t _pad;
};

static_assert(sizeof(HitRecord) == 96, "HitRecord must be exactly 96 bytes");
static_assert(alignof(HitRecord) == 8, "HitRecord must be 8-byte aligned");

// Hashes a tile's 16-word `jackpot_msg` under `a_noise_seed_words`, tests `bound_le_words`,
// and atomically appends a `HitRecord` if the bound is satisfied.
__device__ __forceinline__ void jackpot_hash_check_and_emit(
    const uint32_t               a_noise_seed_words[8],
    const uint32_t               bound_le_words[8],
    const uint32_t               jackpot_msg[16],
    uint64_t                     nonce,
    uint32_t                     tile_row,
    uint32_t                     tile_col,
    uint64_t                     job_gen,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    uint32_t hash_words[8];
    blake3::blake3_keyed_64b(a_noise_seed_words, jackpot_msg, hash_words);

    if (meets_bound_le(hash_words, bound_le_words)) {
        uint32_t slot = atomicAdd(hit_count_ptr, 1u);
        if (slot < hit_ring_cap) {
            HitRecord& rec = hit_ring[slot];
            rec.nonce = nonce;
            rec.tile_row = tile_row;
            rec.tile_col = tile_col;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                blake3::store_le32(rec.ticket_digest + (i << 2), hash_words[i]);
                rec.sample_words[i] = static_cast<int32_t>(jackpot_msg[i]);
            }
            rec.job_gen = job_gen;
            rec._pad = 0ull;
        }
    }
}

}  // namespace pearl
}  // namespace tominer

#endif  // TOMINER_CUDA_PEARL_MATH_CUH
