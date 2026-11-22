// Clean-room PearlHash / NoisyGEMM mathematical constants, noise mixer,
// target comparison, and host/device HitRecord ABI.
#ifndef TOMINER_HIP_PEARL_MATH_H
#define TOMINER_HIP_PEARL_MATH_H

#include <stdint.h>
#include "common/blake3_device.h"

namespace tominer {
namespace pearl {

// "TOMINER-PEARL-JOB-DOMAIN-V1\0\0\0\0\0" as 8 little-endian u32 words.
static constexpr uint32_t KEY_PEARL_JOB_DOMAIN_WORDS[8] = {
    0x494D4F54u, 0x2D52454Eu, 0x52414550u, 0x4F4A2D4Cu,
    0x4F442D42u, 0x4E49414Du, 0x0031562Du, 0x00000000u
};

// "TOMINER-PEARL-TICKET-DIGEST-V1\0\0" as 8 little-endian u32 words.
static constexpr uint32_t KEY_PEARL_TICKET_DOMAIN_WORDS[8] = {
    0x494D4F54u, 0x2D52454Eu, 0x52414550u, 0x49542D4Cu,
    0x54454B43u, 0x4749442Du, 0x2D545345u, 0x00003156u
};

// Quantize raw byte to signed int7 in [-64, 63].
__device__ __forceinline__ int8_t quantize_int7(uint8_t b) {
    return static_cast<int8_t>(static_cast<int32_t>(b & 0x7Fu) - 64);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, uint32_t s) {
    s &= 31u;
    return s ? ((v << s) | (v >> (32u - s))) : v;
}

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ int32_t pearl_noise32(
    const uint32_t s[8],
    uint32_t row,
    uint32_t col
) {
    uint32_t x = s[0]
               ^ (row * 0x9E3779B1u)
               ^ (col * 0x85EBCA77u)
               ^ rotl32(s[1], row)
               ^ rotl32(s[2], col);
    return static_cast<int32_t>(mix32(x));
}

// Compute per-nonce seed S_nu (8 LE u32 words) from K_job, nonce, and geometry.
__device__ __forceinline__ void compute_nonce_seed(
    const uint32_t k_job_words[8],
    uint64_t nonce,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t rank,
    uint32_t out_s_nu[8]
) {
    uint8_t msg[24];
    blake3::store_le64(msg + 0,  nonce);
    blake3::store_le32(msg + 8,  m);
    blake3::store_le32(msg + 12, n);
    blake3::store_le32(msg + 16, k);
    blake3::store_le32(msg + 20, rank);

    uint8_t digest[32];
    blake3::blake3_keyed_hash_short(k_job_words, msg, 24u, digest);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_s_nu[i] = blake3::load_le32(digest + (i << 2));
    }
}

// Big-endian lexicographic comparison: returns true iff digest <= target_be.
__device__ __forceinline__ bool meets_target_be(
    const uint8_t digest[32],
    const uint8_t target_be[32]
) {
    for (uint32_t i = 0; i < 32u; ++i) {
        if (digest[i] < target_be[i]) {
            return true;
        }
        if (digest[i] > target_be[i]) {
            return false;
        }
    }
    return true;
}

// Host/device shared hit record appended atomically to the pinned hit ring.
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

}  // namespace pearl
}  // namespace tominer

#endif  // TOMINER_HIP_PEARL_MATH_H
