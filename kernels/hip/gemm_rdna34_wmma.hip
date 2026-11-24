// Clean-room AMD RDNA3 (`gfx11xx`) & RDNA4 (`gfx12xx`) High-AI INT8 WMMA NoisyGEMM Kernels.
//
// Compiled offline:
// - Wave32 TU (`-mno-wavefrontsize64 -DPRL_RDNA_WMMA=1`):
//   * `prl_gemm_rdna34_wmma_slice` (19-arg ABI):
//     - RDNA3 (`gfx11xx`): `128x128` macro-tile (`16x16`, `8x16`, `8x32`) / `128x96` (`16x12`),
//       double-buffered `24 KiB` LDS (1 barrier/K=32), M-major `GROUP_N = 4` CTA swizzle.
//     - RDNA4 (`gfx12xx`): `128x256` macro-tile (`16x16`, `8x16`, `8x32`) / `128x192` (`16x12`),
//       double-buffered `36 KiB` LDS (1 barrier/K=32), M-major `GROUP_N = 4` CTA swizzle.
//     - Native `16x16`, `8x16`, `8x32`, `16x12` fast paths (zero scalar fallback when launched
//       with macro-tile grid dims) + generic `sudot4` fallback for extended shapes.
//   * `prl_gemm_rdna4_wmma_lean_slice` (`gfx1200`/`gfx1201` Variant A):
//     - Wave32, `128` threads/WG (`4` waves), lean `<= 4 KiB` LDS (`2.1 KiB`), K-major pre-packed
//       `B` via coalesced `global_load_b64`, `v_wmma_i32_16x16x16_iu8_w32_gfx12`,
//       `v_xor3_b32` + `v_alignbit_b32` epilogue.
// - Wave64 TU (`-mwavefrontsize64 -DPRL_RDNA_WMMA=1 -DPRL_RDNA4_WAVE64=1`, linked with Wave32 TU
//   into the single `amd-gfx120{0,1}-gemm-wmma-v1` HSACO):
//   * `prl_gemm_rdna4_wmma_wave64_slice` (`gfx1200`/`gfx1201` Variant B):
//     - Wave64, `512` threads/WG (`8` Wave64s), `54 KiB` (`<= 64 KiB`) double-buffered `K=64` LDS,
//       wide `128x256` (`16x16`/`8x16`/`8x32`) & `128x192` (`16x12`) macro-tile, GFX12 split
//       barriers (`__builtin_amdgcn_s_barrier_signal` / `__builtin_amdgcn_s_barrier_wait` guarded
//       under `#if defined(__gfx1200__) || defined(__gfx1201__)` with `__syncthreads()` fallback).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "common/blake3_device.h"
#include "common/pearl_math.h"

using namespace tominer::blake3;
using namespace tominer::pearl;

typedef int32_t int32x2_t __attribute__((ext_vector_type(2)));
typedef int32_t int32x4_t __attribute__((ext_vector_type(4)));
typedef int32_t int32x8_t __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx120__) || defined(__gfx12__)
#define PRL_TARGET_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx11__)
#define PRL_TARGET_GFX11 1
#else
#error "gemm_rdna34_wmma.hip requires an AMD RDNA3 (gfx11xx) or RDNA4 (gfx12xx) target"
#endif

__device__ __forceinline__ int32_t prl_sudot4_nowrap(int32_t a4, int32_t b4, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, a4, true, b4, acc, false);
}

__device__ __forceinline__ void prl_swizzle_cta_mn(
    uint32_t& out_tile_m,
    uint32_t& out_tile_n
) {
    uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr uint32_t GROUP_N = 4u;
    uint32_t group_size = gridDim.y * GROUP_N;
    uint32_t group_id   = bid / group_size;
    uint32_t first_n    = group_id * GROUP_N;
    uint32_t group_n_w  = (first_n + GROUP_N <= gridDim.x) ? GROUP_N : (gridDim.x - first_n);
    uint32_t in_group   = bid - group_id * group_size;
    out_tile_n          = first_n + (in_group % group_n_w);
    out_tile_m          = in_group / group_n_w;
}

__device__ __forceinline__ uint32_t fold_i32x8(int32x8_t v) {
    return xor_fold8_u32(
        static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]),
        static_cast<uint32_t>(v[2]), static_cast<uint32_t>(v[3]),
        static_cast<uint32_t>(v[4]), static_cast<uint32_t>(v[5]),
        static_cast<uint32_t>(v[6]), static_cast<uint32_t>(v[7])
    );
}

__device__ __forceinline__ uint32_t fold_i32x4(int32x4_t v) {
    return xor_fold4_u32(
        static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]),
        static_cast<uint32_t>(v[2]), static_cast<uint32_t>(v[3])
    );
}

__device__ __forceinline__ uint32_t prl_xor3_hw(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("v_xor3_b32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}

// 4-way interleaved `v_xor3_b32` reduction of 128 `int32` accumulators (`8 x 2 x int32x8_t`)
// 4-way interleaved `v_xor3_b32` reduction of 128 `int32` accumulators (`8 x 2 x int32x8_t`)
// with ZERO `s_delay_alu` dependency stalls (`63` `v_xor3_b32` + `1` final XOR).
__device__ __forceinline__ uint32_t fold_128_rdna3_4way(const int32x8_t acc[8][2]) {
    uint32_t w[128];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        #pragma unroll
        for (uint32_t n = 0u; n < 2u; ++n) {
            uint32_t base = (m * 2u + n) * 8u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                w[base + i] = static_cast<uint32_t>(acc[m][n][i]);
            }
        }
    }
    uint32_t x0 = prl_xor3_hw(w[0], w[1], w[2]);
    uint32_t x1 = prl_xor3_hw(w[3], w[4], w[5]);
    uint32_t x2 = prl_xor3_hw(w[6], w[7], w[8]);
    uint32_t x3 = prl_xor3_hw(w[9], w[10], w[11]);
    #pragma unroll
    for (uint32_t p = 0u; p < 58u; ++p) {
        uint32_t a = w[12u + 2u * p];
        uint32_t b = w[12u + 2u * p + 1u];
        uint32_t lane4 = p & 3u;
        if (lane4 == 0u)      { x0 = prl_xor3_hw(x0, a, b); }
        else if (lane4 == 1u) { x1 = prl_xor3_hw(x1, a, b); }
        else if (lane4 == 2u) { x2 = prl_xor3_hw(x2, a, b); }
        else                  { x3 = prl_xor3_hw(x3, a, b); }
    }
    x0 = prl_xor3_hw(x0, x1, x2);
    return x0 ^ x3;
}

// 4-way interleaved `v_xor3_b32` reduction of 128 `int32` accumulators (`8 x 4 x int32x4_t`)
// plus `init_word` (`rotl32(old_jp, 13)`) in exactly `64` `v_xor3_b32` with ZERO `s_delay_alu`.
__device__ __forceinline__ uint32_t fold_128_rdna4_4way_with_init(
    const int32x4_t acc[8][4],
    uint32_t        init_word
) {
    uint32_t w[128];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            uint32_t base = (m * 4u + n) * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                w[base + i] = static_cast<uint32_t>(acc[m][n][i]);
            }
        }
    }
    uint32_t x0 = prl_xor3_hw(w[0], w[1], w[2]);
    uint32_t x1 = prl_xor3_hw(w[3], w[4], w[5]);
    uint32_t x2 = prl_xor3_hw(w[6], w[7], w[8]);
    uint32_t x3 = prl_xor3_hw(w[9], w[10], w[11]);
    #pragma unroll
    for (uint32_t p = 0u; p < 58u; ++p) {
        uint32_t a = w[12u + 2u * p];
        uint32_t b = w[12u + 2u * p + 1u];
        uint32_t lane4 = p & 3u;
        if (lane4 == 0u)      { x0 = prl_xor3_hw(x0, a, b); }
        else if (lane4 == 1u) { x1 = prl_xor3_hw(x1, a, b); }
        else if (lane4 == 2u) { x2 = prl_xor3_hw(x2, a, b); }
        else                  { x3 = prl_xor3_hw(x3, a, b); }
    }
    x0 = prl_xor3_hw(x0, x1, x2);
    return prl_xor3_hw(x0, x3, init_word);
}

using prl_global_i8_t = const int8_t __attribute__((address_space(1)));
using prl_global_u4_t = const uint4 __attribute__((address_space(1)));

__device__ __forceinline__ prl_global_i8_t* prl_uniform_global_ptr(const int8_t* p) {
    uint64_t bits = reinterpret_cast<uint64_t>(p);
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits >> 32));
    return reinterpret_cast<prl_global_i8_t*>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)
    );
}

__device__ __forceinline__ prl_global_i8_t* prl_advance_global_ptr(
    prl_global_i8_t* p,
    uint64_t         byte_delta
) {
    uint64_t bits = reinterpret_cast<uint64_t>(p) + byte_delta;
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits >> 32));
    return reinterpret_cast<prl_global_i8_t*>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)
    );
}

// Compiler-tracked `global_load_b128` via `address_space(1)` (SGPR base + 32-bit VGPR index +
// immediate byte offset). Keeping `v_u4_idx` 32-bit (not 64-bit) enables AMDGPU `saddr` mode:
// `global_load_b128 dst, voff, s[base] offset:imm_bytes` with `0` `v_add_co` and full
// `SIInsertWaitcnts` dependency tracking!
__device__ __forceinline__ uint4 prl_gload_b128(
    prl_global_i8_t* s_base,
    uint32_t         v_u4_idx,
    uint32_t         imm_bytes
) {
    return reinterpret_cast<prl_global_u4_t*>(s_base + imm_bytes)[v_u4_idx];
}

__device__ __forceinline__ int32x4_t prl_gload_i32x4(
    prl_global_i8_t* s_base,
    uint32_t         v_u4_idx,
    uint32_t         imm_bytes
) {
    uint4 v = prl_gload_b128(s_base, v_u4_idx, imm_bytes);
    return int32x4_t{
        static_cast<int32_t>(v.x), static_cast<int32_t>(v.y),
        static_cast<int32_t>(v.z), static_cast<int32_t>(v.w)
    };
}

// 4-way interleaved `v_xor3_b32` reduction of 128 `int32` accumulators (`8 x 2 x int32x8_t`)
// plus `init_word` (`rotl32(old_jp, 13)`) in exactly `64` `v_xor3_b32` with ZERO `s_delay_alu`.
__device__ __forceinline__ uint32_t fold_128_rdna3_4way_with_init(
    const int32x8_t acc[8][2],
    uint32_t        init_word
) {
    uint32_t w[128];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        #pragma unroll
        for (uint32_t n = 0u; n < 2u; ++n) {
            uint32_t base = (m * 2u + n) * 8u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                w[base + i] = static_cast<uint32_t>(acc[m][n][i]);
            }
        }
    }
    uint32_t x0 = prl_xor3_hw(w[0], w[1], w[2]);
    uint32_t x1 = prl_xor3_hw(w[3], w[4], w[5]);
    uint32_t x2 = prl_xor3_hw(w[6], w[7], w[8]);
    uint32_t x3 = prl_xor3_hw(w[9], w[10], w[11]);
    #pragma unroll
    for (uint32_t p = 0u; p < 58u; ++p) {
        uint32_t a = w[12u + 2u * p];
        uint32_t b = w[12u + 2u * p + 1u];
        uint32_t lane4 = p & 3u;
        if (lane4 == 0u)      { x0 = prl_xor3_hw(x0, a, b); }
        else if (lane4 == 1u) { x1 = prl_xor3_hw(x1, a, b); }
        else if (lane4 == 2u) { x2 = prl_xor3_hw(x2, a, b); }
        else                  { x3 = prl_xor3_hw(x3, a, b); }
    }
    x0 = prl_xor3_hw(x0, x1, x2);
    return prl_xor3_hw(x0, x3, init_word);
}

using prl_global_u8_t  = const uint8_t  __attribute__((address_space(1)));
using prl_global_u32_t = const uint32_t __attribute__((address_space(1)));
using prl_global_u2_t  = const uint2    __attribute__((address_space(1)));

__device__ __forceinline__ prl_global_u8_t* prl_uniform_global_u8_ptr(const void* p) {
    uint64_t bits = reinterpret_cast<uint64_t>(p);
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits >> 32));
    return reinterpret_cast<prl_global_u8_t*>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)
    );
}

__device__ __forceinline__ prl_global_u8_t* prl_advance_global_u8_ptr(
    prl_global_u8_t* p,
    uint64_t         byte_delta
) {
    uint64_t bits = reinterpret_cast<uint64_t>(p) + byte_delta;
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(bits >> 32));
    return reinterpret_cast<prl_global_u8_t*>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)
    );
}

__device__ __forceinline__ uint32_t prl_gload_u32_boff(
    prl_global_u8_t* s_base,
    uint32_t         v_byte_off
) {
    return *reinterpret_cast<prl_global_u32_t*>(s_base + v_byte_off);
}

__device__ __forceinline__ uint2 prl_gload_u2(
    prl_global_u8_t* s_base,
    uint32_t         v_u2_idx,
    uint32_t         imm_bytes
) {
    return reinterpret_cast<prl_global_u2_t*>(s_base + imm_bytes)[v_u2_idx];
}

__device__ __forceinline__ uint32_t prl_lds_load_u32_boff(
    const void* lds_base_ptr,
    uint32_t    byte_off
) {
    return *reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(lds_base_ptr) + byte_off
    );
}

__device__ __forceinline__ uint32_t prl_and_or_u32(
    uint32_t val,
    uint32_t mask,
    uint32_t or_val
) {
    uint32_t out;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(out) : "v"(val), "i"(mask), "v"(or_val));
    return out;
}

__device__ __forceinline__ uint32_t prl_sgpr_const_u32(uint32_t val) {
    uint32_t r;
    asm("s_mov_b32 %0, %1" : "=s"(r) : "i"(val));
    return r;
}

// SWAR `+63` unsigned `[0..63]` difference across 4 packed bytes:
//   `63 + p - q == p + (q ^ 63)` in `[0, 126]` -> ZERO carry/borrow, single `v_xad_u32`!
__device__ __forceinline__ uint32_t prl_swar_diff_plus63(
    uint32_t u_pos,
    uint32_t u_neg,
    uint32_t s_c3f
) {
    uint32_t out;
    asm("v_xad_u32 %0, %1, %2, %3" : "=v"(out) : "s"(s_c3f), "v"(u_neg), "v"(u_pos));
    return out;
}

__device__ __forceinline__ uint4 prl_transpose_4x4_bytes(
    uint32_t d0,
    uint32_t d1,
    uint32_t d2,
    uint32_t d3
) {
    uint32_t t0 = __builtin_amdgcn_perm(d1, d0, 0x05010400u);
    uint32_t t1 = __builtin_amdgcn_perm(d1, d0, 0x07030602u);
    uint32_t t2 = __builtin_amdgcn_perm(d3, d2, 0x05010400u);
    uint32_t t3 = __builtin_amdgcn_perm(d3, d2, 0x07030602u);
    uint4 out;
    out.x = __builtin_amdgcn_perm(t2, t0, 0x05040100u);
    out.y = __builtin_amdgcn_perm(t2, t0, 0x07060302u);
    out.z = __builtin_amdgcn_perm(t3, t1, 0x05040100u);
    out.w = __builtin_amdgcn_perm(t3, t1, 0x07060302u);
    return out;
}

__device__ __forceinline__ uint32_t prl_rotr32_b3(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

__device__ __forceinline__ void prl_blake3_g_compact(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t mx, uint32_t my
) {
    a = a + b + mx; d = prl_rotr32_b3(d ^ a, 16u);
    c = c + d;      b = prl_rotr32_b3(b ^ c, 12u);
    a = a + b + my; d = prl_rotr32_b3(d ^ a, 8u);
    c = c + d;      b = prl_rotr32_b3(b ^ c, 7u);
}

// Compact rolled 7-round keyed BLAKE3 epilogue (~1 KiB vs ~5 KiB unrolled) so hot loop + epilogue
// stay comfortably inside the 32 KiB L0 I$ (0 I$ thrashing).
__device__ __forceinline__ void prl_jackpot_hash_check_and_emit_compact(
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
    uint32_t m[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        m[i] = jackpot_msg[i];
    }
    uint32_t s[16] = {
        a_noise_seed_words[0], a_noise_seed_words[1], a_noise_seed_words[2], a_noise_seed_words[3],
        a_noise_seed_words[4], a_noise_seed_words[5], a_noise_seed_words[6], a_noise_seed_words[7],
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0u, 0u, 64u, (1u | 2u | 8u | 16u)
    };
    #pragma nounroll
    for (uint32_t r = 0u; r < 7u; ++r) {
        prl_blake3_g_compact(s[0], s[4], s[8],  s[12], m[0],  m[1]);
        prl_blake3_g_compact(s[1], s[5], s[9],  s[13], m[2],  m[3]);
        prl_blake3_g_compact(s[2], s[6], s[10], s[14], m[4],  m[5]);
        prl_blake3_g_compact(s[3], s[7], s[11], s[15], m[6],  m[7]);
        prl_blake3_g_compact(s[0], s[5], s[10], s[15], m[8],  m[9]);
        prl_blake3_g_compact(s[1], s[6], s[11], s[12], m[10], m[11]);
        prl_blake3_g_compact(s[2], s[7], s[8],  s[13], m[12], m[13]);
        prl_blake3_g_compact(s[3], s[4], s[9],  s[14], m[14], m[15]);
        if (r < 6u) {
            uint32_t t[16] = {
                m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
                m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]
            };
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                m[i] = t[i];
            }
        }
    }
    uint32_t hash_words[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        hash_words[i] = s[i] ^ s[i + 8u];
    }
    if (meets_bound_le(hash_words, bound_le_words)) {
        uint32_t slot = atomicAdd(hit_count_ptr, 1u);
        if (slot < hit_ring_cap) {
            HitRecord& rec = hit_ring[slot];
            rec.nonce    = nonce;
            rec.tile_row = tile_row;
            rec.tile_col = tile_col;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                tominer::blake3::store_le32(rec.ticket_digest + (i << 2), hash_words[i]);
                rec.sample_words[i] = static_cast<int32_t>(jackpot_msg[i]);
            }
            rec.job_gen = job_gen;
            rec._pad    = 0ull;
        }
    }
}

// =============================================================================
// WAVE32 TRANSLATION UNIT (RDNA3 `gfx11xx` + RDNA4 `gfx12xx` Standard & Lean)
// =============================================================================
#ifndef PRL_RDNA4_WAVE64

__device__ __forceinline__ uint32_t wave32_xor_reduce_u32(uint32_t x) {
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 16);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 8);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 4);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
    return x;
}

__device__ __forceinline__ uint32_t wave16_xor_reduce_u32(uint32_t x) {
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 8);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 4);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
    return x;
}

__device__ __forceinline__ uint32_t wave32_xor_reduce_i32x8(int32x8_t acc) {
    return wave32_xor_reduce_u32(fold_i32x8(acc));
}

// Reduces top (`rows 0..7`) and bottom (`rows 8..15`) 8x16 sub-tiles of a `16x16` WMMA tile.
// On GFX11, `acc[0..3]` are rows `0..7` (even/odd across halves) and `acc[4..7]` are rows `8..15`.
// On GFX12, `half == 0` holds all 8 rows `0..7` in `acc[0..7]` and `half == 1` holds rows `8..15`.
__device__ __forceinline__ void wave32_xor_reduce_8x16_pair(
    int32x8_t acc,
    uint32_t& out_top,
    uint32_t& out_bot
) {
#if defined(PRL_TARGET_GFX12)
    uint32_t half_x = wave16_xor_reduce_u32(fold_i32x8(acc));
    out_top = half_x;
    out_bot = half_x;
#else
    uint32_t lo = xor_fold4_u32(
        static_cast<uint32_t>(acc[0]), static_cast<uint32_t>(acc[1]),
        static_cast<uint32_t>(acc[2]), static_cast<uint32_t>(acc[3])
    );
    uint32_t hi = xor_fold4_u32(
        static_cast<uint32_t>(acc[4]), static_cast<uint32_t>(acc[5]),
        static_cast<uint32_t>(acc[6]), static_cast<uint32_t>(acc[7])
    );
    out_top = wave32_xor_reduce_u32(lo);
    out_bot = wave32_xor_reduce_u32(hi);
#endif
}

// Reduces three adjacent `16x16` WMMA tiles (`48` cols) into four exact `16x12` Pearl tiles
// using `lane16 = lane & 15` column ownership (identical across GFX11 and GFX12 Wave32).
__device__ __forceinline__ void wave32_xor_reduce_16x12_quad(
    int32x8_t acc0,
    int32x8_t acc1,
    int32x8_t acc2,
    uint32_t  lane16,
    uint32_t& out_t0,
    uint32_t& out_t1,
    uint32_t& out_t2,
    uint32_t& out_t3
) {
    uint32_t c0 = fold_i32x8(acc0);
    uint32_t c1 = fold_i32x8(acc1);
    uint32_t c2 = fold_i32x8(acc2);
    uint32_t p0 = (lane16 < 12u) ? c0 : 0u;
    uint32_t p1 = ((lane16 >= 12u) ? c0 : 0u) ^ ((lane16 < 8u) ? c1 : 0u);
    uint32_t p2 = ((lane16 >= 8u) ? c1 : 0u) ^ ((lane16 < 4u) ? c2 : 0u);
    uint32_t p3 = (lane16 >= 4u) ? c2 : 0u;
    out_t0 = wave32_xor_reduce_u32(p0);
    out_t1 = wave32_xor_reduce_u32(p1);
    out_t2 = wave32_xor_reduce_u32(p2);
    out_t3 = wave32_xor_reduce_u32(p3);
}

#if defined(PRL_TARGET_GFX12)
static constexpr uint32_t WMMA_MACRO_N     = 256u; // 128x256 macro-tile on RDNA4
static constexpr uint32_t WMMA_MACRO_N_12  = 192u; // 128x192 macro-tile for 16x12 on RDNA4
static constexpr uint32_t WAVE_N_TILES     = 8u;   // 2 M-tiles x 8 N-tiles = 16 WMMA tiles/wave
static constexpr uint32_t WAVE_N_TILES_12  = 6u;   // 2 M-tiles x 6 N-tiles = 12 WMMA tiles (16 16x12 tiles)
static constexpr uint32_t MAX_JP_SLOTS     = 256u;
#else
static constexpr uint32_t WMMA_MACRO_N     = 128u; // 128x128 macro-tile on RDNA3
static constexpr uint32_t WMMA_MACRO_N_12  = 96u;  // 128x96 macro-tile for 16x12 on RDNA3
static constexpr uint32_t WAVE_N_TILES     = 4u;   // 2 M-tiles x 4 N-tiles = 8 WMMA tiles/wave
static constexpr uint32_t WAVE_N_TILES_12  = 3u;   // 2 M-tiles x 3 N-tiles = 6 WMMA tiles (8 16x12 tiles)
static constexpr uint32_t MAX_JP_SLOTS     = 128u;
#endif

extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_rdna34_wmma_slice(
    const int8_t*   __restrict__ noise_a,
    const int8_t*   __restrict__ noise_b_t,
    const uint32_t* __restrict__ a_noise_seed_words,
    const uint32_t* __restrict__ bound_le_words,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     tile_h,
    uint32_t                     tile_w,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint64_t                     nonce,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    constexpr uint32_t K_CHUNK_BYTES = 32u;
    constexpr uint32_t K_PAD_WORDS   = 12u; // 8 active words (32 B) + 4 pad words (16 B aligned)
    constexpr uint32_t MAX_AB_ROWS   = 257u;
    constexpr uint32_t WMMA_MACRO_M  = 128u;
    constexpr uint32_t WAVE_M_TILES  = 2u;

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || k == 0u || rank == 0u) {
        return;
    }

    // Double-buffered static LDS: 24 KiB on RDNA3 (`128x128`), 36 KiB on RDNA4 (`128x256`).
    __shared__ alignas(16) union {
        struct {
            int32_t a[2][WMMA_MACRO_M][K_PAD_WORDS];
            int32_t b[2][WMMA_MACRO_N][K_PAD_WORDS];
        } macro;
        int32_t  gen_ab[MAX_AB_ROWS][K_PAD_WORDS];
        uint32_t jp[MAX_JP_SLOTS][16];
    } s_mem;

    __shared__ uint32_t s_seed_a[8];
    __shared__ uint32_t s_bound_le[8];
    __shared__ uint32_t s_cancelled;

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed_a[tid]   = a_noise_seed_words[tid];
        s_bound_le[tid] = bound_le_words[tid];
    }
    if (tid == 0u) {
        s_cancelled = 0u;
    }
    __syncthreads();

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }
    uint32_t rank_mask = rank - 1u;

    // Select macro-tile fast path for `16x16`, `8x16`, `8x32`, and `16x12`.
    uint32_t shape_mode = 0u; // 1 = 16x16, 2 = 8x16, 3 = 8x32, 4 = 16x12
    uint32_t macro_w    = WMMA_MACRO_N;
    if ((k & 31u) == 0u && (rank & 31u) == 0u) {
        if (tile_h == 16u && tile_w == 16u) {
            shape_mode = 1u;
            macro_w    = WMMA_MACRO_N;
        } else if (tile_h == 8u && tile_w == 16u) {
            uint32_t exp_gx = (n + WMMA_MACRO_N - 1u) / WMMA_MACRO_N;
            uint32_t exp_gy = (row_count + WMMA_MACRO_M - 1u) / WMMA_MACRO_M;
            if (gridDim.x == exp_gx && gridDim.y == exp_gy) {
                shape_mode = 2u;
                macro_w    = WMMA_MACRO_N;
            }
        } else if (tile_h == 8u && tile_w == 32u) {
            uint32_t exp_gx = (n + WMMA_MACRO_N - 1u) / WMMA_MACRO_N;
            uint32_t exp_gy = (row_count + WMMA_MACRO_M - 1u) / WMMA_MACRO_M;
            if (gridDim.x == exp_gx && gridDim.y == exp_gy) {
                shape_mode = 3u;
                macro_w    = WMMA_MACRO_N;
            }
        } else if (tile_h == 16u && tile_w == 12u) {
            uint32_t exp_gx = (n + WMMA_MACRO_N_12 - 1u) / WMMA_MACRO_N_12;
            uint32_t exp_gy = (row_count + WMMA_MACRO_M - 1u) / WMMA_MACRO_M;
            if (gridDim.x == exp_gx && gridDim.y == exp_gy) {
                shape_mode = 4u;
                macro_w    = WMMA_MACRO_N_12;
            }
        }
    }

    if (shape_mode != 0u) {
        uint32_t tile_m = 0u, tile_n = 0u;
        prl_swizzle_cta_mn(tile_m, tile_n);
        uint32_t macro_row_base = row_start + tile_m * WMMA_MACRO_M;
        uint32_t macro_col_base = tile_n * macro_w;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        uint32_t wave_id = tid >> 5;   // 0..7 (4 M-waves x 2 N-waves)
        uint32_t lane    = tid & 31u;  // 0..31
        uint32_t lane16  = lane & 15u; // 0..15
        uint32_t half    = lane >> 4;  // 0..1

        uint32_t wm_idx  = wave_id >> 1; // 0..3 (32 rows/wave = 2 M-tiles)
        uint32_t wn_idx  = wave_id & 1u; // 0..1 (half of macro_w)
        uint32_t a_row0  = (wm_idx << 5) + lane16;
        uint32_t a_row1  = a_row0 + 16u;
        uint32_t b_base  = wn_idx * ((shape_mode == 4u) ? (WAVE_N_TILES_12 << 4) : (WAVE_N_TILES << 4));

        // Coalesced global load mapping: `256` threads cover `128` A rows (`2` threads/row = 32 B)
        // plus `128` (RDNA3) or `256` (RDNA4) B cols (`1` or `2` passes of `uint4`).
        uint32_t ld_idx = tid >> 1; // 0..127
        uint32_t ld_v4  = tid & 1u; // 0..1 (16-byte half of K=32)

        uint32_t g_a_row = macro_row_base + ld_idx;
        bool     va      = (g_a_row < valid_rows_end);
        const int8_t* ptr_a = noise_a + static_cast<uint64_t>(g_a_row) * static_cast<uint64_t>(k) + (ld_v4 << 4);

        uint32_t g_b0    = macro_col_base + ld_idx;
        bool     vb0     = (ld_idx < macro_w) && (g_b0 < n);
        const int8_t* ptr_b0 = noise_b_t + static_cast<uint64_t>(g_b0) * static_cast<uint64_t>(k) + (ld_v4 << 4);

#if defined(PRL_TARGET_GFX12)
        uint32_t ld_b1   = ld_idx + 128u;
        uint32_t g_b1    = macro_col_base + ld_b1;
        bool     vb1     = (ld_b1 < macro_w) && (g_b1 < n);
        const int8_t* ptr_b1 = noise_b_t + static_cast<uint64_t>(g_b1) * static_cast<uint64_t>(k) + (ld_v4 << 4);
#endif

        auto load_gmem = [&](uint32_t k_off, uint4& ga, uint4& gb0, uint4& gb1) {
            ga  = va  ? *reinterpret_cast<const uint4*>(ptr_a  + k_off) : uint4{0u, 0u, 0u, 0u};
            gb0 = vb0 ? *reinterpret_cast<const uint4*>(ptr_b0 + k_off) : uint4{0u, 0u, 0u, 0u};
#if defined(PRL_TARGET_GFX12)
            gb1 = vb1 ? *reinterpret_cast<const uint4*>(ptr_b1 + k_off) : uint4{0u, 0u, 0u, 0u};
#else
            gb1 = uint4{0u, 0u, 0u, 0u};
#endif
        };

        auto store_smem = [&](uint32_t stage, const uint4& ga, const uint4& gb0, const uint4& gb1) {
            *reinterpret_cast<uint4*>(&s_mem.macro.a[stage][ld_idx][ld_v4 << 2]) = ga;
            *reinterpret_cast<uint4*>(&s_mem.macro.b[stage][ld_idx][ld_v4 << 2]) = gb0;
#if defined(PRL_TARGET_GFX12)
            *reinterpret_cast<uint4*>(&s_mem.macro.b[stage][ld_b1][ld_v4 << 2]) = gb1;
#else
            (void)gb1;
#endif
        };

        int32x8_t acc[WAVE_M_TILES][WAVE_N_TILES];
        #pragma unroll
        for (uint32_t m_i = 0u; m_i < WAVE_M_TILES; ++m_i) {
            #pragma unroll
            for (uint32_t n_i = 0u; n_i < WAVE_N_TILES; ++n_i) {
                acc[m_i][n_i] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        // Per-lane jackpot registers (`lane16` owns word `lane16` of each tile's 16-word message).
        // On GFX12, `half=0` owns top 8x16 and `half=1` owns bottom 8x16, so `WAVE_M_TILES * WAVE_N_TILES`
        // suffices for GFX12; on GFX11, `8x16` needs `2 * WAVE_M_TILES * WAVE_N_TILES` slots.
#if defined(PRL_TARGET_GFX12)
        constexpr uint32_t JP_REGS = WAVE_M_TILES * WAVE_N_TILES; // 16 regs/lane
#else
        constexpr uint32_t JP_REGS = 2u * WAVE_M_TILES * WAVE_N_TILES; // 16 regs/lane
#endif
        uint32_t my_jp[JP_REGS];
        #pragma unroll
        for (uint32_t i = 0u; i < JP_REGS; ++i) {
            my_jp[i] = 0u;
        }
        uint32_t slice_idx_mod16 = 0u;

        uint32_t num_chunks = k >> 5;
        uint4 ga, gb0, gb1;
        load_gmem(0u, ga, gb0, gb1);
        store_smem(0u, ga, gb0, gb1);
        __syncthreads();

        uint32_t cur_stage = 0u;
        for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
            uint32_t next_chunk = chunk + 1u;
            uint32_t next_stage = cur_stage ^ 1u;

            uint4 n_ga = {0u, 0u, 0u, 0u};
            uint4 n_gb0 = {0u, 0u, 0u, 0u};
            uint4 n_gb1 = {0u, 0u, 0u, 0u};
            if (next_chunk < num_chunks) {
                load_gmem(next_chunk << 5, n_ga, n_gb0, n_gb1);
            }

            uint32_t active_ntiles = (shape_mode == 4u) ? WAVE_N_TILES_12 : WAVE_N_TILES;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t k_w = ks << 2;
#if defined(PRL_TARGET_GFX12)
                uint32_t k_hw = k_w + (half << 1);
                int32x2_t a0 = *reinterpret_cast<const int32x2_t*>(&s_mem.macro.a[cur_stage][a_row0][k_hw]);
                int32x2_t a1 = *reinterpret_cast<const int32x2_t*>(&s_mem.macro.a[cur_stage][a_row1][k_hw]);
                #pragma unroll
                for (uint32_t n_i = 0u; n_i < WAVE_N_TILES; ++n_i) {
                    if (n_i < active_ntiles) {
                        uint32_t bc = b_base + (n_i << 4) + lane16;
                        int32x2_t bv = *reinterpret_cast<const int32x2_t*>(&s_mem.macro.b[cur_stage][bc][k_hw]);
                        acc[0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bv, acc[0][n_i], false);
                        acc[1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, bv, acc[1][n_i], false);
                    }
                }
#else
                int32x4_t a0 = *reinterpret_cast<const int32x4_t*>(&s_mem.macro.a[cur_stage][a_row0][k_w]);
                int32x4_t a1 = *reinterpret_cast<const int32x4_t*>(&s_mem.macro.a[cur_stage][a_row1][k_w]);
                #pragma unroll
                for (uint32_t n_i = 0u; n_i < WAVE_N_TILES; ++n_i) {
                    if (n_i < active_ntiles) {
                        uint32_t bc = b_base + (n_i << 4) + lane16;
                        int32x4_t bv = *reinterpret_cast<const int32x4_t*>(&s_mem.macro.b[cur_stage][bc][k_w]);
                        acc[0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bv, acc[0][n_i], false);
                        acc[1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bv, acc[1][n_i], false);
                    }
                }
#endif
            }

            uint32_t k_done = next_chunk << 5;
            if ((k_done & rank_mask) == 0u) {
                bool my_word = (lane16 == slice_idx_mod16);
                if (shape_mode == 1u) {
                    // `16x16`: 1 Pearl tile per WMMA tile.
                    #pragma unroll
                    for (uint32_t m_i = 0u; m_i < WAVE_M_TILES; ++m_i) {
                        #pragma unroll
                        for (uint32_t n_i = 0u; n_i < WAVE_N_TILES; ++n_i) {
                            uint32_t x = wave32_xor_reduce_i32x8(acc[m_i][n_i]);
                            if (my_word) {
                                uint32_t idx = m_i * WAVE_N_TILES + n_i;
                                my_jp[idx] = rotl32(my_jp[idx], 13u) ^ x;
                            }
                        }
                    }
                } else if (shape_mode == 2u) {
                    // `8x16`: 2 Pearl tiles (top + bottom) per WMMA tile.
                    #pragma unroll
                    for (uint32_t m_i = 0u; m_i < WAVE_M_TILES; ++m_i) {
                        #pragma unroll
                        for (uint32_t n_i = 0u; n_i < WAVE_N_TILES; ++n_i) {
                            uint32_t top_x = 0u, bot_x = 0u;
                            wave32_xor_reduce_8x16_pair(acc[m_i][n_i], top_x, bot_x);
                            if (my_word) {
#if defined(PRL_TARGET_GFX12)
                                uint32_t idx = m_i * WAVE_N_TILES + n_i;
                                my_jp[idx] = rotl32(my_jp[idx], 13u) ^ top_x;
#else
                                uint32_t base = (m_i * WAVE_N_TILES + n_i) << 1;
                                my_jp[base + 0u] = rotl32(my_jp[base + 0u], 13u) ^ top_x;
                                my_jp[base + 1u] = rotl32(my_jp[base + 1u], 13u) ^ bot_x;
#endif
                            }
                        }
                    }
                } else if (shape_mode == 3u) {
                    // `8x32`: pair adjacent N-tiles -> 2 Pearl tiles (top + bottom) per 16x32 pair.
                    #pragma unroll
                    for (uint32_t m_i = 0u; m_i < WAVE_M_TILES; ++m_i) {
                        #pragma unroll
                        for (uint32_t np = 0u; np < (WAVE_N_TILES >> 1); ++np) {
                            uint32_t t0 = 0u, b0 = 0u, t1 = 0u, b1 = 0u;
                            wave32_xor_reduce_8x16_pair(acc[m_i][np * 2u + 0u], t0, b0);
                            wave32_xor_reduce_8x16_pair(acc[m_i][np * 2u + 1u], t1, b1);
                            if (my_word) {
#if defined(PRL_TARGET_GFX12)
                                uint32_t idx = m_i * (WAVE_N_TILES >> 1) + np;
                                my_jp[idx] = rotl32(my_jp[idx], 13u) ^ (t0 ^ t1);
#else
                                uint32_t base = (m_i * (WAVE_N_TILES >> 1) + np) << 1;
                                my_jp[base + 0u] = rotl32(my_jp[base + 0u], 13u) ^ (t0 ^ t1);
                                my_jp[base + 1u] = rotl32(my_jp[base + 1u], 13u) ^ (b0 ^ b1);
#endif
                            }
                        }
                    }
                } else {
                    // `16x12`: every 3 WMMA tiles (`48` cols) yield 4 exact `16x12` Pearl tiles.
                    constexpr uint32_t N_GROUPS = WAVE_N_TILES_12 / 3u;
                    #pragma unroll
                    for (uint32_t m_i = 0u; m_i < WAVE_M_TILES; ++m_i) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < N_GROUPS; ++g) {
                            uint32_t x0, x1, x2, x3;
                            wave32_xor_reduce_16x12_quad(
                                acc[m_i][g * 3u + 0u],
                                acc[m_i][g * 3u + 1u],
                                acc[m_i][g * 3u + 2u],
                                lane16, x0, x1, x2, x3
                            );
                            if (my_word) {
                                uint32_t base = (m_i * N_GROUPS + g) << 2;
                                my_jp[base + 0u] = rotl32(my_jp[base + 0u], 13u) ^ x0;
                                my_jp[base + 1u] = rotl32(my_jp[base + 1u], 13u) ^ x1;
                                my_jp[base + 2u] = rotl32(my_jp[base + 2u], 13u) ^ x2;
                                my_jp[base + 3u] = rotl32(my_jp[base + 3u], 13u) ^ x3;
                            }
                        }
                    }
                }
                slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            }

            if (next_chunk < num_chunks) {
                store_smem(next_stage, n_ga, n_gb0, n_gb1);
                bool poll_cancel = ((chunk & 7u) == 0u) && (cancel_epoch_ptr != nullptr);
                if (poll_cancel && tid == 0u) {
                    uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
                __syncthreads();
                if (poll_cancel && s_cancelled != 0u) {
                    return;
                }
                cur_stage = next_stage;
            }
        }

        // Epilogue: spill jackpot messages into `s_mem.jp` and hash in parallel.
        __syncthreads();
        if (shape_mode == 1u) {
            constexpr uint32_t TILES_PER_WAVE = WAVE_M_TILES * WAVE_N_TILES;
            if (lane < 16u) {
                #pragma unroll
                for (uint32_t t = 0u; t < TILES_PER_WAVE; ++t) {
                    s_mem.jp[wave_id * TILES_PER_WAVE + t][lane] = my_jp[t];
                }
            }
            __syncthreads();
            constexpr uint32_t TOTAL_TILES = 8u * TILES_PER_WAVE;
            if (tid < TOTAL_TILES) {
                uint32_t tw  = tid / TILES_PER_WAVE;
                uint32_t loc = tid - tw * TILES_PER_WAVE;
                uint32_t m_i = loc / WAVE_N_TILES;
                uint32_t n_i = loc - m_i * WAVE_N_TILES;
                uint32_t ht_r = macro_row_base + (((tw >> 1) * WAVE_M_TILES + m_i) << 4);
                uint32_t ht_c = macro_col_base + (((tw & 1u) * WAVE_N_TILES + n_i) << 4);
                if (ht_r + 16u <= valid_rows_end && ht_c + 16u <= n) {
                    uint32_t jp_msg[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                    jackpot_hash_check_and_emit(
                        s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                        hit_ring, hit_count_ptr, hit_ring_cap
                    );
                }
            }
        } else if (shape_mode == 2u) {
            constexpr uint32_t TILES_PER_WAVE = 2u * WAVE_M_TILES * WAVE_N_TILES;
#if defined(PRL_TARGET_GFX12)
            // `half=0` writes top 8x16 (`*2+0`), `half=1` writes bottom 8x16 (`*2+1`).
            #pragma unroll
            for (uint32_t t = 0u; t < (WAVE_M_TILES * WAVE_N_TILES); ++t) {
                s_mem.jp[wave_id * TILES_PER_WAVE + (t << 1) + half][lane16] = my_jp[t];
            }
#else
            if (lane < 16u) {
                #pragma unroll
                for (uint32_t t = 0u; t < TILES_PER_WAVE; ++t) {
                    s_mem.jp[wave_id * TILES_PER_WAVE + t][lane] = my_jp[t];
                }
            }
#endif
            __syncthreads();
            constexpr uint32_t TOTAL_TILES = 8u * TILES_PER_WAVE; // 128 on RDNA3, 256 on RDNA4
            if (tid < TOTAL_TILES) {
                uint32_t tw   = tid / TILES_PER_WAVE;
                uint32_t loc  = tid - tw * TILES_PER_WAVE;
                uint32_t widx = loc >> 1;
                uint32_t sub  = loc & 1u;
                uint32_t m_i  = widx / WAVE_N_TILES;
                uint32_t n_i  = widx - m_i * WAVE_N_TILES;
                uint32_t ht_r = macro_row_base + (((tw >> 1) * WAVE_M_TILES + m_i) << 4) + (sub << 3);
                uint32_t ht_c = macro_col_base + (((tw & 1u) * WAVE_N_TILES + n_i) << 4);
                if (ht_r + 8u <= valid_rows_end && ht_c + 16u <= n) {
                    uint32_t jp_msg[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                    jackpot_hash_check_and_emit(
                        s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                        hit_ring, hit_count_ptr, hit_ring_cap
                    );
                }
            }
        } else if (shape_mode == 3u) {
            constexpr uint32_t N_PAIRS        = WAVE_N_TILES >> 1;
            constexpr uint32_t TILES_PER_WAVE = 2u * WAVE_M_TILES * N_PAIRS;
#if defined(PRL_TARGET_GFX12)
            #pragma unroll
            for (uint32_t t = 0u; t < (WAVE_M_TILES * N_PAIRS); ++t) {
                s_mem.jp[wave_id * TILES_PER_WAVE + (t << 1) + half][lane16] = my_jp[t];
            }
#else
            if (lane < 16u) {
                #pragma unroll
                for (uint32_t t = 0u; t < TILES_PER_WAVE; ++t) {
                    s_mem.jp[wave_id * TILES_PER_WAVE + t][lane] = my_jp[t];
                }
            }
#endif
            __syncthreads();
            constexpr uint32_t TOTAL_TILES = 8u * TILES_PER_WAVE; // 64 on RDNA3, 128 on RDNA4
            if (tid < TOTAL_TILES) {
                uint32_t tw   = tid / TILES_PER_WAVE;
                uint32_t loc  = tid - tw * TILES_PER_WAVE;
                uint32_t pidx = loc >> 1;
                uint32_t sub  = loc & 1u;
                uint32_t m_i  = pidx / N_PAIRS;
                uint32_t np   = pidx - m_i * N_PAIRS;
                uint32_t ht_r = macro_row_base + (((tw >> 1) * WAVE_M_TILES + m_i) << 4) + (sub << 3);
                uint32_t ht_c = macro_col_base + (((tw & 1u) * N_PAIRS + np) << 5);
                if (ht_r + 8u <= valid_rows_end && ht_c + 32u <= n) {
                    uint32_t jp_msg[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                    jackpot_hash_check_and_emit(
                        s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                        hit_ring, hit_count_ptr, hit_ring_cap
                    );
                }
            }
        } else {
            // `16x12`: 8 tiles/wave on RDNA3 (64 total), 16 tiles/wave on RDNA4 (128 total).
            constexpr uint32_t N_TILES_12_WAVE = (WAVE_N_TILES_12 / 3u) * 4u; // 4 on RDNA3, 8 on RDNA4
            constexpr uint32_t TILES_PER_WAVE  = WAVE_M_TILES * N_TILES_12_WAVE;
            if (lane < 16u) {
                #pragma unroll
                for (uint32_t t = 0u; t < TILES_PER_WAVE; ++t) {
                    s_mem.jp[wave_id * TILES_PER_WAVE + t][lane] = my_jp[t];
                }
            }
            __syncthreads();
            constexpr uint32_t TOTAL_TILES = 8u * TILES_PER_WAVE;
            if (tid < TOTAL_TILES) {
                uint32_t tw   = tid / TILES_PER_WAVE;
                uint32_t loc  = tid - tw * TILES_PER_WAVE;
                uint32_t m_i  = loc / N_TILES_12_WAVE;
                uint32_t n_12 = loc - m_i * N_TILES_12_WAVE;
                uint32_t ht_r = macro_row_base + (((tw >> 1) * WAVE_M_TILES + m_i) << 4);
                uint32_t ht_c = macro_col_base + ((tw & 1u) * N_TILES_12_WAVE + n_12) * 12u;
                if (ht_r + 16u <= valid_rows_end && ht_c + 12u <= n) {
                    uint32_t jp_msg[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                    jackpot_hash_check_and_emit(
                        s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                        hit_ring, hit_count_ptr, hit_ring_cap
                    );
                }
            }
        }
        return;
    }

    // Generic `sudot4` fallback for extended shapes (`2x64`, `1x256`, `256x1`) and legacy launches.
    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > valid_rows_end || col_base + tile_w > n) {
        return;
    }

    __shared__ int32_t  s_gen_c_tile[256];
    __shared__ uint32_t s_gen_jp[16];
    if (tid < 16u) {
        s_gen_jp[tid] = 0u;
    }
    __syncthreads();

    uint32_t tr = (tid < tile_cells) ? (tid / tile_w) : 0u;
    uint32_t tc = (tid < tile_cells) ? (tid - tr * tile_w) : 0u;
    int32_t acc = 0;
    uint32_t slice_idx_mod16 = 0u;

    uint32_t a_vecs_total  = tile_h * 2u;
    uint32_t ab_vecs_total = (tile_h + tile_w) * 2u;

    for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
        if ((k_base & 255u) == 0u && cancel_epoch_ptr != nullptr) {
            if (tid == 0u) {
                uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancelled != 0u) {
                return;
            }
        }

        for (uint32_t idx = tid; idx < ab_vecs_total; idx += blockDim.x) {
            if (idx < a_vecs_total) {
                uint32_t r = idx >> 1;
                uint32_t v = idx & 1u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    noise_a + static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(k) + k_base
                );
                *reinterpret_cast<uint4*>(&s_mem.gen_ab[r][v << 2]) = src[v];
            } else {
                uint32_t b_idx = idx - a_vecs_total;
                uint32_t c = b_idx >> 1;
                uint32_t v = b_idx & 1u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    noise_b_t + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
                );
                *reinterpret_cast<uint4*>(&s_mem.gen_ab[tile_h + c][v << 2]) = src[v];
            }
        }
        __syncthreads();

        if (tid < tile_cells) {
            const uint4* av0 = reinterpret_cast<const uint4*>(&s_mem.gen_ab[tr][0]);
            const uint4* av1 = reinterpret_cast<const uint4*>(&s_mem.gen_ab[tr][4]);
            const uint4* bv0 = reinterpret_cast<const uint4*>(&s_mem.gen_ab[tile_h + tc][0]);
            const uint4* bv1 = reinterpret_cast<const uint4*>(&s_mem.gen_ab[tile_h + tc][4]);
            uint4 a0 = *av0, a1 = *av1, b0 = *bv0, b1 = *bv1;
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a0.x), static_cast<int32_t>(b0.x), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a0.y), static_cast<int32_t>(b0.y), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a0.z), static_cast<int32_t>(b0.z), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a0.w), static_cast<int32_t>(b0.w), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a1.x), static_cast<int32_t>(b1.x), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a1.y), static_cast<int32_t>(b1.y), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a1.z), static_cast<int32_t>(b1.z), acc);
            acc = prl_sudot4_nowrap(static_cast<int32_t>(a1.w), static_cast<int32_t>(b1.w), acc);
        }
        __syncthreads();

        uint32_t k_done = k_base + K_CHUNK_BYTES;
        if ((k_done & rank_mask) == 0u) {
            if (tid < tile_cells) {
                s_gen_c_tile[tid] = acc;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t xored = 0u;
                for (uint32_t i = 0u; i < tile_cells; ++i) {
                    xored ^= static_cast<uint32_t>(s_gen_c_tile[i]);
                }
                s_gen_jp[slice_idx_mod16] = rotl32(s_gen_jp[slice_idx_mod16], 13u) ^ xored;
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            __syncthreads();
        }
    }

    if (tid == 0u) {
        jackpot_hash_check_and_emit(
            s_seed_a, s_bound_le, s_gen_jp, nonce, row_base, col_base, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}

// -----------------------------------------------------------------------------
// RDNA4 Variant A (`gfx1200`/`gfx1201`): Lean LDS (`<= 4 KiB`), 128 th/WG Wave32
// -----------------------------------------------------------------------------
// Expects `b_packed` pre-packed K-major via `prl_hip_pack_b_kmajor` so each `16x16` B fragment
// streams directly via coalesced `global_load_b64` (`int32x2_t`) with ZERO B-LDS footprint.
// Macro-tile: `64 x 128` (`4` Wave32s = `128` threads/WG; `2` M-waves x `2` N-waves; each wave
// computes `2 x 4 = 8` WMMA tiles -> `64` WMMA ops per `K=128` slice).
// Supports `16x16`, `8x16`, and `8x32` natively.
#if defined(PRL_TARGET_GFX12)
extern "C" __global__ __launch_bounds__(128, 8)
void prl_gemm_rdna4_wmma_lean_slice(
    const int8_t*   __restrict__ noise_a,
    const int8_t*   __restrict__ b_packed,
    const uint32_t* __restrict__ a_noise_seed_words,
    const uint32_t* __restrict__ bound_le_words,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     tile_h,
    uint32_t                     tile_w,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint64_t                     nonce,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    if (k == 0u || (k & 15u) != 0u || rank == 0u || (rank & 15u) != 0u) {
        return;
    }
    uint32_t shape_mode = 0u;
    if (tile_h == 16u && tile_w == 16u)      { shape_mode = 1u; }
    else if (tile_h == 8u && tile_w == 16u)  { shape_mode = 2u; }
    else if (tile_h == 8u && tile_w == 32u)  { shape_mode = 3u; }
    else                                     { return; }

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }

    uint32_t tile_m = 0u, tile_n = 0u;
    prl_swizzle_cta_mn(tile_m, tile_n);
    uint32_t macro_row_base = row_start + tile_m * 64u;
    uint32_t macro_col_base = tile_n * 128u;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // Lean `<= 4 KiB` LDS (`2,048 B` union + `68 B` metadata = `2,116 B` total!).
    __shared__ alignas(16) union {
        int32_t  a[2][64][4]; // double-buffered K=16 A tile (2 * 64 * 16 B = 2048 B)
        uint32_t jp[32][16];  // 2048 B epilogue staging (flushed in 1 or 2 passes)
    } s_mem;
    __shared__ uint32_t s_seed_a[8];
    __shared__ uint32_t s_bound_le[8];
    __shared__ uint32_t s_cancelled;

    uint32_t tid = threadIdx.x; // 0..127
    if (tid < 8u) {
        s_seed_a[tid]   = a_noise_seed_words[tid];
        s_bound_le[tid] = bound_le_words[tid];
    }
    if (tid == 0u) {
        s_cancelled = 0u;
    }

    uint32_t wave_id = tid >> 5;   // 0..3 (2 M-waves x 2 N-waves)
    uint32_t lane    = tid & 31u;  // 0..31
    uint32_t lane16  = lane & 15u; // 0..15
    uint32_t half    = lane >> 4;  // 0..1

    uint32_t wm_idx = wave_id >> 1; // 0..1 (32 rows/wave = 2 M-tiles)
    uint32_t wn_idx = wave_id & 1u; // 0..1 (64 cols/wave = 4 N-tiles)
    uint32_t a_row0 = (wm_idx << 5) + lane16;
    uint32_t a_row1 = a_row0 + 16u;
    uint32_t n16_base = (macro_col_base >> 4) + (wn_idx << 2);
    uint32_t num_n16  = n >> 4;

    // 128 threads load 64 rows x 16 B = 1024 B (each thread loads 8 B = `uint2`).
    uint32_t ld_a_row  = tid >> 1; // 0..63
    uint32_t ld_a_half = tid & 1u; // 0..1
    uint32_t g_a_row   = macro_row_base + ld_a_row;
    bool     va        = (g_a_row < valid_rows_end);
    const int8_t* ptr_a = noise_a + static_cast<uint64_t>(g_a_row) * static_cast<uint64_t>(k) + (ld_a_half << 3);

    int32x8_t acc[2][4];
    #pragma unroll
    for (uint32_t m_i = 0u; m_i < 2u; ++m_i) {
        #pragma unroll
        for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
            acc[m_i][n_i] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    uint32_t my_jp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t slice_idx_mod16 = 0u;
    uint32_t rank_mask       = rank - 1u;
    uint32_t num_k16         = k >> 4;

    // Prologue: load K=0..15 of A into stage 0.
    uint2 a_init = va ? *reinterpret_cast<const uint2*>(ptr_a) : uint2{0u, 0u};
    *reinterpret_cast<uint2*>(&s_mem.a[0][ld_a_row][ld_a_half << 1]) = a_init;
    __syncthreads();

    uint32_t cur_stage = 0u;
    for (uint32_t k16 = 0u; k16 < num_k16; ++k16) {
        uint32_t next_k16   = k16 + 1u;
        uint32_t next_stage = cur_stage ^ 1u;

        uint2 n_a = {0u, 0u};
        if (next_k16 < num_k16) {
            n_a = va ? *reinterpret_cast<const uint2*>(ptr_a + (next_k16 << 4)) : uint2{0u, 0u};
        }

        int32x2_t a0 = *reinterpret_cast<const int32x2_t*>(&s_mem.a[cur_stage][a_row0][half << 1]);
        int32x2_t a1 = *reinterpret_cast<const int32x2_t*>(&s_mem.a[cur_stage][a_row1][half << 1]);

        uint64_t panel_row = static_cast<uint64_t>(k16) * static_cast<uint64_t>(num_n16) + n16_base;
        #pragma unroll
        for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
            int32x2_t bv = {0, 0};
            if (n16_base + n_i < num_n16) {
                uint64_t b_off = (((panel_row + n_i) << 5) + lane) << 3;
                bv = *reinterpret_cast<const int32x2_t*>(b_packed + b_off);
            }
            acc[0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bv, acc[0][n_i], false);
            acc[1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, bv, acc[1][n_i], false);
        }

        if (((next_k16 << 4) & rank_mask) == 0u) {
            bool my_word = (lane16 == slice_idx_mod16);
            if (shape_mode == 1u) {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 2u; ++m_i) {
                    #pragma unroll
                    for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
                        uint32_t x = wave32_xor_reduce_i32x8(acc[m_i][n_i]);
                        if (my_word) {
                            uint32_t idx = (m_i << 2) + n_i;
                            my_jp[idx] = rotl32(my_jp[idx], 13u) ^ x;
                        }
                    }
                }
            } else if (shape_mode == 2u) {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 2u; ++m_i) {
                    #pragma unroll
                    for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
                        uint32_t x = wave16_xor_reduce_u32(fold_i32x8(acc[m_i][n_i]));
                        if (my_word) {
                            uint32_t idx = (m_i << 2) + n_i;
                            my_jp[idx] = rotl32(my_jp[idx], 13u) ^ x;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 2u; ++m_i) {
                    #pragma unroll
                    for (uint32_t np = 0u; np < 2u; ++np) {
                        uint32_t x0 = wave16_xor_reduce_u32(fold_i32x8(acc[m_i][np * 2u + 0u]));
                        uint32_t x1 = wave16_xor_reduce_u32(fold_i32x8(acc[m_i][np * 2u + 1u]));
                        if (my_word) {
                            uint32_t idx = (m_i << 1) + np;
                            my_jp[idx] = rotl32(my_jp[idx], 13u) ^ (x0 ^ x1);
                        }
                    }
                }
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
        }

        if (next_k16 < num_k16) {
            *reinterpret_cast<uint2*>(&s_mem.a[next_stage][ld_a_row][ld_a_half << 1]) = n_a;
            bool poll_cancel = ((k16 & 15u) == 0u) && (cancel_epoch_ptr != nullptr);
            if (poll_cancel && tid == 0u) {
                uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
            }
            __syncthreads();
            if (poll_cancel && s_cancelled != 0u) {
                return;
            }
            cur_stage = next_stage;
        }
    }

    __syncthreads();
    if (shape_mode == 1u) {
        if (lane < 16u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                s_mem.jp[wave_id * 8u + t][lane] = my_jp[t];
            }
        }
        __syncthreads();
        if (tid < 32u) {
            uint32_t tw   = tid >> 3;
            uint32_t loc  = tid & 7u;
            uint32_t m_i  = loc >> 2;
            uint32_t n_i  = loc & 3u;
            uint32_t ht_r = macro_row_base + (((tw >> 1) * 2u + m_i) << 4);
            uint32_t ht_c = macro_col_base + (((tw & 1u) * 4u + n_i) << 4);
            if (ht_r + 16u <= valid_rows_end && ht_c + 16u <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
    } else if (shape_mode == 2u) {
        // Two 32-tile passes keep LDS strictly <= 4 KiB (`s_mem.jp[32][16] = 2 KiB`).
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            if (half == pass) {
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    s_mem.jp[wave_id * 8u + t][lane16] = my_jp[t];
                }
            }
            __syncthreads();
            if (tid < 32u) {
                uint32_t tw   = tid >> 3;
                uint32_t loc  = tid & 7u;
                uint32_t m_i  = loc >> 2;
                uint32_t n_i  = loc & 3u;
                uint32_t ht_r = macro_row_base + (((tw >> 1) * 2u + m_i) << 4) + (pass << 3);
                uint32_t ht_c = macro_col_base + (((tw & 1u) * 4u + n_i) << 4);
                if (ht_r + 8u <= valid_rows_end && ht_c + 16u <= n) {
                    uint32_t jp_msg[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                    jackpot_hash_check_and_emit(
                        s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                        hit_ring, hit_count_ptr, hit_ring_cap
                    );
                }
            }
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            s_mem.jp[wave_id * 8u + (t << 1) + half][lane16] = my_jp[t];
        }
        __syncthreads();
        if (tid < 32u) {
            uint32_t tw   = tid >> 3;
            uint32_t loc  = tid & 7u;
            uint32_t pidx = loc >> 1;
            uint32_t sub  = loc & 1u;
            uint32_t m_i  = pidx >> 1;
            uint32_t np   = pidx & 1u;
            uint32_t ht_r = macro_row_base + (((tw >> 1) * 2u + m_i) << 4) + (sub << 3);
            uint32_t ht_c = macro_col_base + (((tw & 1u) * 2u + np) << 5);
            if (ht_r + 8u <= valid_rows_end && ht_c + 32u <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
    }
}
#endif // PRL_TARGET_GFX12

// -----------------------------------------------------------------------------
// RDNA3 (`gfx1100`/`gfx1101`/`gfx1102`/`gfx1103`): High-AI Strided `8x16` WMMA
// -----------------------------------------------------------------------------
// Wave32, `256` th/WG (`1` M-wave x `8` N-waves), `128x256` macro-tile, `8M x 2N = 16`
// WMMAs/wave (`128` acc VGPRs), `20 KiB` A-only LDS (`0` B-LDS!), direct `B` Global/L2/IC ->
// VGPR streaming (`global_load_b128`), full `K=128` unrolled loop (`128` `v_wmma_i32_16x16x16_iu8`),
// swapped WMMA operands (`D_wmma = B * A^T`) -> 1 lane = 1 canonical strided `8x16` tile
// (`0` `ds_bpermute_b32`, 100% 256/256 epilogue BLAKE3 utilization).
//
// Canonical `PeriodicPatternSpec` (verified against `pow_ref.rs`):
//   - Rows: `[(16, 8)]`  (period `128`, valid offsets `0..15` mod 128; `tile_row = m_base + lane16`)
//   - Cols: `[(2, 16)]`  (period `32`,  valid offsets `0, 1` mod 32;  `tile_col = n_base + w*32 + half`)
//
// Expects `a_packed` from `prl_hip_gen_pack_a_rdna3_k16` and `b_packed` from
// `prl_hip_pack_b_rdna3_k16`. Supports multi-nonce batching via `blockIdx.z` (`batch_size >= 1`).
// Launch: grid = (n / 256, row_count / 128, batch_size), block = (256, 1, 1).
#if defined(PRL_TARGET_GFX11)
__device__ __forceinline__ void prl_gfx11_lds_barrier() {
    // Synchronize LDS stores/loads across the workgroup WITHOUT draining global `vmcnt`
    // prefetches or invalidating the GL0 vector cache (`buffer_gl0_inv`) on read-only A/B.
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_rdna3_wmma_strided_8x16(
    const int8_t*   __restrict__ a_packed,
    const int8_t*   __restrict__ b_packed,
    const uint32_t* __restrict__ a_noise_seeds_words,
    const uint32_t* __restrict__ bound_le_words,
    const uint64_t* __restrict__ nonces,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint32_t                     batch_size,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    uint32_t b_idx = blockIdx.z;
    if (b_idx >= batch_size || k == 0u || (k & 127u) != 0u || rank < 128u || (rank & (rank - 1u)) != 0u) {
        return;
    }

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }

    uint32_t tile_m = 0u, tile_n = 0u;
    prl_swizzle_cta_mn(tile_m, tile_n);
    uint32_t macro_row_base = row_start + (tile_m << 7);
    uint32_t macro_col_base = tile_n << 8;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // Exact `20,480 B` (`20.0 KiB`) static LDS -> 2 WGs/CU (8 waves/SIMD = 50% occ).
    // `jp[12][256]` is slot-major so `jp[slot][tid]` has 0 bank conflicts; slots `12..15` stay in 4 VGPRs.
    __shared__ alignas(16) struct {
        uint32_t jp[12][256];      // [0x0000..0x3000) 12 KiB
        uint4    a_stage[2][256];  // [0x3000..0x5000)  8 KiB (`2` stages x `128 rows x 32 K`)
    } s_mem;
    __shared__ uint32_t s_cancelled;

    uint32_t tid     = threadIdx.x; // 0..255
    uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 5); // uniform 0..7 in SGPR!
    uint32_t lane16  = tid & 15u;   // 0..15

    #pragma unroll
    for (uint32_t s = 0u; s < 12u; ++s) {
        s_mem.jp[s][tid] = 0u;
    }
    uint32_t jp12 = 0u, jp13 = 0u, jp14 = 0u, jp15 = 0u;

    uint32_t num_m128 = search_m >> 7;
    uint32_t num_k16  = k >> 4;
    uint32_t num_k32  = k >> 5;
    uint32_t m128     = macro_row_base >> 7;
    uint32_t n32      = (macro_col_base >> 5) + wave_id;

    // Uniform 64-bit SGPR global (`address_space(1)`) base pointers + 32-bit VGPR offsets!
    prl_global_i8_t* a_base = prl_uniform_global_ptr(
        a_packed + ((static_cast<uint64_t>(b_idx) * static_cast<uint64_t>(num_m128) + m128)
                    * static_cast<uint64_t>(num_k32)) * 4096ull
    );
    prl_global_i8_t* b_base = prl_uniform_global_ptr(
        b_packed + (static_cast<uint64_t>(n32) * static_cast<uint64_t>(num_k16)) * 512ull
    );

    uint32_t a_idx = tid & 255u;   // 0..255 (`a_idx << 4` in 0..4080 B; 32-bit for `saddr`!)
    uint32_t b_idx_u4 = lane16;    // 0..15  (`b_idx_u4 << 4` in 0..240 B; 32-bit for `saddr`!)

    auto load_a_lds = [&](uint32_t st, uint32_t ks, uint32_t m_i) -> int32x4_t {
        uint4 v = s_mem.a_stage[st][(ks << 7) + (m_i << 4) + b_idx_u4];
        return int32x4_t{
            static_cast<int32_t>(v.x), static_cast<int32_t>(v.y),
            static_cast<int32_t>(v.z), static_cast<int32_t>(v.w)
        };
    };

    int32x8_t acc[8][2];
    #pragma unroll
    for (uint32_t m_i = 0u; m_i < 8u; ++m_i) {
        acc[m_i][0] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc[m_i][1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    auto compute_k16 = [&](uint32_t st, uint32_t ks, int32x4_t b0, int32x4_t b1) __attribute__((always_inline)) {
        // 4+4 M-tile double-buffering with last-loaded-first consumption (`b1` before `b0`,
        // `a3` before `a0`, `a7` before `a4`): ONLY 2 `s_waitcnt` per K16 step (`16` per K=128!),
        // `a4..a7` hidden behind 4 WMMAs (`64` cycles), peak A live set `<= 24` VGPRs (`<= 192` total!).
        int32x4_t a0 = load_a_lds(st, ks, 0u);
        int32x4_t a1 = load_a_lds(st, ks, 1u);
        int32x4_t a2 = load_a_lds(st, ks, 2u);
        int32x4_t a3 = load_a_lds(st, ks, 3u);
        __builtin_amdgcn_sched_barrier(0);
        acc[3][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a3, acc[3][1], false);
        acc[3][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a3, acc[3][0], false);
        acc[2][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a2, acc[2][1], false);
        acc[2][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a2, acc[2][0], false);
        __builtin_amdgcn_sched_barrier(0);
        int32x4_t a4 = load_a_lds(st, ks, 4u);
        int32x4_t a5 = load_a_lds(st, ks, 5u);
        int32x4_t a6 = load_a_lds(st, ks, 6u);
        int32x4_t a7 = load_a_lds(st, ks, 7u);
        __builtin_amdgcn_sched_barrier(0);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a1, acc[1][1], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a1, acc[1][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a0, acc[0][1], false);
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a0, acc[0][0], false);
        __builtin_amdgcn_sched_barrier(0);
        acc[7][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a7, acc[7][1], false);
        acc[7][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a7, acc[7][0], false);
        acc[6][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a6, acc[6][1], false);
        acc[6][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a6, acc[6][0], false);
        acc[5][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a5, acc[5][1], false);
        acc[5][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a5, acc[5][0], false);
        acc[4][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a4, acc[4][1], false);
        acc[4][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a4, acc[4][0], false);
        __builtin_amdgcn_sched_barrier(0);
    };

    auto fold_and_update_jp = [&](uint32_t& s_idx) __attribute__((always_inline)) {
        uint32_t xored = fold_128_rdna3_4way(acc);
        uint32_t slot  = __builtin_amdgcn_readfirstlane(s_idx & 15u);
        if (slot < 12u) {
            uint32_t old = s_mem.jp[slot][a_idx];
            s_mem.jp[slot][a_idx] = rotl32(old, 13u) ^ xored;
        } else {
            // Rotating 4-VGPR ring (`jp12` is always the active slot when `slot in 12..15`);
            // returns to exact `(S12,S13,S14,S15)` every 4 updates (epilogue handles partial).
            uint32_t nxt = rotl32(jp12, 13u) ^ xored;
            jp12 = jp13;
            jp13 = jp14;
            jp14 = jp15;
            jp15 = nxt;
        }
        s_idx = __builtin_amdgcn_readfirstlane(s_idx + 1u);
    };

    // Prologue: load first K=32 of A into stage 0 and first K=16 of B into `b_cur`.
    s_mem.a_stage[0][a_idx] = prl_gload_b128(a_base, a_idx, 0u);
    int32x4_t b_cur0 = prl_gload_i32x4(b_base, b_idx_u4, 0u);
    int32x4_t b_cur1 = prl_gload_i32x4(b_base, b_idx_u4, 256u);
    prl_gfx11_lds_barrier();

    uint32_t num_slices       = k >> 7;
    uint32_t last_slice       = num_slices - 1u;
    uint32_t rank_slices_mask = (rank >> 7) - 1u;
    uint32_t slice_idx        = 0u;
    uint32_t cancelled        = 0u;
    bool     check_cancel     = (cancel_epoch_ptr != nullptr);

    // Hot loop: slices `0 .. num_slices - 2` (unconditional next-slice prefetches, ZERO
    // `has_next_slice` branches, single clean back-edge!).
    for (uint32_t s = 0u; s < last_slice; ++s) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t st  = c & 1u;
            uint32_t nst = st ^ 1u;
            a_base = prl_advance_global_ptr(a_base, 4096ull);

            uint4 next_a = prl_gload_b128(a_base, a_idx, 0u);

            // ── ks = 0: prefetch `b_nxt0/1` for `ks = 1`, compute 16 WMMAs with `b_cur0/1` ──
            int32x4_t b_nxt0 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 1u) * 512u + 0u);
            int32x4_t b_nxt1 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 1u) * 512u + 256u);
            compute_k16(st, 0u, b_cur0, b_cur1);

            // ── ks = 1: prefetch `b_cur0/1` for next chunk's `ks = 0`, compute 16 WMMAs ──
            if (c < 3u) {
                b_cur0 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 2u) * 512u + 0u);
                b_cur1 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 2u) * 512u + 256u);
            } else {
                b_base = prl_advance_global_ptr(b_base, 4096ull);
                b_cur0 = prl_gload_i32x4(b_base, b_idx_u4, 0u);
                b_cur1 = prl_gload_i32x4(b_base, b_idx_u4, 256u);
            }
            compute_k16(st, 1u, b_nxt0, b_nxt1);

            if (c == 3u && (((s + 1u) & rank_slices_mask) == 0u)) {
                fold_and_update_jp(slice_idx);
            }

            s_mem.a_stage[nst][a_idx] = next_a;
            if (c == 3u && check_cancel && ((s & 7u) == 7u)) {
                if (tid == 0u) {
                    uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
            }
            prl_gfx11_lds_barrier();
        }

        if (check_cancel && ((s & 7u) == 7u)) {
            if (__builtin_amdgcn_readfirstlane(s_cancelled) != 0u) {
                cancelled = 1u;
                s = last_slice; // single-exit termination on loop back-edge
            }
        }
    }

    if (cancelled != 0u) {
        return;
    }

    // Peeled final slice (`s == num_slices - 1`, no out-of-bounds next-slice prefetches).
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t st  = c & 1u;
        uint32_t nst = st ^ 1u;
        uint4 next_a;
        if (c < 3u) {
            a_base = prl_advance_global_ptr(a_base, 4096ull);
            next_a = prl_gload_b128(a_base, a_idx, 0u);
        }
        int32x4_t b_nxt0 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 1u) * 512u + 0u);
        int32x4_t b_nxt1 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 1u) * 512u + 256u);
        compute_k16(st, 0u, b_cur0, b_cur1);
        if (c < 3u) {
            b_cur0 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 2u) * 512u + 0u);
            b_cur1 = prl_gload_i32x4(b_base, b_idx_u4, (2u * c + 2u) * 512u + 256u);
        }
        compute_k16(st, 1u, b_nxt0, b_nxt1);
        if (c < 3u) {
            s_mem.a_stage[nst][a_idx] = next_a;
            prl_gfx11_lds_barrier();
        } else if ((num_slices & rank_slices_mask) == 0u) {
            fold_and_update_jp(slice_idx);
        }
    }

    // Epilogue: 256/256 (100%) parallel BLAKE3 jackpot hash & hit emission.
    uint32_t ep_tid    = a_idx;
    uint32_t ep_lane16 = b_idx_u4;
    uint32_t ep_half   = (ep_tid >> 4) & 1u;
    uint32_t tile_row  = macro_row_base + ep_lane16;
    uint32_t tile_col  = macro_col_base + (wave_id << 5) + ep_half;
    if (tile_row + 112u < valid_rows_end && tile_col + 30u < n) {
        uint32_t jp_msg[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 12u; ++i) {
            jp_msg[i] = s_mem.jp[i][ep_tid];
        }
        // Un-rotate `jp12..15` if `slice_idx % 16` stopped mid-way through `12..15` (`13, 14, 15`).
        uint32_t rem16 = slice_idx & 15u;
        uint32_t rot4  = (rem16 > 12u) ? (rem16 - 12u) : 0u;
        uint32_t j_ring[4] = {jp12, jp13, jp14, jp15};
        jp_msg[12] = j_ring[(4u - rot4) & 3u];
        jp_msg[13] = j_ring[(5u - rot4) & 3u];
        jp_msg[14] = j_ring[(6u - rot4) & 3u];
        jp_msg[15] = j_ring[(7u - rot4) & 3u];

        uint32_t seed_a[8];
        uint32_t bound_le[8];
        const uint32_t* seed_ptr = a_noise_seeds_words + (static_cast<uint64_t>(b_idx) << 3);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            seed_a[i]   = seed_ptr[i];
            bound_le[i] = bound_le_words[i];
        }
        uint64_t nonce = nonces[b_idx];
        jackpot_hash_check_and_emit(
            seed_a, bound_le, jp_msg, nonce, tile_row, tile_col, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}

// -----------------------------------------------------------------------------
// RDNA3 (`gfx1100`/`gfx1101`/`gfx1102`/`gfx1103`): Basis-Resident Rank-128
// Strided `8x16` WMMA (`base_fill = +63`, `< 34 MiB` VRAM, 0 GiB dense B!)
// -----------------------------------------------------------------------------
// Wave32, `256` th/WG (`1` M-wave x `8` N-waves), `128x256` macro-tile, `8M x 2N = 16`
// WMMAs/wave (`128` acc VGPRs), `28.5 KiB` (`<= 32 KiB`) static LDS -> `2 WGs/CU`
// (`4 WGs/WGP = 8 waves/SIMD = 50% occ` at `<= 192` VGPRs):
//   - `u_a[8][128][4]`           (`16 KiB`): rank-major unsigned `[0..63]` `U_A` in LDS
//   - `a_stage[2][2][8][16][4]`  (` 8 KiB`): double-buffered K=32 cooperative A-stage
//   - `b_scratch[8][2][16][4]`   (` 4 KiB`): wave-private K=16 B-transpose scratch (0 barriers!)
//   - `s_cancelled`              (` 4 B`  ): dedicated WG-uniform cancel broadcast
//   - `jp[0..15]`                (`16` VGPRs): rotating 16-VGPR jackpot ring (0 B LDS in hot loop!)
// `U_B` (`4 KiB`/wave, `16 KiB`/CU -> 100% L0 vector cache + `32 MiB` Infinity Cache resident!)
// streams via claused `global_load_b32` (`saddr`, 0 `v_add_co`) + single-insn `v_xad_u32` SWAR
// `+63` diff + `8 x v_perm_b32` 4x4 byte transpose + zero-bank-conflict `ds_store_b32` /
// `ds_load_b128`. `0` `ds_bpermute`, `0` VGPR spills!
//
// Canonical `PeriodicPatternSpec` (verified against `pow_ref.rs` at `base_fill = +63`):
//   - Rows: `[(16, 8)]` (`period = 128`, `tile_row = macro_row_base + lane16`)
//   - Cols: `[(2, 16)]` (`period = 32`,  `tile_col = macro_col_base + wave_id*32 + half`)
//
// Expects `basis_a_rm` + `pairs_a` from `prl_hip_seeds_pack_a_rdna3_rm`, `basis_b_rm` from
// `prl_hip_gen_basis_b_rdna3_rm`, and `pairs_b` from `prl_hip_gen_pairs`.
// Launch: grid = (ceil(n / 256), ceil(row_count / 128), batch_size), block = (256, 1, 1).
__device__ __forceinline__ void prl_gfx11_wave_lds_wait() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_rdna3_wmma_basis_strided_8x16(
    const uint8_t*  __restrict__ basis_a_rm,          // [batch_size][ceil(search_m/128)][16384 B]
    const uint16_t* __restrict__ pairs_a,             // [batch_size][k] (pos | neg << 8)
    const uint8_t*  __restrict__ basis_b_rm,          // [ceil(n/32)][4096 B]
    const uint16_t* __restrict__ pairs_b,             // [k] (pos | neg << 8)
    const uint32_t* __restrict__ a_noise_seeds_words, // [batch_size][8]
    const uint32_t* __restrict__ bound_le_words,      // [8]
    const uint64_t* __restrict__ nonces,              // [batch_size], or nullptr -> base_nonce + blockIdx.z
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,                   // multiple of 128, >= 128
    uint32_t                     rank,                // must be 128
    uint32_t                     row_start,           // multiple of 128
    uint32_t                     row_count,
    uint32_t                     batch_size,          // == gridDim.z (>= 1)
    uint64_t                     base_nonce,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,    // nullable
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    const uint32_t b_idx = blockIdx.z;
    if (b_idx >= batch_size || rank != 128u || k == 0u || (k & 127u) != 0u || (row_start & 127u) != 0u) {
        return;
    }

    // Strict M-major CTA order (`tile_m` fastest): concurrently resident WGs share one 32 KiB U_B tile
    // in L0/L1/L2/Infinity Cache!
    const uint32_t bid    = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t tile_n = bid / gridDim.y;
    const uint32_t tile_m = bid - tile_n * gridDim.y;

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }
    const uint32_t macro_row_base = row_start + (tile_m << 7);
    const uint32_t macro_col_base = tile_n << 8;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // Exact `28,672 B` (`28.0 KiB`) + `4 B` `s_cancelled` -> `28.5 KiB <= 32 KiB` -> `2 WGs/CU`!
    __shared__ alignas(16) union {
        struct {
            uint32_t u_a[8][128][4];           // [0x0000..0x4000) 16 KiB
            uint32_t a_stage[2][2][8][16][4];  // [0x4000..0x6000)  8 KiB
            uint32_t b_scratch[8][2][16][4];   // [0x6000..0x7000)  4 KiB (wave-private)
        } st;
        uint32_t ep_jp[16][256];               // [0x0000..0x4000) 16 KiB (epilogue un-rotation only)
    } s_mem;
    __shared__ uint32_t s_cancelled;

    const uint32_t tid     = threadIdx.x; // 0..255
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 5); // uniform 0..7 in SGPR!
    const uint32_t lane    = tid & 31u;   // 0..31
    const uint32_t lane16  = lane & 15u;  // 0..15

    // 1. One-shot coalesced `16 KiB` `U_A` tile load (`4 x global_load_b128` -> `4 x ds_store_b128`).
    const uint32_t num_m128_total = (search_m + 127u) >> 7;
    const uint32_t m128           = macro_row_base >> 7;
    const uint64_t ua_tile_linear = static_cast<uint64_t>(b_idx) * static_cast<uint64_t>(num_m128_total)
                                  + static_cast<uint64_t>(m128);
    {
        const uint4* src_ua = reinterpret_cast<const uint4*>(basis_a_rm + (ua_tile_linear << 14));
        uint4*       dst_ua = reinterpret_cast<uint4*>(s_mem.st.u_a);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dst_ua[(i << 8) + tid] = src_ua[(i << 8) + tid];
        }
    }
    if (tid == 0u) {
        s_cancelled = 0u;
    }

    // Clamp `n32` to valid `basis_b_rm` bounds for non-256-multiple `n` safety (epilogue masks OOB).
    const uint32_t max_n32 = ((n + 31u) >> 5) - 1u;
    const uint32_t raw_n32 = (macro_col_base >> 5) + wave_id;
    const uint32_t n32     = (raw_n32 <= max_n32) ? raw_n32 : max_n32;

    // Uniform 64-bit SGPR global (`address_space(1)`) base pointers for `saddr` mode (0 `v_add_co`).
    prl_global_u8_t* u_b_base     = prl_uniform_global_u8_ptr(basis_b_rm + (static_cast<uint64_t>(n32) << 12));
    prl_global_u8_t* pairs_b_base = prl_uniform_global_u8_ptr(pairs_b);
    prl_global_u8_t* pairs_a_base = prl_uniform_global_u8_ptr(
        pairs_a + static_cast<uint64_t>(b_idx) * static_cast<uint64_t>(k)
    );
    const uint32_t s_c3f = prl_sgpr_const_u32(0x3F3F3F3Fu);

    // Precomputed lane byte-offsets (minimal persistent VGPRs -> stays <= 192 VGPRs for 2 WGs/CU!).
    const uint32_t c4_byte      = (lane & 7u) << 2;  // 0..28 (`c4 * 4` byte offset in 32-B U_B row)
    const uint32_t g4           = lane >> 3;         // 0..3  (4 K-steps/lane inside K=16 for B)
    const uint32_t r4           = lane & 3u;         // 0..3  (4 rows/lane for A)
    const uint32_t k4           = lane >> 2;         // 0..7  (4 K-steps/lane inside K=32 for A)
    // Pre-encoded LDS base byte offsets (`bits 4..10 == 0` so `| ((rank << 4) & 0x7F0)` is exact!).
    const uint32_t ua_base_byte = (wave_id << 11) | (r4 << 2);

    auto load_ub_8 = [&](uint2 pq, uint32_t out_ub[8]) __attribute__((always_inline)) {
        // Direct byte offset `(rank << 5) | c4_byte` -> 2 VALU ops/rank (0 redundant `<< 2`!).
        uint32_t o0 = ((pq.x << 5) & 0xFE0u) | c4_byte;
        uint32_t o1 = ((pq.x >> 3) & 0xFE0u) | c4_byte;
        uint32_t o2 = ((pq.x >> 11) & 0xFE0u) | c4_byte;
        uint32_t o3 = ((pq.x >> 19) & 0xFE0u) | c4_byte;
        uint32_t o4 = ((pq.y << 5) & 0xFE0u) | c4_byte;
        uint32_t o5 = ((pq.y >> 3) & 0xFE0u) | c4_byte;
        uint32_t o6 = ((pq.y >> 11) & 0xFE0u) | c4_byte;
        uint32_t o7 = ((pq.y >> 19) & 0xFE0u) | c4_byte;
        __builtin_amdgcn_sched_barrier(0);
        out_ub[0] = prl_gload_u32_boff(u_b_base, o0);
        out_ub[1] = prl_gload_u32_boff(u_b_base, o1);
        out_ub[2] = prl_gload_u32_boff(u_b_base, o2);
        out_ub[3] = prl_gload_u32_boff(u_b_base, o3);
        out_ub[4] = prl_gload_u32_boff(u_b_base, o4);
        out_ub[5] = prl_gload_u32_boff(u_b_base, o5);
        out_ub[6] = prl_gload_u32_boff(u_b_base, o6);
        out_ub[7] = prl_gload_u32_boff(u_b_base, o7);
        __builtin_amdgcn_sched_barrier(0);
    };

    auto finish_ub_to_scratch = [&](const uint32_t ub[8]) __attribute__((always_inline)) {
        // Last-loaded-first (`ub[6..7]` -> `ub[0..1]`): ONE `s_waitcnt vmcnt(0)` instead of 4!
        uint32_t d3 = prl_swar_diff_plus63(ub[6], ub[7], s_c3f);
        uint32_t d2 = prl_swar_diff_plus63(ub[4], ub[5], s_c3f);
        uint32_t d1 = prl_swar_diff_plus63(ub[2], ub[3], s_c3f);
        uint32_t d0 = prl_swar_diff_plus63(ub[0], ub[1], s_c3f);
        uint4 t = prl_transpose_4x4_bytes(d0, d1, d2, d3);
        uint32_t bn_i = (lane >> 2) & 1u;
        // Direct stores fold into 2 `ds_store_2addr_b32` (0 `v_cndmask_b32` overhead!).
        s_mem.st.b_scratch[wave_id][bn_i][r4 + 0u][g4]  = t.x;
        s_mem.st.b_scratch[wave_id][bn_i][r4 + 4u][g4]  = t.y;
        s_mem.st.b_scratch[wave_id][bn_i][r4 + 8u][g4]  = t.z;
        s_mem.st.b_scratch[wave_id][bn_i][r4 + 12u][g4] = t.w;
    };

    auto regen_a_stage = [&](uint32_t dst_st, uint2 pq_a) __attribute__((always_inline)) {
        // Direct LDS byte offset via `v_and_or_b32` -> 2 VALU ops/rank (0 `v_add_nc_u32`!).
        uint32_t o0 = prl_and_or_u32(pq_a.x << 4,  0x7F0u, ua_base_byte);
        uint32_t o1 = prl_and_or_u32(pq_a.x >> 4,  0x7F0u, ua_base_byte);
        uint32_t o2 = prl_and_or_u32(pq_a.x >> 12, 0x7F0u, ua_base_byte);
        uint32_t o3 = prl_and_or_u32(pq_a.x >> 20, 0x7F0u, ua_base_byte);
        uint32_t o4 = prl_and_or_u32(pq_a.y << 4,  0x7F0u, ua_base_byte);
        uint32_t o5 = prl_and_or_u32(pq_a.y >> 4,  0x7F0u, ua_base_byte);
        uint32_t o6 = prl_and_or_u32(pq_a.y >> 12, 0x7F0u, ua_base_byte);
        uint32_t o7 = prl_and_or_u32(pq_a.y >> 20, 0x7F0u, ua_base_byte);
        __builtin_amdgcn_sched_barrier(0);
        uint32_t ua0 = prl_lds_load_u32_boff(s_mem.st.u_a, o0);
        uint32_t ua1 = prl_lds_load_u32_boff(s_mem.st.u_a, o1);
        uint32_t ua2 = prl_lds_load_u32_boff(s_mem.st.u_a, o2);
        uint32_t ua3 = prl_lds_load_u32_boff(s_mem.st.u_a, o3);
        uint32_t ua4 = prl_lds_load_u32_boff(s_mem.st.u_a, o4);
        uint32_t ua5 = prl_lds_load_u32_boff(s_mem.st.u_a, o5);
        uint32_t ua6 = prl_lds_load_u32_boff(s_mem.st.u_a, o6);
        uint32_t ua7 = prl_lds_load_u32_boff(s_mem.st.u_a, o7);
        __builtin_amdgcn_sched_barrier(0);
        // Last-loaded-first (`ua6..7` -> `ua0..1`): ONE `s_waitcnt lgkmcnt(0)` instead of 4!
        uint32_t d3 = prl_swar_diff_plus63(ua6, ua7, s_c3f);
        uint32_t d2 = prl_swar_diff_plus63(ua4, ua5, s_c3f);
        uint32_t d1 = prl_swar_diff_plus63(ua2, ua3, s_c3f);
        uint32_t d0 = prl_swar_diff_plus63(ua0, ua1, s_c3f);
        uint4 t = prl_transpose_4x4_bytes(d0, d1, d2, d3);
        uint32_t aks = k4 >> 2;
        uint32_t ak4 = k4 & 3u;
        s_mem.st.a_stage[dst_st][aks][wave_id][r4 + 0u][ak4]  = t.x;
        s_mem.st.a_stage[dst_st][aks][wave_id][r4 + 4u][ak4]  = t.y;
        s_mem.st.a_stage[dst_st][aks][wave_id][r4 + 8u][ak4]  = t.z;
        s_mem.st.a_stage[dst_st][aks][wave_id][r4 + 12u][ak4] = t.w;
    };

    auto load_a_lds = [&](uint32_t st, uint32_t ks, uint32_t m_i) -> int32x4_t {
        uint4 v = *reinterpret_cast<const uint4*>(&s_mem.st.a_stage[st][ks][m_i][lane16][0]);
        return int32x4_t{
            static_cast<int32_t>(v.x), static_cast<int32_t>(v.y),
            static_cast<int32_t>(v.z), static_cast<int32_t>(v.w)
        };
    };

    auto load_b_scratch = [&](uint32_t bn_i) -> int32x4_t {
        uint4 v = *reinterpret_cast<const uint4*>(&s_mem.st.b_scratch[wave_id][bn_i][lane16][0]);
        return int32x4_t{
            static_cast<int32_t>(v.x), static_cast<int32_t>(v.y),
            static_cast<int32_t>(v.z), static_cast<int32_t>(v.w)
        };
    };

    int32x8_t acc[8][2];
    #pragma unroll
    for (uint32_t m_i = 0u; m_i < 8u; ++m_i) {
        acc[m_i][0] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc[m_i][1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    // 16-VGPR rotating jackpot ring (0 B LDS in hot loop!).
    uint32_t jp[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        jp[i] = 0u;
    }

    // Strict 2-M-tile streaming (`8` A VGPRs peak — `a2, a3` reuse `a0, a1`'s exact 8 VGPRs!):
    // keeps total VGPRs strictly `<= 184` (`<= 192` -> 2 WGs/CU = 8 waves/SIMD = 50% occ)!
    auto compute_half4 = [&](uint32_t st, uint32_t ks, uint32_t m_off, int32x4_t b0, int32x4_t b1)
        __attribute__((always_inline)) {
        int32x4_t a0 = load_a_lds(st, ks, m_off + 0u);
        int32x4_t a1 = load_a_lds(st, ks, m_off + 1u);
        __builtin_amdgcn_sched_barrier(0);
        acc[m_off + 1u][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a1, acc[m_off + 1u][1], false);
        acc[m_off + 1u][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a1, acc[m_off + 1u][0], false);
        acc[m_off + 0u][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a0, acc[m_off + 0u][1], false);
        acc[m_off + 0u][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a0, acc[m_off + 0u][0], false);
        __builtin_amdgcn_sched_barrier(0);
        int32x4_t a2 = load_a_lds(st, ks, m_off + 2u);
        int32x4_t a3 = load_a_lds(st, ks, m_off + 3u);
        __builtin_amdgcn_sched_barrier(0);
        acc[m_off + 3u][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a3, acc[m_off + 3u][1], false);
        acc[m_off + 3u][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a3, acc[m_off + 3u][0], false);
        acc[m_off + 2u][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a2, acc[m_off + 2u][1], false);
        acc[m_off + 2u][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a2, acc[m_off + 2u][0], false);
        __builtin_amdgcn_sched_barrier(0);
    };

    auto fold_and_rotate_jp = [&]() __attribute__((always_inline)) {
        uint32_t nxt = fold_128_rdna3_4way_with_init(acc, rotl32(jp[0], 13u));
        #pragma unroll
        for (uint32_t i = 0u; i < 15u; ++i) {
            jp[i] = jp[i + 1u];
        }
        jp[15] = nxt;
    };

    // Prologue: finish U_A LDS load, build chunk-0 `a_stage[0]` and `b_scratch`, then load `b_cur`.
    uint2 pq_b_init = prl_gload_u2(pairs_b_base, g4, 0u);
    uint2 pq_a_init = prl_gload_u2(pairs_a_base, k4, 0u);
    prl_gfx11_lds_barrier(); // `s_mem.st.u_a` now 100% visible!
    {
        uint32_t ub_init[8];
        load_ub_8(pq_b_init, ub_init);
        regen_a_stage(0u, pq_a_init);
        finish_ub_to_scratch(ub_init);
    }
    prl_gfx11_lds_barrier(); // `a_stage[0]` and `b_scratch` both visible!
    int32x4_t b_cur0 = load_b_scratch(0u);
    int32x4_t b_cur1 = load_b_scratch(1u);

    const uint32_t num_slices = k >> 7;
    const uint32_t last_slice = num_slices - 1u;
    uint32_t slice_idx        = 0u;
    uint32_t cancelled        = 0u;
    const bool check_cancel   = (cancel_epoch_ptr != nullptr);

    // Hot loop: slices `0 .. num_slices - 2` (unconditional next-chunk prefetches, ZERO tail branches).
    for (uint32_t s = 0u; s < last_slice; ++s) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t st  = c & 1u;
            const uint32_t nst = st ^ 1u;

            // ── ks = 0: prefetch U_B for ks = 1, compute 16 WMMAs with `b_cur0/1` ──
            uint2 pq_b1 = prl_gload_u2(pairs_b_base, g4, (2u * c + 1u) * 32u);
            uint32_t ub[8];
            load_ub_8(pq_b1, ub);
            compute_half4(st, 0u, 0u, b_cur0, b_cur1); // 8 WMMAs hiding `ub` L0/IC latency
            finish_ub_to_scratch(ub);                  // `ub` dies! `b_scratch` written
            compute_half4(st, 0u, 4u, b_cur0, b_cur1); // 8 WMMAs hiding `b_scratch` stores!
            prl_gfx11_wave_lds_wait();
            b_cur0 = load_b_scratch(0u);
            b_cur1 = load_b_scratch(1u);

            // ── ks = 1: prefetch next chunk's U_B, then regen `a_stage[nst]` after `ub` dies! ──
            uint2 pq_b0_nxt;
            if (c < 3u) {
                pq_b0_nxt = prl_gload_u2(pairs_b_base, g4, (2u * c + 2u) * 32u);
            } else {
                pairs_b_base = prl_advance_global_u8_ptr(pairs_b_base, 256ull);
                pq_b0_nxt    = prl_gload_u2(pairs_b_base, g4, 0u);
            }
            load_ub_8(pq_b0_nxt, ub);
            compute_half4(st, 1u, 0u, b_cur0, b_cur1); // 8 WMMAs hiding `ub` L0/IC latency!
            uint2 pq_a_nxt;
            if (c < 3u) {
                pq_a_nxt = prl_gload_u2(pairs_a_base, k4, (c + 1u) * 64u);
            } else {
                pairs_a_base = prl_advance_global_u8_ptr(pairs_a_base, 256ull);
                pq_a_nxt     = prl_gload_u2(pairs_a_base, k4, 0u);
            }
            finish_ub_to_scratch(ub);                  // `ub` dies while `pq_a_nxt` is in flight!
            regen_a_stage(nst, pq_a_nxt);              // `ua` loads -> SWAR -> `a_stage[nst]`
            compute_half4(st, 1u, 4u, b_cur0, b_cur1); // 8 WMMAs hiding `a_stage[nst]` + `b_scratch`!

            if (c == 3u) {
                fold_and_rotate_jp();
                slice_idx = __builtin_amdgcn_readfirstlane(slice_idx + 1u);
                if (check_cancel && ((s & 7u) == 7u)) {
                    if (tid == 0u) {
                        uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                        s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                    }
                }
            }
            prl_gfx11_lds_barrier();
            b_cur0 = load_b_scratch(0u);
            b_cur1 = load_b_scratch(1u);
        }

        if (check_cancel && ((s & 7u) == 7u)) {
            if (__builtin_amdgcn_readfirstlane(s_cancelled) != 0u) {
                cancelled = 1u;
                s = last_slice; // WG-uniform single-exit termination
            }
        }
    }

    if (cancelled != 0u) {
        return;
    }

    // Peeled final slice (`s == num_slices - 1`, zero out-of-bounds pair prefetches).
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t st  = c & 1u;
        const uint32_t nst = st ^ 1u;

        uint2 pq_b1 = prl_gload_u2(pairs_b_base, g4, (2u * c + 1u) * 32u);
        uint32_t ub[8];
        load_ub_8(pq_b1, ub);
        compute_half4(st, 0u, 0u, b_cur0, b_cur1);
        finish_ub_to_scratch(ub);
        compute_half4(st, 0u, 4u, b_cur0, b_cur1);
        prl_gfx11_wave_lds_wait();
        b_cur0 = load_b_scratch(0u);
        b_cur1 = load_b_scratch(1u);

        if (c < 3u) {
            uint2 pq_b0_nxt = prl_gload_u2(pairs_b_base, g4, (2u * c + 2u) * 32u);
            load_ub_8(pq_b0_nxt, ub);
            compute_half4(st, 1u, 0u, b_cur0, b_cur1);
            uint2 pq_a_nxt = prl_gload_u2(pairs_a_base, k4, (c + 1u) * 64u);
            finish_ub_to_scratch(ub);
            regen_a_stage(nst, pq_a_nxt);
            compute_half4(st, 1u, 4u, b_cur0, b_cur1);
            prl_gfx11_lds_barrier();
            b_cur0 = load_b_scratch(0u);
            b_cur1 = load_b_scratch(1u);
        } else {
            compute_half4(st, 1u, 0u, b_cur0, b_cur1);
            compute_half4(st, 1u, 4u, b_cur0, b_cur1);
            fold_and_rotate_jp();
            slice_idx = __builtin_amdgcn_readfirstlane(slice_idx + 1u);
        }
    }

    // Un-rotate 16-VGPR ring if `num_slices % 16 != 0` (skipped for all K multiples of 2048!).
    const uint32_t rem16 = __builtin_amdgcn_readfirstlane(slice_idx & 15u);
    if (rem16 != 0u) {
        prl_gfx11_lds_barrier();
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s_mem.ep_jp[(i + rem16) & 15u][tid] = jp[i];
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            jp[i] = s_mem.ep_jp[i][tid];
        }
    }

    // Epilogue: 256/256 (100%) parallel compact rolled BLAKE3 jackpot check & hit emission.
    const uint32_t ep_half  = (tid >> 4) & 1u;
    const uint32_t tile_row = macro_row_base + lane16;
    const uint32_t tile_col = macro_col_base + (wave_id << 5) + ep_half;
    if (tile_row + 112u < valid_rows_end && tile_col + 30u < n) {
        uint32_t seed_a[8];
        uint32_t bound_le[8];
        const uint32_t* seed_ptr = a_noise_seeds_words + (static_cast<uint64_t>(b_idx) << 3);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            seed_a[i]   = seed_ptr[i];
            bound_le[i] = bound_le_words[i];
        }
        const uint64_t nonce = (nonces != nullptr)
            ? nonces[b_idx]
            : (base_nonce + static_cast<uint64_t>(b_idx));
        prl_jackpot_hash_check_and_emit_compact(
            seed_a, bound_le, jp, nonce, tile_row, tile_col, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}
#endif // PRL_TARGET_GFX11

#else
// =============================================================================
// WAVE64 TRANSLATION UNIT (RDNA4 `gfx1200`/`gfx1201` Variant B: 512 th, 64 KiB)
// =============================================================================
// Compiled with `-mwavefrontsize64 -DPRL_RDNA_WMMA=1 -DPRL_RDNA4_WAVE64=1` and linked with the
// Wave32 TU into the single `amd-gfx120{0,1}-gemm-wmma-v1` HSACO ELF.
#if defined(PRL_TARGET_GFX12)

__device__ __forceinline__ void prl_gfx12_barrier_signal() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    // Wait for outstanding LDS writes before signaling the workgroup barrier.
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void prl_gfx12_barrier_wait() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_s_barrier_wait(-1);
#endif
}

__device__ __forceinline__ uint32_t wave64_xor_reduce_u32(uint32_t x) {
    x ^= shfl_xor_u32_w64(x, 32);
    x ^= shfl_xor_u32_w64(x, 16);
    x ^= shfl_xor_u32_w64(x, 8);
    x ^= shfl_xor_u32_w64(x, 4);
    x ^= shfl_xor_u32_w64(x, 2);
    x ^= shfl_xor_u32_w64(x, 1);
    return x;
}

__device__ __forceinline__ uint32_t wave64_half32_xor_reduce_u32(uint32_t x) {
    // On GFX12 Wave64 `v_wmma_i32_16x16x16_iu8`, rows `0..3` live in lanes `0..15`,
    // rows `4..7` in `32..47`, rows `8..11` in `16..31`, and rows `12..15` in `48..63`.
    // Reducing over deltas `{32, 8, 4, 2, 1}` independently reduces rows `0..7` (`((lane>>4)&1)==0`)
    // and rows `8..15` (`((lane>>4)&1)==1`).
    x ^= shfl_xor_u32_w64(x, 32);
    x ^= shfl_xor_u32_w64(x, 8);
    x ^= shfl_xor_u32_w64(x, 4);
    x ^= shfl_xor_u32_w64(x, 2);
    x ^= shfl_xor_u32_w64(x, 1);
    return x;
}

__device__ __forceinline__ void wave64_xor_reduce_16x12_quad(
    int32x4_t acc0,
    int32x4_t acc1,
    int32x4_t acc2,
    uint32_t  lane16,
    uint32_t& out_t0,
    uint32_t& out_t1,
    uint32_t& out_t2,
    uint32_t& out_t3
) {
    uint32_t c0 = fold_i32x4(acc0);
    uint32_t c1 = fold_i32x4(acc1);
    uint32_t c2 = fold_i32x4(acc2);
    uint32_t p0 = (lane16 < 12u) ? c0 : 0u;
    uint32_t p1 = ((lane16 >= 12u) ? c0 : 0u) ^ ((lane16 < 8u) ? c1 : 0u);
    uint32_t p2 = ((lane16 >= 8u) ? c1 : 0u) ^ ((lane16 < 4u) ? c2 : 0u);
    uint32_t p3 = (lane16 >= 4u) ? c2 : 0u;
    out_t0 = wave64_xor_reduce_u32(p0);
    out_t1 = wave64_xor_reduce_u32(p1);
    out_t2 = wave64_xor_reduce_u32(p2);
    out_t3 = wave64_xor_reduce_u32(p3);
}

// Wide `128 x 256` macro-tile (`128 x 192` for `16x12`), `512` threads/WG (`8` Wave64s:
// `2` M-waves x `4` N-waves -> each wave computes `4 x 4 = 16` `16x16` WMMA tiles),
// double-buffered `K=64` (`54 KiB <= 64 KiB` LDS) with GFX12 split barriers.
extern "C" __global__ __launch_bounds__(512, 1)
void prl_gemm_rdna4_wmma_wave64_slice(
    const int8_t*   __restrict__ noise_a,
    const int8_t*   __restrict__ noise_b_t,
    const uint32_t* __restrict__ a_noise_seed_words,
    const uint32_t* __restrict__ bound_le_words,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     tile_h,
    uint32_t                     tile_w,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint64_t                     nonce,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    constexpr uint32_t K64_PAD_WORDS = 18u; // 16 active words (64 B) + 2 pad words (8 B aligned)
    if (k == 0u || (k & 63u) != 0u || rank == 0u || (rank & 63u) != 0u) {
        return;
    }

    uint32_t shape_mode = 0u;
    uint32_t macro_w    = 256u;
    if (tile_h == 16u && tile_w == 16u)      { shape_mode = 1u; macro_w = 256u; }
    else if (tile_h == 8u && tile_w == 16u)  { shape_mode = 2u; macro_w = 256u; }
    else if (tile_h == 8u && tile_w == 32u)  { shape_mode = 3u; macro_w = 256u; }
    else if (tile_h == 16u && tile_w == 12u) { shape_mode = 4u; macro_w = 192u; }
    else                                     { return; }

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }

    uint32_t tile_m = 0u, tile_n = 0u;
    prl_swizzle_cta_mn(tile_m, tile_n);
    uint32_t macro_row_base = row_start + tile_m * 128u;
    uint32_t macro_col_base = tile_n * macro_w;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // 55,296 B (`54.0 KiB <= 64 KiB`) double-buffered K=64 LDS overlaid with 16 KiB jackpot table.
    __shared__ alignas(16) union {
        struct {
            int32_t a[2][128][K64_PAD_WORDS];
            int32_t b[2][256][K64_PAD_WORDS];
        } macro;
        uint32_t jp[256][16];
    } s_mem;
    __shared__ uint32_t s_seed_a[8];
    __shared__ uint32_t s_bound_le[8];
    __shared__ uint32_t s_cancelled;

    uint32_t tid = threadIdx.x; // 0..511
    if (tid < 8u) {
        s_seed_a[tid]   = a_noise_seed_words[tid];
        s_bound_le[tid] = bound_le_words[tid];
    }
    if (tid == 0u) {
        s_cancelled = 0u;
    }

    uint32_t wave_id = tid >> 6;   // 0..7 (2 M-waves x 4 N-waves)
    uint32_t lane    = tid & 63u;  // 0..63
    uint32_t lane16  = lane & 15u; // 0..15 (row/col within 16x16 WMMA tile)
    uint32_t grp     = lane >> 4;  // 0..3  (lane quarter; `grp & 1u` selects rows 0..7 vs 8..15)
    uint32_t q       = (((lane >> 4) & 1u) << 1) | (lane >> 5); // 0..3 (GFX12 Wave64 K/row quarter)

    uint32_t wm_idx  = wave_id >> 2; // 0..1 (64 rows/wave = 4 M-tiles)
    uint32_t wn_idx  = wave_id & 3u; // 0..3 (64 cols/wave = 4 N-tiles, or 48 cols = 3 for 16x12)
    uint32_t a_base  = (wm_idx << 6) + lane16;
    uint32_t b_base  = wn_idx * ((shape_mode == 4u) ? 48u : 64u) + lane16;

    // 512 threads load 128 A rows x 64 B (`uint4` x 4/row = 512 loads) + 256 B cols x 64 B (2 passes).
    uint32_t ld_r    = tid >> 2; // 0..127
    uint32_t ld_v4   = tid & 3u; // 0..3 (16-byte chunk of K=64)

    uint32_t g_a_row = macro_row_base + ld_r;
    bool     va      = (g_a_row < valid_rows_end);
    const int8_t* ptr_a  = noise_a   + static_cast<uint64_t>(g_a_row) * static_cast<uint64_t>(k) + (ld_v4 << 4);

    uint32_t g_b0    = macro_col_base + ld_r;
    uint32_t g_b1    = macro_col_base + ld_r + 128u;
    bool     vb0     = (ld_r < macro_w) && (g_b0 < n);
    bool     vb1     = ((ld_r + 128u) < macro_w) && (g_b1 < n);
    const int8_t* ptr_b0 = noise_b_t + static_cast<uint64_t>(g_b0) * static_cast<uint64_t>(k) + (ld_v4 << 4);
    const int8_t* ptr_b1 = noise_b_t + static_cast<uint64_t>(g_b1) * static_cast<uint64_t>(k) + (ld_v4 << 4);

    auto load_gmem = [&](uint32_t k_off, uint4& ga, uint4& gb0, uint4& gb1) {
        ga  = va  ? *reinterpret_cast<const uint4*>(ptr_a  + k_off) : uint4{0u, 0u, 0u, 0u};
        gb0 = vb0 ? *reinterpret_cast<const uint4*>(ptr_b0 + k_off) : uint4{0u, 0u, 0u, 0u};
        gb1 = vb1 ? *reinterpret_cast<const uint4*>(ptr_b1 + k_off) : uint4{0u, 0u, 0u, 0u};
    };

    auto store_smem = [&](uint32_t stage, const uint4& ga, const uint4& gb0, const uint4& gb1) {
        uint32_t w_off = ld_v4 << 2;
        s_mem.macro.a[stage][ld_r][w_off + 0u] = static_cast<int32_t>(ga.x);
        s_mem.macro.a[stage][ld_r][w_off + 1u] = static_cast<int32_t>(ga.y);
        s_mem.macro.a[stage][ld_r][w_off + 2u] = static_cast<int32_t>(ga.z);
        s_mem.macro.a[stage][ld_r][w_off + 3u] = static_cast<int32_t>(ga.w);

        s_mem.macro.b[stage][ld_r][w_off + 0u] = static_cast<int32_t>(gb0.x);
        s_mem.macro.b[stage][ld_r][w_off + 1u] = static_cast<int32_t>(gb0.y);
        s_mem.macro.b[stage][ld_r][w_off + 2u] = static_cast<int32_t>(gb0.z);
        s_mem.macro.b[stage][ld_r][w_off + 3u] = static_cast<int32_t>(gb0.w);

        s_mem.macro.b[stage][ld_r + 128u][w_off + 0u] = static_cast<int32_t>(gb1.x);
        s_mem.macro.b[stage][ld_r + 128u][w_off + 1u] = static_cast<int32_t>(gb1.y);
        s_mem.macro.b[stage][ld_r + 128u][w_off + 2u] = static_cast<int32_t>(gb1.z);
        s_mem.macro.b[stage][ld_r + 128u][w_off + 3u] = static_cast<int32_t>(gb1.w);
    };

    int32x4_t acc[4][4];
    #pragma unroll
    for (uint32_t m_i = 0u; m_i < 4u; ++m_i) {
        #pragma unroll
        for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
            acc[m_i][n_i] = {0, 0, 0, 0};
        }
    }
    uint32_t my_jp[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        my_jp[i] = 0u;
    }

    uint32_t slice_idx_mod16 = 0u;
    uint32_t rank_mask       = rank - 1u;
    uint32_t num_chunks      = k >> 6; // K=64 per chunk

    uint4 ga, gb0, gb1;
    load_gmem(0u, ga, gb0, gb1);
    store_smem(0u, ga, gb0, gb1);
    prl_gfx12_barrier_signal();
    prl_gfx12_barrier_wait();

    uint32_t cur_stage = 0u;
    for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
        uint32_t next_chunk = chunk + 1u;
        uint32_t next_stage = cur_stage ^ 1u;

        uint4 n_ga = {0u, 0u, 0u, 0u};
        uint4 n_gb0 = {0u, 0u, 0u, 0u};
        uint4 n_gb1 = {0u, 0u, 0u, 0u};
        if (next_chunk < num_chunks) {
            load_gmem(next_chunk << 6, n_ga, n_gb0, n_gb1);
        }

        uint32_t active_ntiles = (shape_mode == 4u) ? 3u : 4u;
        // 4 K16 steps x 16 WMMA tiles/wave = 64 `v_wmma_i32_16x16x16_iu8` per wave per K=64 chunk
        // (128/slice, 256 per 2 slices).
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kw = (ks << 2) + q;
            int32_t av[4] = {
                s_mem.macro.a[cur_stage][a_base + 0u][kw],
                s_mem.macro.a[cur_stage][a_base + 16u][kw],
                s_mem.macro.a[cur_stage][a_base + 32u][kw],
                s_mem.macro.a[cur_stage][a_base + 48u][kw]
            };
            #pragma unroll
            for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
                if (n_i < active_ntiles) {
                    int32_t bv = s_mem.macro.b[cur_stage][b_base + (n_i << 4)][kw];
                    #pragma unroll
                    for (uint32_t m_i = 0u; m_i < 4u; ++m_i) {
                        acc[m_i][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                            true, av[m_i], true, bv, acc[m_i][n_i], false
                        );
                    }
                }
            }
        }

        // Write next-chunk LDS early and fire GFX12 split barrier signal BEFORE register-only
        // slice XOR folding so barrier arrival overlaps with VALU XOR/shuffle work!
        bool poll_cancel = false;
        if (next_chunk < num_chunks) {
            store_smem(next_stage, n_ga, n_gb0, n_gb1);
            poll_cancel = ((chunk & 7u) == 0u) && (cancel_epoch_ptr != nullptr);
            if (poll_cancel && tid == 0u) {
                uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
            }
            prl_gfx12_barrier_signal();
        }

        if (((next_chunk << 6) & rank_mask) == 0u) {
            bool my_word = (lane16 == slice_idx_mod16);
            if (shape_mode == 1u) {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 4u; ++m_i) {
                    #pragma unroll
                    for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
                        uint32_t x = wave64_xor_reduce_u32(fold_i32x4(acc[m_i][n_i]));
                        if (my_word) {
                            uint32_t idx = (m_i << 2) + n_i;
                            my_jp[idx] = rotl32(my_jp[idx], 13u) ^ x;
                        }
                    }
                }
            } else if (shape_mode == 2u) {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 4u; ++m_i) {
                    #pragma unroll
                    for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
                        uint32_t x = wave64_half32_xor_reduce_u32(fold_i32x4(acc[m_i][n_i]));
                        if (my_word) {
                            uint32_t idx = (m_i << 2) + n_i;
                            my_jp[idx] = rotl32(my_jp[idx], 13u) ^ x;
                        }
                    }
                }
            } else if (shape_mode == 3u) {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 4u; ++m_i) {
                    #pragma unroll
                    for (uint32_t np = 0u; np < 2u; ++np) {
                        uint32_t x0 = wave64_half32_xor_reduce_u32(fold_i32x4(acc[m_i][np * 2u + 0u]));
                        uint32_t x1 = wave64_half32_xor_reduce_u32(fold_i32x4(acc[m_i][np * 2u + 1u]));
                        if (my_word) {
                            uint32_t idx = (m_i << 1) + np;
                            my_jp[idx] = rotl32(my_jp[idx], 13u) ^ (x0 ^ x1);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t m_i = 0u; m_i < 4u; ++m_i) {
                    uint32_t x0, x1, x2, x3;
                    wave64_xor_reduce_16x12_quad(
                        acc[m_i][0], acc[m_i][1], acc[m_i][2], lane16, x0, x1, x2, x3
                    );
                    if (my_word) {
                        uint32_t base = m_i << 2;
                        my_jp[base + 0u] = rotl32(my_jp[base + 0u], 13u) ^ x0;
                        my_jp[base + 1u] = rotl32(my_jp[base + 1u], 13u) ^ x1;
                        my_jp[base + 2u] = rotl32(my_jp[base + 2u], 13u) ^ x2;
                        my_jp[base + 3u] = rotl32(my_jp[base + 3u], 13u) ^ x3;
                    }
                }
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
        }

        if (next_chunk < num_chunks) {
            prl_gfx12_barrier_wait();
            if (poll_cancel && s_cancelled != 0u) {
                return;
            }
            cur_stage = next_stage;
        }
    }

    prl_gfx12_barrier_signal();
    prl_gfx12_barrier_wait();

    if (shape_mode == 1u || shape_mode == 4u) {
        if (lane < 16u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                s_mem.jp[wave_id * 16u + t][lane] = my_jp[t];
            }
        }
        prl_gfx12_barrier_signal();
        prl_gfx12_barrier_wait();
        if (tid < 128u) {
            uint32_t tw   = tid >> 4;
            uint32_t loc  = tid & 15u;
            uint32_t m_i  = loc >> 2;
            uint32_t n_i  = loc & 3u;
            uint32_t ht_r = macro_row_base + (((tw >> 2) * 4u + m_i) << 4);
            uint32_t ht_c = (shape_mode == 1u)
                ? (macro_col_base + (((tw & 3u) * 4u + n_i) << 4))
                : (macro_col_base + ((tw & 3u) * 4u + n_i) * 12u);
            if (ht_r + 16u <= valid_rows_end && ht_c + tile_w <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
    } else if (shape_mode == 2u) {
        if (lane < 32u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                s_mem.jp[wave_id * 32u + (t << 1) + (grp & 1u)][lane16] = my_jp[t];
            }
        }
        prl_gfx12_barrier_signal();
        prl_gfx12_barrier_wait();
        if (tid < 256u) {
            uint32_t tw   = tid >> 5;
            uint32_t loc  = tid & 31u;
            uint32_t widx = loc >> 1;
            uint32_t sub  = loc & 1u;
            uint32_t m_i  = widx >> 2;
            uint32_t n_i  = widx & 3u;
            uint32_t ht_r = macro_row_base + (((tw >> 2) * 4u + m_i) << 4) + (sub << 3);
            uint32_t ht_c = macro_col_base + (((tw & 3u) * 4u + n_i) << 4);
            if (ht_r + 8u <= valid_rows_end && ht_c + 16u <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
    } else {
        if (lane < 32u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                s_mem.jp[wave_id * 16u + (t << 1) + (grp & 1u)][lane16] = my_jp[t];
            }
        }
        prl_gfx12_barrier_signal();
        prl_gfx12_barrier_wait();
        if (tid < 128u) {
            uint32_t tw   = tid >> 4;
            uint32_t loc  = tid & 15u;
            uint32_t pidx = loc >> 1;
            uint32_t sub  = loc & 1u;
            uint32_t m_i  = pidx >> 1;
            uint32_t np   = pidx & 1u;
            uint32_t ht_r = macro_row_base + (((tw >> 2) * 4u + m_i) << 4) + (sub << 3);
            uint32_t ht_c = macro_col_base + (((tw & 3u) * 2u + np) << 5);
            if (ht_r + 8u <= valid_rows_end && ht_c + 32u <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) { jp_msg[i] = s_mem.jp[tid][i]; }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_r, ht_c, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
    }
}

// -----------------------------------------------------------------------------
// RDNA4 (`gfx1200`/`gfx1201`): Wave64 `512`-th `256x256` Strided `8x16` WMMA
// -----------------------------------------------------------------------------
// Wave64, `512` th/WG (`8` Wave64s = `2` M-halves x `4` N-waves), `256x256` macro-tile,
// `8M x 4N = 32` WMMAs/wave (`128` acc VGPRs), exact `64 KiB` (`65,536 B`) A-only + `jp` LDS
// (`0` B-LDS!), K=64 quad-step packing (1 `global_load_b128` / 1 `ds_load_b128` feeds 4
// consecutive `v_wmma_i32_16x16x16_iu8`), GFX12 split barriers (`s_barrier_signal -1` /
// `s_barrier_wait -1` overlapped with 64 WMMAs), swapped WMMA operands (`D_wmma = B * A^T`) ->
// 1 lane = 1 canonical strided `8x16` tile (`0` `ds_bpermute_b32`, 100% 512/512 epilogue util).
//
// Exact AMD GFX12 Wave64 `v_wmma_i32_16x16x16_iu8` lane mapping (verified via AMD
// `amd_matrix_instruction_calculator -a rdna4 -w 64`):
//   With swapped operands (`src0 = B`, `src1 = A`, `D_wmma[c, r] = C[r, c]`):
//     lane16 = lane & 15
//     q      = (((lane >> 4) & 1) << 1) | (lane >> 5)   // 0..3 -> {0, 8, 4, 12} cols!
//     row_in_16 = lane16
//     col_in_16 = 4 * q + {0, 1, 2, 3}
//
// Canonical `PeriodicPatternSpec` (verified against `pow_ref.rs`):
//   - Rows: `[(16, 8)]`          (period `128`, valid offsets `0..15` mod 128;
//                                 `tile_row = macro_row_base + wm*128 + lane16`)
//   - Cols: `[(1, 4), (16, 4)]`  (period `64`,  valid offsets `0, 4, 8, 12` mod 64;
//                                 `tile_col = macro_col_base + wn*64 + 4*q`)
//
// Expects `a_packed` from `prl_hip_gen_pack_a_rdna4_k64` and `b_packed` from
// `prl_hip_pack_b_rdna4_k64`. Supports multi-nonce batching via `blockIdx.z` (`batch_size >= 1`).
// Launch: grid = (n / 256, row_count / 256, batch_size), block = (512, 1, 1).
__device__ __forceinline__ void prl_gfx12_split_barrier_signal() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    // LDS-only split barrier: wait for DS writes (`s_wait_dscnt 0`) WITHOUT stalling
    // outstanding global `loadcnt` prefetches or emitting `global_inv` on read-only A/B!
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void prl_gfx12_split_barrier_wait() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_barrier_wait -1" ::: "memory");
#endif
}

extern "C" __global__ __launch_bounds__(512, 1)
void prl_gemm_rdna4_wmma_w64_strided_8x16(
    const int8_t*   __restrict__ a_packed,
    const int8_t*   __restrict__ b_packed,
    const uint32_t* __restrict__ a_noise_seeds_words,
    const uint32_t* __restrict__ bound_le_words,
    const uint64_t* __restrict__ nonces,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint32_t                     batch_size,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    uint32_t b_idx = blockIdx.z;
    if (b_idx >= batch_size || k == 0u || (k & 127u) != 0u || rank < 128u || (rank & (rank - 1u)) != 0u) {
        return;
    }

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }

    uint32_t tile_m = 0u, tile_n = 0u;
    prl_swizzle_cta_mn(tile_m, tile_n);
    uint32_t macro_row_base = row_start + (tile_m << 8);
    uint32_t macro_col_base = tile_n << 8;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // Exact `65,536 B` (`64.0 KiB`) static LDS (`0` extra shared bytes!).
    // `a_stage[2][2][512]`: 2 stages x 2 M-halves x 8 KiB = 32 KiB (`0..32768`).
    // `jp[16][512]`: 32 KiB (`32768..65536`, 0 bank conflicts).
    __shared__ alignas(16) struct {
        uint4    a_stage[2][2][512]; // [0x0000..0x8000) 32 KiB
        uint32_t jp[16][512];        // [0x8000..0x10000) 32 KiB
    } s_mem;

    uint32_t tid     = threadIdx.x; // 0..511
    uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6); // uniform 0..7 in SGPR!
    uint32_t wm      = wave_id >> 2;                             // uniform 0..1 in SGPR!
    uint32_t wn      = wave_id & 3u;                             // uniform 0..3 in SGPR!

    #pragma unroll
    for (uint32_t s = 0u; s < 16u; ++s) {
        s_mem.jp[s][tid] = 0u;
    }

    uint32_t num_m256 = search_m >> 8;
    uint32_t num_k64  = k >> 6;
    uint32_t m256     = macro_row_base >> 8;
    uint32_t n64      = (macro_col_base >> 6) + wn;

    // Uniform 64-bit SGPR global (`address_space(1)`) base pointers + minimal 32-bit VGPR offsets!
    prl_global_i8_t* a_base = prl_uniform_global_ptr(
        a_packed + ((static_cast<uint64_t>(b_idx) * static_cast<uint64_t>(num_m256) + m256)
                    * static_cast<uint64_t>(num_k64)) * 16384ull
    );
    prl_global_i8_t* b_base = prl_uniform_global_ptr(
        b_packed + (static_cast<uint64_t>(n64) * static_cast<uint64_t>(num_k64)) * 4096ull
    );

    // 32-bit `uint4` indices enable AMDGPU `saddr` mode (`global_load_b128 dst, voff, s[base] offset:IMM`)
    // with ZERO `v_add_co`! Passing explicit byte offset `a_voff = tid << 4` to LDS stores prevents
    // LLVM from synthesizing a redundant `12*tid + 4*tid` VGPR pair.
    uint32_t a_idx    = tid;        // 0..511 (`blockDim.x == 512`)
    uint32_t a_voff   = tid << 4;   // 0..8176 B (shared by `global_load_b128` + `ds_store_b128`)
    uint32_t b_idx_u4 = tid & 63u;  // 0..63

    auto store_a_lds = [&](uint32_t st, uint32_t half_m, uint4 val) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(
            reinterpret_cast<char*>(s_mem.a_stage[st][half_m]) + a_voff
        ) = val;
    };

    auto load_b_quad = [&](prl_global_i8_t* base, uint32_t chunk_off, uint4 out_b[4]) {
        out_b[0] = prl_gload_b128(base, b_idx_u4, chunk_off + 0u);
        out_b[1] = prl_gload_b128(base, b_idx_u4, chunk_off + 1024u);
        out_b[2] = prl_gload_b128(base, b_idx_u4, chunk_off + 2048u);
        out_b[3] = prl_gload_b128(base, b_idx_u4, chunk_off + 3072u);
    };

    int32x4_t acc[8][4];
    #pragma unroll
    for (uint32_t m_i = 0u; m_i < 8u; ++m_i) {
        acc[m_i][0] = {0, 0, 0, 0};
        acc[m_i][1] = {0, 0, 0, 0};
        acc[m_i][2] = {0, 0, 0, 0};
        acc[m_i][3] = {0, 0, 0, 0};
    }

    auto compute_4m = [&](uint32_t st, uint32_t m_start, const uint4 bq[4]) {
        #pragma unroll
        for (uint32_t pair = 0u; pair < 2u; ++pair) {
            uint32_t m0 = m_start + (pair << 1);
            uint32_t m1 = m0 + 1u;
            uint4 a0 = s_mem.a_stage[st][wm][(m0 << 6) + b_idx_u4];
            uint4 a1 = s_mem.a_stage[st][wm][(m1 << 6) + b_idx_u4];
            __builtin_amdgcn_sched_barrier(0);
            // Last-loaded-first (`a1` before `a0`, `bq[3]` before `bq[0]`): ONE combined
            // `s_wait_loadcnt_dscnt` / `s_wait_dscnt` retires all 4 `bq` + both `a0, a1` at once!
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].x), true, static_cast<int32_t>(a1.x), acc[m1][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].x), true, static_cast<int32_t>(a0.x), acc[m0][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].y), true, static_cast<int32_t>(a1.y), acc[m1][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].y), true, static_cast<int32_t>(a0.y), acc[m0][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].z), true, static_cast<int32_t>(a1.z), acc[m1][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].z), true, static_cast<int32_t>(a0.z), acc[m0][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m1][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].w), true, static_cast<int32_t>(a1.w), acc[m1][n_i], false);
            }
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m0][n_i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                    true, static_cast<int32_t>(bq[n_i].w), true, static_cast<int32_t>(a0.w), acc[m0][n_i], false);
            }
        }
    };

    auto fold_and_update_jp = [&](uint32_t& s_idx) __attribute__((always_inline)) {
        uint32_t slot = __builtin_amdgcn_readfirstlane(s_idx & 15u);
        uint32_t old  = s_mem.jp[slot][a_idx];
        uint32_t rot  = rotl32(old, 13u);
        s_mem.jp[slot][a_idx] = fold_128_rdna4_4way_with_init(acc, rot);
        s_idx = __builtin_amdgcn_readfirstlane(s_idx + 1u);
    };

    // Prologue: load first K=64 of A into stage 0 (`16 KiB` via 2 x `global_load_b128`),
    // fire GFX12 split barrier signal, overlap first K=64 quad of B (`4 x global_load_b128`).
    {
        uint4 ga0_p = prl_gload_b128(a_base, a_idx, 0u);
        uint4 ga1_p = prl_gload_b128(a_base, a_idx, 8192u);
        store_a_lds(0u, 1u, ga1_p);
        store_a_lds(0u, 0u, ga0_p);
    }
    prl_gfx12_split_barrier_signal();

    uint4 b_cur[4];
    load_b_quad(b_base, 0u, b_cur);
    prl_gfx12_split_barrier_wait();

    uint32_t num_slices       = k >> 7;
    uint32_t last_slice       = num_slices - 1u;
    uint32_t rank_slices_mask = (rank >> 7) - 1u;
    uint32_t slice_idx        = 0u;
    uint32_t cancelled        = 0u;
    bool     check_cancel     = (cancel_epoch_ptr != nullptr);

    // Hot loop: slices `0 .. num_slices - 2` (unconditional prefetches -> `b_cur` dies cleanly
    // at end of Half 0 saving 16 VGPRs, ZERO `has_next_slice` branches, single clean back-edge!).
    for (uint32_t s = 0u; s < last_slice; ++s) {
        // ── Half 0 (`K=0..63` of this slice): stage 0 -> stage 1 ──
        uint4 ga0_h0 = prl_gload_b128(a_base, a_idx, 16384u);
        uint4 ga1_h0 = prl_gload_b128(a_base, a_idx, 24576u);

        compute_4m(0u, 0u, b_cur); // 64 WMMAs hiding `ga0_h0`/`ga1_h0` global latency

        store_a_lds(1u, 1u, ga1_h0);
        store_a_lds(1u, 0u, ga0_h0);
        prl_gfx12_split_barrier_signal();

        uint4 b_nxt[4];
        load_b_quad(b_base, 4096u, b_nxt);

        compute_4m(0u, 4u, b_cur); // 64 WMMAs hiding BOTH `b_nxt` AND split barrier (`b_cur` dies!)
        __builtin_amdgcn_sched_barrier(0); // force `b_cur` (16 VGPRs) to die BEFORE Half 1's loads!
        prl_gfx12_split_barrier_wait();

        // ── Half 1 (`K=64..127` of this slice): stage 1 -> stage 0 ──
        a_base = prl_advance_global_ptr(a_base, 32768ull);
        b_base = prl_advance_global_ptr(b_base, 8192ull);

        uint4 ga0_h1 = prl_gload_b128(a_base, a_idx, 0u);
        uint4 ga1_h1 = prl_gload_b128(a_base, a_idx, 8192u);

        compute_4m(1u, 0u, b_nxt); // 64 WMMAs hiding next slice's `ga0_h1`/`ga1_h1`

        store_a_lds(0u, 1u, ga1_h1);
        store_a_lds(0u, 0u, ga0_h1);
        prl_gfx12_split_barrier_signal();

        load_b_quad(b_base, 0u, b_cur);

        compute_4m(1u, 4u, b_nxt); // 64 WMMAs hiding next slice's `b_cur` AND split barrier!
        __builtin_amdgcn_sched_barrier(0); // force `b_nxt` (16 VGPRs) to die BEFORE fold & Half 0!

        // Slice XOR fold (4-way `v_xor3_b32`, 0 shuffles!) overlapped with split barrier!
        if (((s + 1u) & rank_slices_mask) == 0u) {
            fold_and_update_jp(slice_idx);
        }

        prl_gfx12_split_barrier_wait();

        if (check_cancel && ((s & 7u) == 7u)) {
            // Static LDS is already exact 65,536 B (64 KiB hardware max): reuse 1 dead word
            // of `a_stage[1]` to broadcast the cancel flag uniformly across all 8 waves.
            // 1) Wait until every wave has finished reading `a_stage[1]` in `compute_4m(1, 4, b_nxt)`.
            prl_gfx12_split_barrier_signal();
            prl_gfx12_split_barrier_wait();
            if (tid == 0u) {
                uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                s_mem.a_stage[1][0][0].x = (cur_epoch != expected_epoch) ? 1u : 0u;
            }
            // 2) Publish the cancel flag to all 8 waves.
            prl_gfx12_split_barrier_signal();
            prl_gfx12_split_barrier_wait();
            uint32_t c_flag = __builtin_amdgcn_readfirstlane(s_mem.a_stage[1][0][0].x);
            asm volatile("" : "+s"(c_flag));
            // 3) Drain all reads of `a_stage[1][0][0].x` before any wave overwrites `a_stage[1]`.
            prl_gfx12_split_barrier_signal();
            prl_gfx12_split_barrier_wait();
            if (c_flag != 0u) {
                cancelled = 1u;
                s = last_slice; // single-exit termination on loop back-edge
            }
        }
    }

    if (cancelled != 0u) {
        return;
    }

    // Peeled final slice (`s == num_slices - 1`, no out-of-bounds next-slice prefetches).
    {
        uint4 ga0_f = prl_gload_b128(a_base, a_idx, 16384u);
        uint4 ga1_f = prl_gload_b128(a_base, a_idx, 24576u);
        compute_4m(0u, 0u, b_cur);
        store_a_lds(1u, 1u, ga1_f);
        store_a_lds(1u, 0u, ga0_f);
        prl_gfx12_split_barrier_signal();

        uint4 b_nxt[4];
        load_b_quad(b_base, 4096u, b_nxt);
        compute_4m(0u, 4u, b_cur);
        __builtin_amdgcn_sched_barrier(0);
        prl_gfx12_split_barrier_wait();

        compute_4m(1u, 0u, b_nxt);
        compute_4m(1u, 4u, b_nxt);
        __builtin_amdgcn_sched_barrier(0);
        if ((num_slices & rank_slices_mask) == 0u) {
            fold_and_update_jp(slice_idx);
        }
    }

    // Epilogue: 512/512 (100%) parallel BLAKE3 jackpot hash & hit emission.
    uint32_t ep_tid    = tid;
    uint32_t ep_lane   = tid & 63u;
    uint32_t ep_lane16 = ep_lane & 15u;
    uint32_t q         = (((ep_lane >> 4) & 1u) << 1) | (ep_lane >> 5); // exact GFX12 W64 col quarter!
    uint32_t tile_row  = macro_row_base + (wm << 7) + ep_lane16;
    uint32_t tile_col  = macro_col_base + (wn << 6) + (q << 2);
    if (tile_row + 112u < valid_rows_end && tile_col + 51u < n) {
        uint32_t jp_msg[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            jp_msg[i] = s_mem.jp[i][ep_tid];
        }

        uint32_t seed_a[8];
        uint32_t bound_le[8];
        const uint32_t* seed_ptr = a_noise_seeds_words + (static_cast<uint64_t>(b_idx) << 3);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            seed_a[i]   = seed_ptr[i];
            bound_le[i] = bound_le_words[i];
        }
        uint64_t nonce = nonces[b_idx];
        jackpot_hash_check_and_emit(
            seed_a, bound_le, jp_msg, nonce, tile_row, tile_col, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}

// -----------------------------------------------------------------------------
// RDNA4 (`gfx1200`/`gfx1201`): Wave64 `512`-th `256x256` Basis-Resident Rank-128
// Strided `8x16` WMMA (`base_fill = +63`, `< 34 MiB` VRAM, 0 GiB dense B, 0 B B-LDS!)
// -----------------------------------------------------------------------------
// Wave64, `512` th/WG (`8` Wave64s = `2` M-halves x `4` N-waves), `256x256` macro-tile,
// `8M x 4N = 32` WMMAs/wave (`128` acc VGPRs), `48.0 KiB` (`<= 64 KiB`) static LDS ->
// `2 WGs/WGP = 1 WG/CU = 4 Wave64s/SIMD` at `<= 192` VGPRs:
//   - `u_a[2][2][128][16]`      (`32 KiB`): rank-major unsigned `[0..63]` `U_A` in LDS
//   - `a_stage[2][2][2][2][64]` (`16 KiB`): double-buffered K=32 4-way cooperative A-stage
//   - `s_cancelled`             (` 4 B`  ): dedicated WG-uniform cancel broadcast (0 extra barriers!)
//   - `jp[0..15]`               (`16` VGPRs): rotating 16-VGPR jackpot ring (0 B LDS in hot loop!)
// `U_B` (`8 KiB`/wave, `16 KiB`/CU -> 100% L0 vector cache + `32 MiB` Infinity Cache resident!)
// streams via claused `global_load_b32` (`saddr`, 0 `v_add_co`) + single-insn `v_xad_u32` SWAR
// `+63` diff + `8 x v_perm_b32` 4x4 byte transpose DIRECTLY into `b0..b3` WMMA VGPRs with
// **ZERO B-LDS (`0 B`)**, **ZERO `ds_bpermute`**, **ZERO VGPR spills**, and GFX12 split
// barriers (`s_barrier_signal -1` / `s_barrier_wait -1`) overlapped with 32 WMMAs (`512+` cycles)!
//
// Exact AMD GFX12 Wave64 `v_wmma_i32_16x16x16_iu8` lane-quarter mapping:
//   `q = (((lane >> 4) & 1) << 1) | (lane >> 5)` (lanes 16..31 -> q=2, 32..47 -> q=1)
// Canonical `PeriodicPatternSpec` (verified against `pow_ref.rs` at `base_fill = +63`):
//   - Rows: `[(16, 8)]`         (`period = 128`, `tile_row = macro_row_base + wm*128 + lane16`)
//   - Cols: `[(1, 4), (16, 4)]` (`period = 64`,  `tile_col = macro_col_base + wn*64 + 4*q`)
//
// Expects `basis_a_rm` + `pairs_a` from `prl_hip_seeds_pack_a_rdna4_rm`, `basis_b_rm` from
// `prl_hip_gen_basis_b_rdna4_rm`, and `pairs_b` from `prl_hip_gen_pairs`.
// Launch: grid = (ceil(n / 256), ceil(row_count / 256), batch_size), block = (512, 1, 1).
extern "C" __global__ __launch_bounds__(512, 1)
void prl_gemm_rdna4_wmma_w64_basis_strided_8x16(
    const uint8_t*  __restrict__ basis_a_rm,          // [batch_size][ceil(search_m/256)][32768 B]
    const uint16_t* __restrict__ pairs_a,             // [batch_size][k] (pos | neg << 8)
    const uint8_t*  __restrict__ basis_b_rm,          // [ceil(n/64)][8192 B]
    const uint16_t* __restrict__ pairs_b,             // [k] (pos | neg << 8)
    const uint32_t* __restrict__ a_noise_seeds_words, // [batch_size][8]
    const uint32_t* __restrict__ bound_le_words,      // [8]
    const uint64_t* __restrict__ nonces,              // [batch_size], or nullptr -> base_nonce + blockIdx.z
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,                   // multiple of 128, >= 128
    uint32_t                     rank,                // must be 128
    uint32_t                     row_start,           // multiple of 256
    uint32_t                     row_count,
    uint32_t                     batch_size,          // == gridDim.z (>= 1)
    uint64_t                     base_nonce,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,    // nullable
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    const uint32_t b_idx = blockIdx.z;
    if (b_idx >= batch_size || rank != 128u || k == 0u || (k & 127u) != 0u || (row_start & 255u) != 0u) {
        return;
    }

    // Strict M-major CTA order (`tile_m` fastest): concurrently resident WGs share one 32 KiB U_B tile.
    const uint32_t bid    = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t tile_n = bid / gridDim.y;
    const uint32_t tile_m = bid - tile_n * gridDim.y;

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }
    const uint32_t macro_row_base = row_start + (tile_m << 8);
    const uint32_t macro_col_base = tile_n << 8;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // Exact `49,152 B` (`48.0 KiB`) + `4 B` `s_cancelled` <= `64 KiB` -> `2 WGs/WGP = 1 WG/CU`!
    __shared__ alignas(16) union {
        struct {
            uint32_t u_a[2][2][128][16];      // [0x0000..0x8000) 32 KiB (`wm`, `mq`, `rank`, `lane16`)
            uint4    a_stage[2][2][2][2][64]; // [0x8000..0xC000) 16 KiB (`st`, `wm`, `ks`, `mq`, `lane`)
        } st;
        uint32_t ep_jp[16][512];              // [0x0000..0x8000) 32 KiB (epilogue un-rotation only)
    } s_mem;
    __shared__ uint32_t s_cancelled;

    const uint32_t tid     = threadIdx.x; // 0..511
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6); // uniform 0..7 in SGPR!
    const uint32_t wm      = wave_id >> 2;                             // uniform 0..1 in SGPR!
    const uint32_t wn      = wave_id & 3u;                             // uniform 0..3 in SGPR!
    const uint32_t prod_ks = wn >> 1;                                  // uniform 0..1 in SGPR!
    const uint32_t prod_mq = wn & 1u;                                  // uniform 0..1 in SGPR!

    const uint32_t lane    = tid & 63u;   // 0..63
    const uint32_t lane16  = lane & 15u;  // 0..15
    // Exact GFX12 Wave64 lane-quarter bit order: lanes 16..31 -> q=2, 32..47 -> q=1!
    const uint32_t q       = (((lane >> 4) & 1u) << 1) | (lane >> 5);

    // 1. One-shot coalesced `32 KiB` `U_A` tile load (`4 x global_load_b128` -> `4 x ds_store_b128`).
    const uint32_t num_m256_total = (search_m + 255u) >> 8;
    const uint32_t m256           = macro_row_base >> 8;
    const uint64_t ua_tile_linear = static_cast<uint64_t>(b_idx) * static_cast<uint64_t>(num_m256_total)
                                  + static_cast<uint64_t>(m256);
    {
        const uint4* src_ua = reinterpret_cast<const uint4*>(basis_a_rm + (ua_tile_linear << 15));
        uint4*       dst_ua = reinterpret_cast<uint4*>(s_mem.st.u_a);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dst_ua[(i << 9) + tid] = src_ua[(i << 9) + tid];
        }
    }
    if (tid == 0u) {
        s_cancelled = 0u;
    }

    // Clamp `n64` to valid `basis_b_rm` bounds for non-256-multiple `n` safety (epilogue masks OOB).
    const uint32_t max_n64 = ((n + 63u) >> 6) - 1u;
    const uint32_t raw_n64 = (macro_col_base >> 6) + wn;
    const uint32_t n64     = (raw_n64 <= max_n64) ? raw_n64 : max_n64;

    // Uniform 64-bit SGPR global (`address_space(1)`) base pointers for `saddr` mode (0 `v_add_co`).
    prl_global_u8_t* u_b_base     = prl_uniform_global_u8_ptr(basis_b_rm + (static_cast<uint64_t>(n64) << 13));
    prl_global_u8_t* pairs_b_base = prl_uniform_global_u8_ptr(pairs_b);
    prl_global_u8_t* pairs_a_base = prl_uniform_global_u8_ptr(
        pairs_a + static_cast<uint64_t>(b_idx) * static_cast<uint64_t>(k) + (prod_ks << 4)
    );
    const uint32_t s_c3f = prl_sgpr_const_u32(0x3F3F3F3Fu);
    // Direct byte offsets (`bits 6..12 == 0` so `| ((rank << 6) & 0x1FC0)` is exact!).
    const uint32_t lane16_byte  = lane16 << 2;
    const uint32_t ua_base_byte = (((wm << 1) | prod_mq) << 13) | lane16_byte;

    auto load_ub_8 = [&](uint2 pq, uint32_t out_ub[8]) __attribute__((always_inline)) {
        // Direct byte offset `(rank << 6) | lane16_byte` -> 2 VALU ops/rank (0 redundant `<< 2`!).
        uint32_t o0 = ((pq.x << 6) & 0x1FC0u) | lane16_byte;
        uint32_t o1 = ((pq.x >> 2) & 0x1FC0u) | lane16_byte;
        uint32_t o2 = ((pq.x >> 10) & 0x1FC0u) | lane16_byte;
        uint32_t o3 = ((pq.x >> 18) & 0x1FC0u) | lane16_byte;
        uint32_t o4 = ((pq.y << 6) & 0x1FC0u) | lane16_byte;
        uint32_t o5 = ((pq.y >> 2) & 0x1FC0u) | lane16_byte;
        uint32_t o6 = ((pq.y >> 10) & 0x1FC0u) | lane16_byte;
        uint32_t o7 = ((pq.y >> 18) & 0x1FC0u) | lane16_byte;
        __builtin_amdgcn_sched_barrier(0);
        out_ub[0] = prl_gload_u32_boff(u_b_base, o0);
        out_ub[1] = prl_gload_u32_boff(u_b_base, o1);
        out_ub[2] = prl_gload_u32_boff(u_b_base, o2);
        out_ub[3] = prl_gload_u32_boff(u_b_base, o3);
        out_ub[4] = prl_gload_u32_boff(u_b_base, o4);
        out_ub[5] = prl_gload_u32_boff(u_b_base, o5);
        out_ub[6] = prl_gload_u32_boff(u_b_base, o6);
        out_ub[7] = prl_gload_u32_boff(u_b_base, o7);
        __builtin_amdgcn_sched_barrier(0);
    };

    auto finish_ub_to_reg = [&](const uint32_t ub[8]) __attribute__((always_inline)) -> uint4 {
        // Last-loaded-first (`ub[6..7]` -> `ub[0..1]`): ONE `s_wait_loadcnt 0` instead of 4!
        uint32_t d3 = prl_swar_diff_plus63(ub[6], ub[7], s_c3f);
        uint32_t d2 = prl_swar_diff_plus63(ub[4], ub[5], s_c3f);
        uint32_t d1 = prl_swar_diff_plus63(ub[2], ub[3], s_c3f);
        uint32_t d0 = prl_swar_diff_plus63(ub[0], ub[1], s_c3f);
        return prl_transpose_4x4_bytes(d0, d1, d2, d3);
    };

    auto regen_a_stage = [&](uint32_t dst_st, uint2 pq_a) __attribute__((always_inline)) {
        // Direct LDS byte offset via `v_and_or_b32` -> 2 VALU ops/rank (0 `v_add_nc_u32`!).
        uint32_t o0 = prl_and_or_u32(pq_a.x << 6,  0x1FC0u, ua_base_byte);
        uint32_t o1 = prl_and_or_u32(pq_a.x >> 2,  0x1FC0u, ua_base_byte);
        uint32_t o2 = prl_and_or_u32(pq_a.x >> 10, 0x1FC0u, ua_base_byte);
        uint32_t o3 = prl_and_or_u32(pq_a.x >> 18, 0x1FC0u, ua_base_byte);
        uint32_t o4 = prl_and_or_u32(pq_a.y << 6,  0x1FC0u, ua_base_byte);
        uint32_t o5 = prl_and_or_u32(pq_a.y >> 2,  0x1FC0u, ua_base_byte);
        uint32_t o6 = prl_and_or_u32(pq_a.y >> 10, 0x1FC0u, ua_base_byte);
        uint32_t o7 = prl_and_or_u32(pq_a.y >> 18, 0x1FC0u, ua_base_byte);
        __builtin_amdgcn_sched_barrier(0);
        uint32_t ua0 = prl_lds_load_u32_boff(s_mem.st.u_a, o0);
        uint32_t ua1 = prl_lds_load_u32_boff(s_mem.st.u_a, o1);
        uint32_t ua2 = prl_lds_load_u32_boff(s_mem.st.u_a, o2);
        uint32_t ua3 = prl_lds_load_u32_boff(s_mem.st.u_a, o3);
        uint32_t ua4 = prl_lds_load_u32_boff(s_mem.st.u_a, o4);
        uint32_t ua5 = prl_lds_load_u32_boff(s_mem.st.u_a, o5);
        uint32_t ua6 = prl_lds_load_u32_boff(s_mem.st.u_a, o6);
        uint32_t ua7 = prl_lds_load_u32_boff(s_mem.st.u_a, o7);
        __builtin_amdgcn_sched_barrier(0);
        // Last-loaded-first (`ua6..7` -> `ua0..1`): ONE `s_wait_dscnt 0` instead of 4!
        uint32_t d3 = prl_swar_diff_plus63(ua6, ua7, s_c3f);
        uint32_t d2 = prl_swar_diff_plus63(ua4, ua5, s_c3f);
        uint32_t d1 = prl_swar_diff_plus63(ua2, ua3, s_c3f);
        uint32_t d0 = prl_swar_diff_plus63(ua0, ua1, s_c3f);
        s_mem.st.a_stage[dst_st][wm][prod_ks][prod_mq][lane] = prl_transpose_4x4_bytes(d0, d1, d2, d3);
    };

    int32x4_t acc[8][4];
    #pragma unroll
    for (uint32_t m_i = 0u; m_i < 8u; ++m_i) {
        acc[m_i][0] = {0, 0, 0, 0};
        acc[m_i][1] = {0, 0, 0, 0};
        acc[m_i][2] = {0, 0, 0, 0};
        acc[m_i][3] = {0, 0, 0, 0};
    }

    // 16-VGPR rotating jackpot ring (0 B LDS in hot loop!).
    uint32_t jp[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        jp[i] = 0u;
    }

    auto wmma_4m = [&](uint32_t m_off, uint4 a4, uint4 b4) __attribute__((always_inline)) {
        int32_t av[4] = {
            static_cast<int32_t>(a4.x), static_cast<int32_t>(a4.y),
            static_cast<int32_t>(a4.z), static_cast<int32_t>(a4.w)
        };
        int32_t bv[4] = {
            static_cast<int32_t>(b4.x), static_cast<int32_t>(b4.y),
            static_cast<int32_t>(b4.z), static_cast<int32_t>(b4.w)
        };
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int m_i = 3; m_i >= 0; --m_i) {
            #pragma unroll
            for (int n_i = 3; n_i >= 0; --n_i) {
                acc[m_off + static_cast<uint32_t>(m_i)][n_i] =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                        true, bv[n_i], true, av[m_i],
                        acc[m_off + static_cast<uint32_t>(m_i)][n_i], false
                    );
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    auto fold_and_rotate_jp = [&]() __attribute__((always_inline)) {
        uint32_t nxt = fold_128_rdna4_4way_with_init(acc, rotl32(jp[0], 13u));
        #pragma unroll
        for (uint32_t i = 0u; i < 15u; ++i) {
            jp[i] = jp[i + 1u];
        }
        jp[15] = nxt;
    };

    // Prologue: publish `U_A` in LDS, then build chunk-0 `a_stage[0]` and `b_cur` in registers.
    uint2 pq_b_init = prl_gload_u2(pairs_b_base, q, 0u);
    uint2 pq_a_init = prl_gload_u2(pairs_a_base, q, 0u);
    prl_gfx12_split_barrier_signal();
    uint32_t ub_init[8];
    load_ub_8(pq_b_init, ub_init);
    prl_gfx12_split_barrier_wait(); // `s_mem.st.u_a` now 100% visible!

    regen_a_stage(0u, pq_a_init);
    prl_gfx12_split_barrier_signal();
    uint4 b_cur = finish_ub_to_reg(ub_init);
    prl_gfx12_split_barrier_wait(); // `s_mem.st.a_stage[0]` now 100% visible!

    const uint32_t num_slices = k >> 7;
    const uint32_t last_slice = num_slices - 1u;
    uint32_t slice_idx        = 0u;
    uint32_t cancelled        = 0u;
    const bool check_cancel   = (cancel_epoch_ptr != nullptr);

    // Hot loop: slices `0 .. num_slices - 2` (unconditional next-chunk prefetches, ZERO tail branches).
    for (uint32_t s = 0u; s < last_slice; ++s) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t st  = c & 1u;
            const uint32_t nst = st ^ 1u;

            // ── ks = 0: load A[st][0], prefetch U_B for ks = 1, regen A[nst], run 32 WMMAs ──
            uint4 a0_lo = s_mem.st.a_stage[st][wm][0][0][lane];
            uint4 a0_hi = s_mem.st.a_stage[st][wm][0][1][lane];

            uint2 pq_b1 = prl_gload_u2(pairs_b_base, q, (2u * c + 1u) * 32u);
            uint32_t ub[8];
            load_ub_8(pq_b1, ub);

            uint2 pq_a_nxt;
            if (c < 3u) {
                pq_a_nxt = prl_gload_u2(pairs_a_base, q, (c + 1u) * 64u);
            } else {
                pairs_a_base = prl_advance_global_u8_ptr(pairs_a_base, 256ull);
                pq_a_nxt     = prl_gload_u2(pairs_a_base, q, 0u);
            }

            wmma_4m(0u, a0_lo, b_cur);                 // 16 WMMAs (`256` cycles hiding `ub` + `pq_a_nxt`!)
            uint4 b_nxt = finish_ub_to_reg(ub);        // `ub` (8 VGPRs) -> `b_nxt` (4 VGPRs)!
            regen_a_stage(nst, pq_a_nxt);              // writes `a_stage[nst]` (`ua` dies!)
            uint2 pq_b0_nxt;
            if (c < 3u) {
                pq_b0_nxt = prl_gload_u2(pairs_b_base, q, (2u * c + 2u) * 32u);
            } else {
                pairs_b_base = prl_advance_global_u8_ptr(pairs_b_base, 256ull);
                pq_b0_nxt    = prl_gload_u2(pairs_b_base, q, 0u);
            }
            wmma_4m(4u, a0_hi, b_cur);                 // 16 WMMAs hiding `pq_b0_nxt` (`b_cur` dies!)

            // ── ks = 1: load A[st][1], signal split barrier (ALL A[st] reads & A[nst] writes done!),
            //            prefetch next chunk's U_B, run 32 WMMAs + fold hiding split barrier! ──
            uint4 a1_lo = s_mem.st.a_stage[st][wm][1][0][lane];
            uint4 a1_hi = s_mem.st.a_stage[st][wm][1][1][lane];

            if (c == 3u && check_cancel && ((s & 7u) == 7u)) {
                if (tid == 0u) {
                    uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
            }
            prl_gfx12_split_barrier_signal();

            load_ub_8(pq_b0_nxt, ub);                  // `pq_b0_nxt` ALREADY arrived (0 wait!)

            wmma_4m(0u, a1_lo, b_nxt);                 // 16 WMMAs (`256` cycles hiding `ub` + barrier!)
            wmma_4m(4u, a1_hi, b_nxt);                 // 16 WMMAs (`256` cycles hiding `ub` + barrier!)
            b_cur = finish_ub_to_reg(ub);              // `ub` dies -> `b_cur` ready for next chunk!

            if (c == 3u) {
                fold_and_rotate_jp();                  // 64 `v_xor3` overlapped with split barrier!
                slice_idx = __builtin_amdgcn_readfirstlane(slice_idx + 1u);
            }

            prl_gfx12_split_barrier_wait();
        }

        if (check_cancel && ((s & 7u) == 7u)) {
            if (__builtin_amdgcn_readfirstlane(s_cancelled) != 0u) {
                cancelled = 1u;
                s = last_slice; // WG-uniform single-exit termination
            }
        }
    }

    if (cancelled != 0u) {
        return;
    }

    // Peeled final slice (`s == num_slices - 1`, zero out-of-bounds pair prefetches).
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t st  = c & 1u;
        const uint32_t nst = st ^ 1u;

        uint4 a0_lo = s_mem.st.a_stage[st][wm][0][0][lane];
        uint4 a0_hi = s_mem.st.a_stage[st][wm][0][1][lane];

        uint2 pq_b1 = prl_gload_u2(pairs_b_base, q, (2u * c + 1u) * 32u);
        uint32_t ub[8];
        load_ub_8(pq_b1, ub);

        uint2 pq_a_nxt = {0u, 0u};
        if (c < 3u) {
            pq_a_nxt = prl_gload_u2(pairs_a_base, q, (c + 1u) * 64u);
        }

        wmma_4m(0u, a0_lo, b_cur);
        uint4 b_nxt = finish_ub_to_reg(ub);
        if (c < 3u) {
            regen_a_stage(nst, pq_a_nxt);
        }
        wmma_4m(4u, a0_hi, b_cur);

        uint4 a1_lo = s_mem.st.a_stage[st][wm][1][0][lane];
        uint4 a1_hi = s_mem.st.a_stage[st][wm][1][1][lane];

        if (c < 3u) {
            prl_gfx12_split_barrier_signal();
            uint2 pq_b0_nxt = prl_gload_u2(pairs_b_base, q, (2u * c + 2u) * 32u);
            load_ub_8(pq_b0_nxt, ub);
            wmma_4m(0u, a1_lo, b_nxt);
            wmma_4m(4u, a1_hi, b_nxt);
            b_cur = finish_ub_to_reg(ub);
            prl_gfx12_split_barrier_wait();
        } else {
            wmma_4m(0u, a1_lo, b_nxt);
            wmma_4m(4u, a1_hi, b_nxt);
            fold_and_rotate_jp();
            slice_idx = __builtin_amdgcn_readfirstlane(slice_idx + 1u);
        }
    }

    // Un-rotate 16-VGPR ring if `num_slices % 16 != 0` (skipped for all K multiples of 2048!).
    const uint32_t rem16 = __builtin_amdgcn_readfirstlane(slice_idx & 15u);
    if (rem16 != 0u) {
        prl_gfx12_split_barrier_signal();
        prl_gfx12_split_barrier_wait();
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s_mem.ep_jp[(i + rem16) & 15u][tid] = jp[i];
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            jp[i] = s_mem.ep_jp[i][tid];
        }
    }

    // Epilogue: 512/512 (100%) parallel compact rolled BLAKE3 jackpot check & hit emission.
    const uint32_t tile_row = macro_row_base + (wm << 7) + lane16;
    const uint32_t tile_col = macro_col_base + (wn << 6) + (q << 2);
    if (tile_row + 112u < valid_rows_end && tile_col + 51u < n) {
        uint32_t seed_a[8];
        uint32_t bound_le[8];
        const uint32_t* seed_ptr = a_noise_seeds_words + (static_cast<uint64_t>(b_idx) << 3);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            seed_a[i]   = seed_ptr[i];
            bound_le[i] = bound_le_words[i];
        }
        const uint64_t nonce = (nonces != nullptr)
            ? nonces[b_idx]
            : (base_nonce + static_cast<uint64_t>(b_idx));
        prl_jackpot_hash_check_and_emit_compact(
            seed_a, bound_le, jp, nonce, tile_row, tile_col, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}
#endif // PRL_TARGET_GFX12
#endif // PRL_RDNA4_WAVE64
