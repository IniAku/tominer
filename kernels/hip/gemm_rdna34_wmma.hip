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

#else
// =============================================================================
// WAVE64 TRANSLATION UNIT (RDNA4 `gfx1200`/`gfx1201` Variant B: 512 th, 64 KiB)
// =============================================================================
// Compiled with `-mwavefrontsize64 -DPRL_RDNA_WMMA=1 -DPRL_RDNA4_WAVE64=1` and linked with the
// Wave32 TU into the single `amd-gfx120{0,1}-gemm-wmma-v1` HSACO ELF.
#if defined(PRL_TARGET_GFX12)

__device__ __forceinline__ void prl_gfx12_barrier_signal() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_s_barrier_signal(-1);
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
    // Reduces independently within lanes `0..31` (rows `0..7`) and lanes `32..63` (rows `8..15`).
    x ^= shfl_xor_u32_w64(x, 16);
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
    uint32_t grp     = lane >> 4;  // 0..3  (4-byte K-quarter + 4-row C-quarter)
    uint32_t half32  = lane >> 5;  // 0..1  (0 = rows 0..7, 1 = rows 8..15)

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
            uint32_t kw = (ks << 2) + grp;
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
        if (grp == 0u || grp == 2u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                s_mem.jp[wave_id * 32u + (t << 1) + half32][lane16] = my_jp[t];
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
        if (grp == 0u || grp == 2u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                s_mem.jp[wave_id * 16u + (t << 1) + half32][lane16] = my_jp[t];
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
#endif // PRL_TARGET_GFX12
#endif // PRL_RDNA4_WAVE64
