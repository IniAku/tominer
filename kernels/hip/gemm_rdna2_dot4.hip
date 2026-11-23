// Clean-room AMD RDNA2 Wave32 `v_dot4_i32_i8` NoisyGEMM + Keyed-BLAKE3 Jackpot Kernels.
// Compiled offline with `-mno-wavefrontsize64 -DPRL_RDNA2_DOT4=1`.
//
// Entry points:
// 1. `prl_gemm_rdna2_dot4_slice` (19-arg dense ABI):
//    - Double-buffered `33.8 KiB` LDS (1 `__syncthreads()` per K=64 chunk, overlapping next-chunk
//      global `uint4` loads with `1024 x v_dot4c_i32_i8`, aligned for `ds_write2st64_b32` and
//      `ds_read_b128`), M-major CTA swizzle (`GROUP_N = 4`), `v_xor3_b32` + `v_alignbit_b32`
//      epilogue, and native macro-tile fast paths for `16x16`, `8x16`, `8x32` (`128x128`), and
//      `16x12` (`128x96`) with zero scalar fallback when dispatched with macro-tile grid dims.
// 2. `prl_gemm_rdna2_dot4_basis_slice` (21-arg rank-128 basis-gather ABI):
//    - Keeps rank-128 `U_B` (`N x 128`, ~`32 MiB` at `N=262144` — inside RX 6700 XT's 96 MiB
//      Infinity Cache!) and `U_A` (`M x 128`, or dense `noise_a` when `pairs_a == nullptr`)
//      resident in zero-bank-conflict padded LDS (`50.7 KiB` total with double-buffered K=32
//      staging, 1 barrier per K=32 chunk), eliminating `2 GiB` dense `noise_b_t` VRAM thrashing
//      while maintaining 100% bit-exact parity with `pow_ref.rs`.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "common/blake3_device.h"
#include "common/pearl_math.h"

using namespace tominer::blake3;
using namespace tominer::pearl;

__device__ __forceinline__ int32_t prl_sdot4_nowrap(int32_t a4, int32_t b4, int32_t acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a4, true, b4, acc, false);
#else
    return __builtin_amdgcn_sdot4(a4, b4, acc, false);
#endif
}

__device__ __forceinline__ uint32_t fold_acc_8x8(const int32_t acc[8][8]) {
    uint32_t r0 = xor_fold8_u32(
        static_cast<uint32_t>(acc[0][0]), static_cast<uint32_t>(acc[0][1]),
        static_cast<uint32_t>(acc[0][2]), static_cast<uint32_t>(acc[0][3]),
        static_cast<uint32_t>(acc[0][4]), static_cast<uint32_t>(acc[0][5]),
        static_cast<uint32_t>(acc[0][6]), static_cast<uint32_t>(acc[0][7])
    );
    uint32_t r1 = xor_fold8_u32(
        static_cast<uint32_t>(acc[1][0]), static_cast<uint32_t>(acc[1][1]),
        static_cast<uint32_t>(acc[1][2]), static_cast<uint32_t>(acc[1][3]),
        static_cast<uint32_t>(acc[1][4]), static_cast<uint32_t>(acc[1][5]),
        static_cast<uint32_t>(acc[1][6]), static_cast<uint32_t>(acc[1][7])
    );
    uint32_t r2 = xor_fold8_u32(
        static_cast<uint32_t>(acc[2][0]), static_cast<uint32_t>(acc[2][1]),
        static_cast<uint32_t>(acc[2][2]), static_cast<uint32_t>(acc[2][3]),
        static_cast<uint32_t>(acc[2][4]), static_cast<uint32_t>(acc[2][5]),
        static_cast<uint32_t>(acc[2][6]), static_cast<uint32_t>(acc[2][7])
    );
    uint32_t r3 = xor_fold8_u32(
        static_cast<uint32_t>(acc[3][0]), static_cast<uint32_t>(acc[3][1]),
        static_cast<uint32_t>(acc[3][2]), static_cast<uint32_t>(acc[3][3]),
        static_cast<uint32_t>(acc[3][4]), static_cast<uint32_t>(acc[3][5]),
        static_cast<uint32_t>(acc[3][6]), static_cast<uint32_t>(acc[3][7])
    );
    uint32_t r4 = xor_fold8_u32(
        static_cast<uint32_t>(acc[4][0]), static_cast<uint32_t>(acc[4][1]),
        static_cast<uint32_t>(acc[4][2]), static_cast<uint32_t>(acc[4][3]),
        static_cast<uint32_t>(acc[4][4]), static_cast<uint32_t>(acc[4][5]),
        static_cast<uint32_t>(acc[4][6]), static_cast<uint32_t>(acc[4][7])
    );
    uint32_t r5 = xor_fold8_u32(
        static_cast<uint32_t>(acc[5][0]), static_cast<uint32_t>(acc[5][1]),
        static_cast<uint32_t>(acc[5][2]), static_cast<uint32_t>(acc[5][3]),
        static_cast<uint32_t>(acc[5][4]), static_cast<uint32_t>(acc[5][5]),
        static_cast<uint32_t>(acc[5][6]), static_cast<uint32_t>(acc[5][7])
    );
    uint32_t r6 = xor_fold8_u32(
        static_cast<uint32_t>(acc[6][0]), static_cast<uint32_t>(acc[6][1]),
        static_cast<uint32_t>(acc[6][2]), static_cast<uint32_t>(acc[6][3]),
        static_cast<uint32_t>(acc[6][4]), static_cast<uint32_t>(acc[6][5]),
        static_cast<uint32_t>(acc[6][6]), static_cast<uint32_t>(acc[6][7])
    );
    uint32_t r7 = xor_fold8_u32(
        static_cast<uint32_t>(acc[7][0]), static_cast<uint32_t>(acc[7][1]),
        static_cast<uint32_t>(acc[7][2]), static_cast<uint32_t>(acc[7][3]),
        static_cast<uint32_t>(acc[7][4]), static_cast<uint32_t>(acc[7][5]),
        static_cast<uint32_t>(acc[7][6]), static_cast<uint32_t>(acc[7][7])
    );
    return xor_fold8_u32(r0, r1, r2, r3, r4, r5, r6, r7);
}

__device__ __forceinline__ uint32_t fold_acc_8x6(const int32_t acc[8][8]) {
    uint32_t r[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        r[i] = xor3_u32(
            xor3_u32(
                static_cast<uint32_t>(acc[i][0]),
                static_cast<uint32_t>(acc[i][1]),
                static_cast<uint32_t>(acc[i][2])
            ),
            xor3_u32(
                static_cast<uint32_t>(acc[i][3]),
                static_cast<uint32_t>(acc[i][4]),
                static_cast<uint32_t>(acc[i][5])
            ),
            0u
        );
    }
    return xor_fold8_u32(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

__device__ __forceinline__ void swizzle_cta_mn(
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

extern "C" __global__ __launch_bounds__(256, 3)
void prl_gemm_rdna2_dot4_slice(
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
    constexpr uint32_t K_CHUNK_BYTES  = 32u;
    constexpr uint32_t K_PAD_WORDS    = 12u;
    constexpr uint32_t MAX_AB_ROWS    = 257u;
    constexpr uint32_t LDS_STRIDE_128 = 132u; // 128 + 4 words: 16B aligned & 0-bank-conflict stride

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || k == 0u || rank == 0u) {
        return;
    }

    // Double-buffered `33.8 KiB` static LDS overlaid with epilogue jackpot staging (`8 KiB`).
    __shared__ alignas(16) union {
        struct {
            int32_t a[2][16][LDS_STRIDE_128];
            int32_t b[2][16][LDS_STRIDE_128];
        } macro;
        int32_t  gen_ab[MAX_AB_ROWS][K_PAD_WORDS];
        uint32_t jp[128][16];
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

    // Select native macro-tile mode (`16x16`, `8x16`, `8x32` -> `128x128`; `16x12` -> `128x96`)
    // when launched with macro-tile grid dimensions, while remaining 100% compatible with legacy
    // single-tile launches (`gridDim = (ceil(n/tile_w), ceil(row_count/tile_h))`).
    uint32_t shape_mode = 0u; // 1 = 16x16, 2 = 8x16, 3 = 8x32, 4 = 16x12
    uint32_t macro_w    = 128u;
    if ((k & 63u) == 0u && (rank & 63u) == 0u) {
        if (tile_h == 16u && tile_w == 16u) {
            shape_mode = 1u;
            macro_w    = 128u;
        } else if (tile_h == 8u && tile_w == 16u) {
            uint32_t exp_gx = (n + 127u) >> 7;
            uint32_t exp_gy = (row_count + 127u) >> 7;
            if (gridDim.x == exp_gx && gridDim.y == exp_gy) {
                shape_mode = 2u;
                macro_w    = 128u;
            }
        } else if (tile_h == 8u && tile_w == 32u) {
            uint32_t exp_gx = (n + 127u) >> 7;
            uint32_t exp_gy = (row_count + 127u) >> 7;
            if (gridDim.x == exp_gx && gridDim.y == exp_gy) {
                shape_mode = 3u;
                macro_w    = 128u;
            }
        } else if (tile_h == 16u && tile_w == 12u) {
            uint32_t exp_gx = (n + 95u) / 96u;
            uint32_t exp_gy = (row_count + 127u) >> 7;
            if (gridDim.x == exp_gx && gridDim.y == exp_gy) {
                shape_mode = 4u;
                macro_w    = 96u;
            }
        }
    }

    if (shape_mode != 0u) {
        uint32_t tile_m = 0u, tile_n = 0u;
        swizzle_cta_mn(tile_m, tile_n);
        uint32_t macro_row_base = row_start + tile_m * 128u;
        uint32_t macro_col_base = tile_n * macro_w;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        uint32_t wave_id = tid >> 5;
        uint32_t lane    = tid & 31u;
        uint32_t my_r = 0u, my_c = 0u;

        if (shape_mode == 1u) {
            // 16x16: 64 tiles (8M x 8N), 4 lanes/tile (2M x 2N), 8x8 per thread.
            uint32_t l4  = tid & 3u;
            uint32_t t_m = ((wave_id >> 1) << 1) + ((lane >> 4) & 1u);
            uint32_t t_n = ((wave_id & 1u) << 2) + ((lane >> 2) & 3u);
            my_r = (t_m << 4) + ((l4 >> 1) << 3);
            my_c = (t_n << 4) + ((l4 & 1u) << 3);
        } else if (shape_mode == 2u) {
            // 8x16: 128 tiles (16M x 8N), 2 lanes/tile (1M x 2N), 8x8 per thread.
            uint32_t l2      = tid & 1u;
            uint32_t local_t = lane >> 1;
            uint32_t t_m     = ((wave_id >> 1) << 2) + (local_t >> 2);
            uint32_t t_n     = ((wave_id & 1u) << 2) + (local_t & 3u);
            my_r = t_m << 3;
            my_c = (t_n << 4) + (l2 << 3);
        } else if (shape_mode == 3u) {
            // 8x32: 64 tiles (16M x 4N), 4 lanes/tile (1M x 4N), 8x8 per thread.
            uint32_t l4      = tid & 3u;
            uint32_t local_t = lane >> 2;
            uint32_t t_m     = ((wave_id >> 1) << 2) + (local_t >> 1);
            uint32_t t_n     = ((wave_id & 1u) << 1) + (local_t & 1u);
            my_r = t_m << 3;
            my_c = (t_n << 5) + (l4 << 3);
        } else {
            // 16x12: 64 tiles (8M x 8N inside 128x96), 4 lanes/tile (2M x 2N), 8x6 per thread.
            uint32_t l4  = tid & 3u;
            uint32_t t_m = ((wave_id >> 1) << 1) + ((lane >> 4) & 1u);
            uint32_t t_n = ((wave_id & 1u) << 2) + ((lane >> 2) & 3u);
            my_r = (t_m << 4) + ((l4 >> 1) << 3);
            my_c = t_n * 12u + (l4 & 1u) * 6u;
        }

        // Coalesced 64 B/row global load mapping: 4 threads/row cover K=64 (16 B each).
        // `swiz_row1 == swiz_row0 + 64u` aligns stores cleanly for `ds_write2st64_b32`.
        uint32_t ld_row0   = tid >> 2;
        uint32_t ld_row1   = ld_row0 + 64u;
        uint32_t ld_v4     = tid & 3u;
        uint32_t kw_base   = ld_v4 << 2;
        uint32_t swiz_bit  = (ld_v4 & 2u) ? 8u : 0u;
        uint32_t swiz_row0 = ld_row0 ^ swiz_bit;
        uint32_t swiz_row1 = swiz_row0 + 64u;
        uint32_t b_row0    = (shape_mode == 4u) ? ld_row0 : swiz_row0;
        uint32_t b_row1    = (shape_mode == 4u) ? ld_row1 : swiz_row1;

        uint32_t g_row0 = macro_row_base + ld_row0;
        uint32_t g_row1 = macro_row_base + ld_row1;
        uint32_t g_col0 = macro_col_base + ld_row0;
        uint32_t g_col1 = macro_col_base + ld_row1;
        bool     va0    = (g_row0 < valid_rows_end);
        bool     va1    = (g_row1 < valid_rows_end);
        bool     vb0    = (g_col0 < n);
        bool     vb1    = (ld_row1 < macro_w) && (g_col1 < n);

        const int8_t* ptr_a0 = noise_a   + static_cast<uint64_t>(g_row0) * static_cast<uint64_t>(k) + (ld_v4 << 4);
        const int8_t* ptr_a1 = noise_a   + static_cast<uint64_t>(g_row1) * static_cast<uint64_t>(k) + (ld_v4 << 4);
        const int8_t* ptr_b0 = noise_b_t + static_cast<uint64_t>(g_col0) * static_cast<uint64_t>(k) + (ld_v4 << 4);
        const int8_t* ptr_b1 = noise_b_t + static_cast<uint64_t>(g_col1) * static_cast<uint64_t>(k) + (ld_v4 << 4);

        auto load_chunk_gmem = [&](uint32_t k_off, uint4& ga0, uint4& ga1, uint4& gb0, uint4& gb1) {
            ga0 = va0 ? *reinterpret_cast<const uint4*>(ptr_a0 + k_off) : uint4{0u, 0u, 0u, 0u};
            ga1 = va1 ? *reinterpret_cast<const uint4*>(ptr_a1 + k_off) : uint4{0u, 0u, 0u, 0u};
            gb0 = vb0 ? *reinterpret_cast<const uint4*>(ptr_b0 + k_off) : uint4{0u, 0u, 0u, 0u};
            gb1 = vb1 ? *reinterpret_cast<const uint4*>(ptr_b1 + k_off) : uint4{0u, 0u, 0u, 0u};
        };

        auto store_chunk_lds = [&](uint32_t stage, const uint4& ga0, const uint4& ga1, const uint4& gb0, const uint4& gb1) {
            s_mem.macro.a[stage][kw_base + 0u][swiz_row0] = static_cast<int32_t>(ga0.x);
            s_mem.macro.a[stage][kw_base + 0u][swiz_row1] = static_cast<int32_t>(ga1.x);
            s_mem.macro.a[stage][kw_base + 1u][swiz_row0] = static_cast<int32_t>(ga0.y);
            s_mem.macro.a[stage][kw_base + 1u][swiz_row1] = static_cast<int32_t>(ga1.y);
            s_mem.macro.a[stage][kw_base + 2u][swiz_row0] = static_cast<int32_t>(ga0.z);
            s_mem.macro.a[stage][kw_base + 2u][swiz_row1] = static_cast<int32_t>(ga1.z);
            s_mem.macro.a[stage][kw_base + 3u][swiz_row0] = static_cast<int32_t>(ga0.w);
            s_mem.macro.a[stage][kw_base + 3u][swiz_row1] = static_cast<int32_t>(ga1.w);

            s_mem.macro.b[stage][kw_base + 0u][b_row0] = static_cast<int32_t>(gb0.x);
            s_mem.macro.b[stage][kw_base + 0u][b_row1] = static_cast<int32_t>(gb1.x);
            s_mem.macro.b[stage][kw_base + 1u][b_row0] = static_cast<int32_t>(gb0.y);
            s_mem.macro.b[stage][kw_base + 1u][b_row1] = static_cast<int32_t>(gb1.y);
            s_mem.macro.b[stage][kw_base + 2u][b_row0] = static_cast<int32_t>(gb0.z);
            s_mem.macro.b[stage][kw_base + 2u][b_row1] = static_cast<int32_t>(gb1.z);
            s_mem.macro.b[stage][kw_base + 3u][b_row0] = static_cast<int32_t>(gb0.w);
            s_mem.macro.b[stage][kw_base + 3u][b_row1] = static_cast<int32_t>(gb1.w);
        };

        int32_t acc[8][8];
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                acc[r][c] = 0;
            }
        }
        uint32_t jp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t slice_idx_mod16 = 0u;

        uint32_t num_chunks = k >> 6;
        uint4 ga0, ga1, gb0, gb1;
        load_chunk_gmem(0u, ga0, ga1, gb0, gb1);
        store_chunk_lds(0u, ga0, ga1, gb0, gb1);
        __syncthreads();

        uint32_t cur_stage = 0u;
        for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
            uint32_t next_chunk = chunk + 1u;
            uint32_t next_stage = cur_stage ^ 1u;

            // Issue next-chunk global loads before the 1024x `v_dot4c_i32_i8` loop so DRAM /
            // Infinity Cache latency overlaps with VALU compute.
            uint4 n_ga0 = {0u, 0u, 0u, 0u};
            uint4 n_ga1 = {0u, 0u, 0u, 0u};
            uint4 n_gb0 = {0u, 0u, 0u, 0u};
            uint4 n_gb1 = {0u, 0u, 0u, 0u};
            if (next_chunk < num_chunks) {
                load_chunk_gmem(next_chunk << 6, n_ga0, n_ga1, n_gb0, n_gb1);
            }

            if (shape_mode != 4u) {
                // `16x16`, `8x16`, `8x32`: 16 k-steps x 64 `v_dot4c_i32_i8` = 1024 dot4 ops/chunk.
                #pragma unroll 2
                for (uint32_t kw = 0u; kw < 16u; ++kw) {
                    uint32_t sw    = kw & 8u;
                    uint32_t r_idx = my_r ^ sw;
                    uint32_t c_idx = my_c ^ sw;
                    uint4 a_lo = *reinterpret_cast<const uint4*>(&s_mem.macro.a[cur_stage][kw][r_idx]);
                    uint4 a_hi = *reinterpret_cast<const uint4*>(&s_mem.macro.a[cur_stage][kw][r_idx + 4u]);
                    uint4 b_lo = *reinterpret_cast<const uint4*>(&s_mem.macro.b[cur_stage][kw][c_idx]);
                    uint4 b_hi = *reinterpret_cast<const uint4*>(&s_mem.macro.b[cur_stage][kw][c_idx + 4u]);
                    int32_t a_vec[8] = {
                        static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y),
                        static_cast<int32_t>(a_lo.z), static_cast<int32_t>(a_lo.w),
                        static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y),
                        static_cast<int32_t>(a_hi.z), static_cast<int32_t>(a_hi.w)
                    };
                    int32_t b_vec[8] = {
                        static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y),
                        static_cast<int32_t>(b_lo.z), static_cast<int32_t>(b_lo.w),
                        static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y),
                        static_cast<int32_t>(b_hi.z), static_cast<int32_t>(b_hi.w)
                    };
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        #pragma unroll
                        for (uint32_t c = 0u; c < 8u; ++c) {
                            acc[r][c] = prl_sdot4_nowrap(a_vec[r], b_vec[c], acc[r][c]);
                        }
                    }
                }
            } else {
                // `16x12` (`128x96` macro-tile): 16 k-steps x 48 `v_dot4c_i32_i8` = 768 dot4 ops.
                #pragma unroll 2
                for (uint32_t kw = 0u; kw < 16u; ++kw) {
                    uint32_t sw    = kw & 8u;
                    uint32_t r_idx = my_r ^ sw;
                    uint4 a_lo = *reinterpret_cast<const uint4*>(&s_mem.macro.a[cur_stage][kw][r_idx]);
                    uint4 a_hi = *reinterpret_cast<const uint4*>(&s_mem.macro.a[cur_stage][kw][r_idx + 4u]);
                    uint2 b0   = *reinterpret_cast<const uint2*>(&s_mem.macro.b[cur_stage][kw][my_c + 0u]);
                    uint2 b1   = *reinterpret_cast<const uint2*>(&s_mem.macro.b[cur_stage][kw][my_c + 2u]);
                    uint2 b2   = *reinterpret_cast<const uint2*>(&s_mem.macro.b[cur_stage][kw][my_c + 4u]);
                    int32_t a_vec[8] = {
                        static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y),
                        static_cast<int32_t>(a_lo.z), static_cast<int32_t>(a_lo.w),
                        static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y),
                        static_cast<int32_t>(a_hi.z), static_cast<int32_t>(a_hi.w)
                    };
                    int32_t b_vec[6] = {
                        static_cast<int32_t>(b0.x), static_cast<int32_t>(b0.y),
                        static_cast<int32_t>(b1.x), static_cast<int32_t>(b1.y),
                        static_cast<int32_t>(b2.x), static_cast<int32_t>(b2.y)
                    };
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        #pragma unroll
                        for (uint32_t c = 0u; c < 6u; ++c) {
                            acc[r][c] = prl_sdot4_nowrap(a_vec[r], b_vec[c], acc[r][c]);
                        }
                    }
                }
            }

            uint32_t k_done = next_chunk << 6;
            if ((k_done & rank_mask) == 0u) {
                uint32_t x = (shape_mode == 4u) ? fold_acc_8x6(acc) : fold_acc_8x8(acc);
                if (shape_mode == 2u) {
                    // `8x16`: 2 lanes per tile (1 shuffle), 8 jackpot words per lane.
                    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                    if ((tid & 1u) == (slice_idx_mod16 & 1u)) {
                        uint32_t slot = slice_idx_mod16 >> 1;
                        #pragma unroll
                        for (uint32_t s = 0u; s < 8u; ++s) {
                            if (slot == s) {
                                jp[s] = rotl32(jp[s], 13u) ^ x;
                            }
                        }
                    }
                } else {
                    // `16x16`, `8x32`, `16x12`: 4 lanes per tile (2 shuffles), 4 words per lane.
                    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
                    if ((tid & 3u) == (slice_idx_mod16 & 3u)) {
                        uint32_t slot = slice_idx_mod16 >> 2;
                        if (slot == 0u)      { jp[0] = rotl32(jp[0], 13u) ^ x; }
                        else if (slot == 1u) { jp[1] = rotl32(jp[1], 13u) ^ x; }
                        else if (slot == 2u) { jp[2] = rotl32(jp[2], 13u) ^ x; }
                        else                 { jp[3] = rotl32(jp[3], 13u) ^ x; }
                    }
                }
                slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            }

            // Single barrier per K=64 chunk: write next stage + optional cooperative cancel poll.
            if (next_chunk < num_chunks) {
                store_chunk_lds(next_stage, n_ga0, n_ga1, n_gb0, n_gb1);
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

        // Barrier once before overlaying `s_mem.jp` over `s_mem.macro`.
        __syncthreads();
        if (shape_mode == 2u) {
            uint32_t tile_id = tid >> 1;
            uint32_t l2      = tid & 1u;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                s_mem.jp[tile_id][(s << 1) + l2] = jp[s];
            }
        } else {
            uint32_t tile_id = tid >> 2;
            uint32_t l4      = tid & 3u;
            s_mem.jp[tile_id][l4]       = jp[0];
            s_mem.jp[tile_id][l4 + 4u]  = jp[1];
            s_mem.jp[tile_id][l4 + 8u]  = jp[2];
            s_mem.jp[tile_id][l4 + 12u] = jp[3];
        }
        __syncthreads();

        uint32_t num_tiles = (shape_mode == 2u) ? 128u : 64u;
        if (tid < num_tiles) {
            uint32_t ht_row_base = 0u;
            uint32_t ht_col_base = 0u;
            if (shape_mode == 1u) {
                uint32_t e_wave = tid >> 3;
                uint32_t e_tm   = ((e_wave >> 1) << 1) + ((tid >> 2) & 1u);
                uint32_t e_tn   = ((e_wave & 1u) << 2) + (tid & 3u);
                ht_row_base = macro_row_base + (e_tm << 4);
                ht_col_base = macro_col_base + (e_tn << 4);
            } else if (shape_mode == 2u) {
                uint32_t e_wave  = tid >> 4;
                uint32_t e_local = tid & 15u;
                uint32_t e_tm    = ((e_wave >> 1) << 2) + (e_local >> 2);
                uint32_t e_tn    = ((e_wave & 1u) << 2) + (e_local & 3u);
                ht_row_base = macro_row_base + (e_tm << 3);
                ht_col_base = macro_col_base + (e_tn << 4);
            } else if (shape_mode == 3u) {
                uint32_t e_wave  = tid >> 3;
                uint32_t e_local = tid & 7u;
                uint32_t e_tm    = ((e_wave >> 1) << 2) + (e_local >> 1);
                uint32_t e_tn    = ((e_wave & 1u) << 1) + (e_local & 1u);
                ht_row_base = macro_row_base + (e_tm << 3);
                ht_col_base = macro_col_base + (e_tn << 5);
            } else {
                uint32_t e_wave = tid >> 3;
                uint32_t e_tm   = ((e_wave >> 1) << 1) + ((tid >> 2) & 1u);
                uint32_t e_tn   = ((e_wave & 1u) << 2) + (tid & 3u);
                ht_row_base = macro_row_base + (e_tm << 4);
                ht_col_base = macro_col_base + e_tn * 12u;
            }

            if (ht_row_base + tile_h <= valid_rows_end && ht_col_base + tile_w <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    jp_msg[i] = s_mem.jp[tid][i];
                }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_row_base, ht_col_base, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
        return;
    }

    // Generic fallback for extended shapes (`2x64`, `1x256`, `256x1`) and legacy single-tile launches.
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
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a0.x), static_cast<int32_t>(b0.x), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a0.y), static_cast<int32_t>(b0.y), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a0.z), static_cast<int32_t>(b0.z), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a0.w), static_cast<int32_t>(b0.w), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a1.x), static_cast<int32_t>(b1.x), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a1.y), static_cast<int32_t>(b1.y), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a1.z), static_cast<int32_t>(b1.z), acc);
            acc = prl_sdot4_nowrap(static_cast<int32_t>(a1.w), static_cast<int32_t>(b1.w), acc);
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
// Rank-128 Basis-Gather RDNA2 Kernel (`P1-1`)
// -----------------------------------------------------------------------------
// Eliminates dense `noise_b_t` (`2..8 GiB`) by keeping rank-128 `U_B` (`N x 128`, ~32 MiB at
// N=262144 -> fits inside RX 6700 XT's 96 MiB Infinity Cache!) and `U_A` (`M x 128`, or dense
// `noise_a` if `pairs_a == nullptr`) resident in padded LDS (`50.7 KiB` total with double-buffered
// K=32 staging and 0-bank-conflict `U` gather).
// Supports `16x16`, `8x16`, `8x32` (`128x128` macro-tile) and `16x12` (`128x96` macro-tile).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_rdna2_dot4_basis_slice(
    const int8_t*   __restrict__ basis_a,       // `search_m * 128` (or dense `search_m * k` if pairs_a == nullptr)
    const uint16_t* __restrict__ pairs_a,       // `k` packed `(pos | (neg << 8))`, or nullptr for dense A
    const int8_t*   __restrict__ basis_b,       // `n * 128` (`U_B` rank-128 basis)
    const uint16_t* __restrict__ pairs_b,       // `k` packed `(pos | (neg << 8))`
    const uint32_t* __restrict__ a_noise_seed_words,
    const uint32_t* __restrict__ bound_le_words,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,          // must be 128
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
    constexpr uint32_t BASIS_STRIDE = 132u; // 128 + 4 bytes: gcd(33, 32) == 1 -> 0 bank conflicts!
    constexpr uint32_t STAGE_STRIDE = 132u; // 128 + 4 dwords: 16B aligned

    if (rank != 128u || k == 0u || (k & 31u) != 0u || pairs_b == nullptr) {
        return;
    }

    uint32_t shape_mode = 0u;
    uint32_t macro_w    = 128u;
    if (tile_h == 16u && tile_w == 16u) {
        shape_mode = 1u;
        macro_w    = 128u;
    } else if (tile_h == 8u && tile_w == 16u) {
        shape_mode = 2u;
        macro_w    = 128u;
    } else if (tile_h == 8u && tile_w == 32u) {
        shape_mode = 3u;
        macro_w    = 128u;
    } else if (tile_h == 16u && tile_w == 12u) {
        shape_mode = 4u;
        macro_w    = 96u;
    } else {
        return;
    }

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }

    uint32_t tile_m = 0u, tile_n = 0u;
    swizzle_cta_mn(tile_m, tile_n);
    uint32_t macro_row_base = row_start + tile_m * 128u;
    uint32_t macro_col_base = tile_n * macro_w;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    // 50,688 B (~49.5 KiB) static LDS: persistent U_A + U_B + double-buffered K=32 stages.
    __shared__ alignas(16) union {
        struct {
            int8_t  u_a[128][BASIS_STRIDE];
            int8_t  u_b[128][BASIS_STRIDE];
            int32_t a[2][8][STAGE_STRIDE];
            int32_t b[2][8][STAGE_STRIDE];
        } st;
        uint32_t jp[128][16];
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

    // Coalesced one-shot load of U_A (16 KiB) and U_B (16 KiB) into padded LDS.
    // 8 consecutive threads load one full 128-byte basis row (`uint4` x 8 = 128 B cache line).
    uint32_t ld_r_base = tid >> 3;   // 0..31
    uint32_t ld_v4     = tid & 7u;   // 0..7 (16-byte chunk within row)
    uint32_t ld_byte   = ld_v4 << 4;

    if (pairs_a != nullptr) {
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t r = ld_r_base + (step << 5);
            uint32_t gr = macro_row_base + r;
            uint4 v = (gr < valid_rows_end)
                ? *reinterpret_cast<const uint4*>(basis_a + static_cast<uint64_t>(gr) * 128ull + ld_byte)
                : uint4{0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4*>(&s_mem.st.u_a[r][ld_byte]) = v;
        }
    }
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        uint32_t c = ld_r_base + (step << 5);
        uint32_t gc = macro_col_base + c;
        uint4 v = (c < macro_w && gc < n)
            ? *reinterpret_cast<const uint4*>(basis_b + static_cast<uint64_t>(gc) * 128ull + ld_byte)
            : uint4{0u, 0u, 0u, 0u};
        *reinterpret_cast<uint4*>(&s_mem.st.u_b[c][ld_byte]) = v;
    }
    __syncthreads();

    uint32_t wave_id = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t my_r = 0u, my_c = 0u;
    if (shape_mode == 1u) {
        uint32_t l4  = tid & 3u;
        uint32_t t_m = ((wave_id >> 1) << 1) + ((lane >> 4) & 1u);
        uint32_t t_n = ((wave_id & 1u) << 2) + ((lane >> 2) & 3u);
        my_r = (t_m << 4) + ((l4 >> 1) << 3);
        my_c = (t_n << 4) + ((l4 & 1u) << 3);
    } else if (shape_mode == 2u) {
        uint32_t l2      = tid & 1u;
        uint32_t local_t = lane >> 1;
        uint32_t t_m     = ((wave_id >> 1) << 2) + (local_t >> 2);
        uint32_t t_n     = ((wave_id & 1u) << 2) + (local_t & 3u);
        my_r = t_m << 3;
        my_c = (t_n << 4) + (l2 << 3);
    } else if (shape_mode == 3u) {
        uint32_t l4      = tid & 3u;
        uint32_t local_t = lane >> 2;
        uint32_t t_m     = ((wave_id >> 1) << 2) + (local_t >> 1);
        uint32_t t_n     = ((wave_id & 1u) << 1) + (local_t & 1u);
        my_r = t_m << 3;
        my_c = (t_n << 5) + (l4 << 3);
    } else {
        uint32_t l4  = tid & 3u;
        uint32_t t_m = ((wave_id >> 1) << 1) + ((lane >> 4) & 1u);
        uint32_t t_n = ((wave_id & 1u) << 2) + ((lane >> 2) & 3u);
        my_r = (t_m << 4) + ((l4 >> 1) << 3);
        my_c = t_n * 12u + (l4 & 1u) * 6u;
    }

    // Producer role: waves 0..3 (`tid < 128`) expand `A[0..127]`, waves 4..7 (`tid >= 128`)
    // expand `B[0..127]`. Every Wave32 reads a single uniform pair table (promotes to SALU loads)
    // and gathers from `BASIS_STRIDE = 132` with 0 LDS bank conflicts.
    bool     is_b_prod = (tid >= 128u);
    uint32_t prod_row  = tid & 127u;
    const int8_t* dense_a_ptr = basis_a
        + static_cast<uint64_t>(macro_row_base + prod_row) * static_cast<uint64_t>(k);
    bool dense_a_valid = (!is_b_prod) && ((macro_row_base + prod_row) < valid_rows_end);

    auto expand_k32_stage = [&](uint32_t stage, uint32_t k_off) {
        if (!is_b_prod && pairs_a == nullptr) {
            uint4 v0 = dense_a_valid
                ? *reinterpret_cast<const uint4*>(dense_a_ptr + k_off)
                : uint4{0u, 0u, 0u, 0u};
            uint4 v1 = dense_a_valid
                ? *reinterpret_cast<const uint4*>(dense_a_ptr + k_off + 16u)
                : uint4{0u, 0u, 0u, 0u};
            s_mem.st.a[stage][0][prod_row] = static_cast<int32_t>(v0.x);
            s_mem.st.a[stage][1][prod_row] = static_cast<int32_t>(v0.y);
            s_mem.st.a[stage][2][prod_row] = static_cast<int32_t>(v0.z);
            s_mem.st.a[stage][3][prod_row] = static_cast<int32_t>(v0.w);
            s_mem.st.a[stage][4][prod_row] = static_cast<int32_t>(v1.x);
            s_mem.st.a[stage][5][prod_row] = static_cast<int32_t>(v1.y);
            s_mem.st.a[stage][6][prod_row] = static_cast<int32_t>(v1.z);
            s_mem.st.a[stage][7][prod_row] = static_cast<int32_t>(v1.w);
            return;
        }

        const uint32_t* pair_u32 = reinterpret_cast<const uint32_t*>(
            (is_b_prod ? pairs_b : pairs_a) + k_off
        );
        const int8_t* u_row = is_b_prod ? &s_mem.st.u_b[prod_row][0] : &s_mem.st.u_a[prod_row][0];
        int32_t (*dst_mat)[STAGE_STRIDE] = is_b_prod ? s_mem.st.b[stage] : s_mem.st.a[stage];

        #pragma unroll
        for (uint32_t kw = 0u; kw < 8u; ++kw) {
            uint32_t pq01 = pair_u32[(kw << 1) + 0u];
            uint32_t pq23 = pair_u32[(kw << 1) + 1u];

            uint32_t p0 = pq01 & 0x7Fu;
            uint32_t q0 = (pq01 >> 8) & 0x7Fu;
            uint32_t p1 = (pq01 >> 16) & 0x7Fu;
            uint32_t q1 = (pq01 >> 24) & 0x7Fu;
            uint32_t p2 = pq23 & 0x7Fu;
            uint32_t q2 = (pq23 >> 8) & 0x7Fu;
            uint32_t p3 = (pq23 >> 16) & 0x7Fu;
            uint32_t q3 = (pq23 >> 24) & 0x7Fu;

            uint32_t d0 = static_cast<uint32_t>(static_cast<uint8_t>(
                static_cast<int32_t>(u_row[p0]) - static_cast<int32_t>(u_row[q0])
            ));
            uint32_t d1 = static_cast<uint32_t>(static_cast<uint8_t>(
                static_cast<int32_t>(u_row[p1]) - static_cast<int32_t>(u_row[q1])
            ));
            uint32_t d2 = static_cast<uint32_t>(static_cast<uint8_t>(
                static_cast<int32_t>(u_row[p2]) - static_cast<int32_t>(u_row[q2])
            ));
            uint32_t d3 = static_cast<uint32_t>(static_cast<uint8_t>(
                static_cast<int32_t>(u_row[p3]) - static_cast<int32_t>(u_row[q3])
            ));
            dst_mat[kw][prod_row] = static_cast<int32_t>(d0 | (d1 << 8) | (d2 << 16) | (d3 << 24));
        }
    };

    int32_t acc[8][8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            acc[r][c] = 0;
        }
    }
    uint32_t jp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t slice_idx_mod16 = 0u;
    uint32_t num_chunks      = k >> 5; // K=32 per chunk (4 chunks per rank=128 slice)

    expand_k32_stage(0u, 0u);
    __syncthreads();

    uint32_t cur_stage = 0u;
    for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
        uint32_t next_chunk = chunk + 1u;
        uint32_t next_stage = cur_stage ^ 1u;

        if (shape_mode != 4u) {
            #pragma unroll 2
            for (uint32_t kw = 0u; kw < 8u; ++kw) {
                uint4 a_lo = *reinterpret_cast<const uint4*>(&s_mem.st.a[cur_stage][kw][my_r]);
                uint4 a_hi = *reinterpret_cast<const uint4*>(&s_mem.st.a[cur_stage][kw][my_r + 4u]);
                uint4 b_lo = *reinterpret_cast<const uint4*>(&s_mem.st.b[cur_stage][kw][my_c]);
                uint4 b_hi = *reinterpret_cast<const uint4*>(&s_mem.st.b[cur_stage][kw][my_c + 4u]);
                int32_t a_vec[8] = {
                    static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y),
                    static_cast<int32_t>(a_lo.z), static_cast<int32_t>(a_lo.w),
                    static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y),
                    static_cast<int32_t>(a_hi.z), static_cast<int32_t>(a_hi.w)
                };
                int32_t b_vec[8] = {
                    static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y),
                    static_cast<int32_t>(b_lo.z), static_cast<int32_t>(b_lo.w),
                    static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y),
                    static_cast<int32_t>(b_hi.z), static_cast<int32_t>(b_hi.w)
                };
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    #pragma unroll
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        acc[r][c] = prl_sdot4_nowrap(a_vec[r], b_vec[c], acc[r][c]);
                    }
                }
            }
        } else {
            #pragma unroll 2
            for (uint32_t kw = 0u; kw < 8u; ++kw) {
                uint4 a_lo = *reinterpret_cast<const uint4*>(&s_mem.st.a[cur_stage][kw][my_r]);
                uint4 a_hi = *reinterpret_cast<const uint4*>(&s_mem.st.a[cur_stage][kw][my_r + 4u]);
                uint2 b0   = *reinterpret_cast<const uint2*>(&s_mem.st.b[cur_stage][kw][my_c + 0u]);
                uint2 b1   = *reinterpret_cast<const uint2*>(&s_mem.st.b[cur_stage][kw][my_c + 2u]);
                uint2 b2   = *reinterpret_cast<const uint2*>(&s_mem.st.b[cur_stage][kw][my_c + 4u]);
                int32_t a_vec[8] = {
                    static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y),
                    static_cast<int32_t>(a_lo.z), static_cast<int32_t>(a_lo.w),
                    static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y),
                    static_cast<int32_t>(a_hi.z), static_cast<int32_t>(a_hi.w)
                };
                int32_t b_vec[6] = {
                    static_cast<int32_t>(b0.x), static_cast<int32_t>(b0.y),
                    static_cast<int32_t>(b1.x), static_cast<int32_t>(b1.y),
                    static_cast<int32_t>(b2.x), static_cast<int32_t>(b2.y)
                };
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    #pragma unroll
                    for (uint32_t c = 0u; c < 6u; ++c) {
                        acc[r][c] = prl_sdot4_nowrap(a_vec[r], b_vec[c], acc[r][c]);
                    }
                }
            }
        }

        if ((next_chunk & 3u) == 0u) {
            uint32_t x = (shape_mode == 4u) ? fold_acc_8x6(acc) : fold_acc_8x8(acc);
            if (shape_mode == 2u) {
                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                if ((tid & 1u) == (slice_idx_mod16 & 1u)) {
                    uint32_t slot = slice_idx_mod16 >> 1;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        if (slot == s) {
                            jp[s] = rotl32(jp[s], 13u) ^ x;
                        }
                    }
                }
            } else {
                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
                if ((tid & 3u) == (slice_idx_mod16 & 3u)) {
                    uint32_t slot = slice_idx_mod16 >> 2;
                    if (slot == 0u)      { jp[0] = rotl32(jp[0], 13u) ^ x; }
                    else if (slot == 1u) { jp[1] = rotl32(jp[1], 13u) ^ x; }
                    else if (slot == 2u) { jp[2] = rotl32(jp[2], 13u) ^ x; }
                    else                 { jp[3] = rotl32(jp[3], 13u) ^ x; }
                }
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
        }

        if (next_chunk < num_chunks) {
            expand_k32_stage(next_stage, next_chunk << 5);
            bool poll_cancel = ((chunk & 15u) == 0u) && (cancel_epoch_ptr != nullptr);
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
    if (shape_mode == 2u) {
        uint32_t tile_id = tid >> 1;
        uint32_t l2      = tid & 1u;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            s_mem.jp[tile_id][(s << 1) + l2] = jp[s];
        }
    } else {
        uint32_t tile_id = tid >> 2;
        uint32_t l4      = tid & 3u;
        s_mem.jp[tile_id][l4]       = jp[0];
        s_mem.jp[tile_id][l4 + 4u]  = jp[1];
        s_mem.jp[tile_id][l4 + 8u]  = jp[2];
        s_mem.jp[tile_id][l4 + 12u] = jp[3];
    }
    __syncthreads();

    uint32_t num_tiles = (shape_mode == 2u) ? 128u : 64u;
    if (tid < num_tiles) {
        uint32_t ht_row_base = 0u;
        uint32_t ht_col_base = 0u;
        if (shape_mode == 1u) {
            uint32_t e_wave = tid >> 3;
            uint32_t e_tm   = ((e_wave >> 1) << 1) + ((tid >> 2) & 1u);
            uint32_t e_tn   = ((e_wave & 1u) << 2) + (tid & 3u);
            ht_row_base = macro_row_base + (e_tm << 4);
            ht_col_base = macro_col_base + (e_tn << 4);
        } else if (shape_mode == 2u) {
            uint32_t e_wave  = tid >> 4;
            uint32_t e_local = tid & 15u;
            uint32_t e_tm    = ((e_wave >> 1) << 2) + (e_local >> 2);
            uint32_t e_tn    = ((e_wave & 1u) << 2) + (e_local & 3u);
            ht_row_base = macro_row_base + (e_tm << 3);
            ht_col_base = macro_col_base + (e_tn << 4);
        } else if (shape_mode == 3u) {
            uint32_t e_wave  = tid >> 3;
            uint32_t e_local = tid & 7u;
            uint32_t e_tm    = ((e_wave >> 1) << 2) + (e_local >> 1);
            uint32_t e_tn    = ((e_wave & 1u) << 1) + (e_local & 1u);
            ht_row_base = macro_row_base + (e_tm << 3);
            ht_col_base = macro_col_base + (e_tn << 5);
        } else {
            uint32_t e_wave = tid >> 3;
            uint32_t e_tm   = ((e_wave >> 1) << 1) + ((tid >> 2) & 1u);
            uint32_t e_tn   = ((e_wave & 1u) << 2) + (tid & 3u);
            ht_row_base = macro_row_base + (e_tm << 4);
            ht_col_base = macro_col_base + e_tn * 12u;
        }

        if (ht_row_base + tile_h <= valid_rows_end && ht_col_base + tile_w <= n) {
            uint32_t jp_msg[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                jp_msg[i] = s_mem.jp[tid][i];
            }
            jackpot_hash_check_and_emit(
                s_seed_a, s_bound_le, jp_msg, nonce, ht_row_base, ht_col_base, job_gen,
                hit_ring, hit_count_ptr, hit_ring_cap
            );
        }
    }
}
