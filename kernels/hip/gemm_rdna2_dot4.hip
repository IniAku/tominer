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

// -----------------------------------------------------------------------------
// High-Throughput RDNA2 Strided 8x16 Rank-128 Basis-Gather Kernel (`base_fill = +63`)
// -----------------------------------------------------------------------------
// Macro-tile: 128 M x 256 N (256 tiles/WG = 1 thread per strided 8x16 tile, 0 wave shuffles).
// Geometry: Wave32, 256 threads/WG, 8x16 = 128 int32 accumulators per thread, exact 56 KiB LDS:
//   [0x0000..0x4000) 16 KiB: B_stage[2][8 kw][64 slots] uint4 (slot s = cols 4s..4s+3, K-packed)
//   [0x4000..0x8000) 16 KiB: jp[16][256]                (thread-private jackpot ring columns)
//   [0x8000..0xC000) 16 KiB: U_A[128 rank][32] uint32   (rank-major unsigned [0..63], 4 rows/dword)
//   [0xC000..0xE000)  8 KiB: A_stage[2][8 kw][32 slots] uint4 (slot s = rows 4s..4s+3, K-packed)
// U_B never enters LDS as a basis: each wave streams 8 rank rows/chunk straight from L1/L2/Infinity
// Cache via one claused `s_clause 0x7` group of `global_load_dwordx2` (SGPR row base + shared
// `lane*8` VGPR offset, 0 VALU address ops). Expansion uses `v_xad_u32`:
//   value = 63 + (p - q) = p + (q ^ 63)  for p, q in [0, 63]  -> 4 packed bytes in [0, 126],
//   zero cross-byte carry/borrow, bit-identical to `(u_pos + 0x3F3F3F3F) - u_neg`.
// 4x4 byte transposes use 8 `v_perm_b32`; all producer work (3 transposes/wave/chunk) is
// interleaved inside the `1024 x v_dot4c_i32_i8` hot loop with ONE `s_barrier` per K=32 chunk.
//
// U_B row layout (produced ONLY by `prl_hip_gen_basis_b_rm`): within each 256-byte rank row of an
// N-tile, lane L's 8-byte group holds cols {4L..4L+3} (bytes 0..3) and {128+4L..128+4L+3}
// (bytes 4..7), so both B_stage writes (`slot L`, `slot L+32`) are bank-conflict-free `ds_write_b128`.
//
// Canonical strided 8x16 PeriodicPatternSpec (100% bit-exact with `pow_ref.rs` at `base_fill = 63`):
//   - Rows: `[(1, 4), (64, 2)]` (period 128, valid offsets 0,4,..,60; `row_base = m_block + ty*4`)
//   - Cols: `[(1, 4), (64, 4)]` (period 256, valid offsets 0,4,..,60; `col_base = n_block + tx*4`)
//
// Launch: grid = (ceil(n / 256), ceil(row_count / 128), batch_size), block = (256, 1, 1),
//         dynamic LDS = 0 (57,344 B static).

static __device__ __forceinline__ void lds_workgroup_barrier() {
    // LDS-only workgroup barrier (no `buffer_gl0_inv`, keeps read-only U_B resident in L0).
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

static __device__ __forceinline__ void lds_workgroup_barrier_pin(
    uint64_t& p_b, uint64_t& p_a
) {
    // Pass 64-bit SGPR pairs directly (no 32-bit unpack before `s_waitcnt lgkmcnt(0)`!).
    asm volatile(
        "s_waitcnt lgkmcnt(0)\n\ts_barrier"
        : "+s"(p_b), "+s"(p_a)
        :
        : "memory"
    );
}

static __device__ __forceinline__ void s_load_u64_pair_claused(
    const void* base_b,
    const void* base_a,
    uint32_t    s_byte_off,
    uint64_t&   out_b,
    uint64_t&   out_a
) {
    // Issue both `pairs_b` and `pairs_a` SMEM loads together in one `s_clause 0x1` so neither
    // load is sunk past the final 64 `v_dot4c_i32_i8` into a cold stall before `s_barrier`.
    asm volatile(
        "s_clause 0x1\n\t"
        "s_load_dwordx2 %0, %2, %4\n\t"
        "s_load_dwordx2 %1, %3, %4"
        : "=&s"(out_b), "=&s"(out_a)
        : "s"(base_b), "s"(base_a), "s"(s_byte_off)
        : "memory"
    );
}

static __device__ __forceinline__ uint64_t s_load_u64_sgpr(
    const void* s_base,
    uint32_t    s_byte_off
) {
    uint64_t res;
    asm volatile(
        "s_load_dwordx2 %0, %1, %2"
        : "=&s"(res)
        : "s"(s_base), "s"(s_byte_off)
        : "memory"
    );
    return res;
}

static __device__ __forceinline__ void wait_vmcnt0_u2x8(
    uint2& r0, uint2& r1, uint2& r2, uint2& r3,
    uint2& r4, uint2& r5, uint2& r6, uint2& r7
) {
    // Waits for the claused U_B loads AND binds their results so no SWAR consumer is hoisted
    // above `s_waitcnt vmcnt(0)`.
    asm volatile(
        "s_waitcnt vmcnt(0)"
        : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3),
          "+v"(r4), "+v"(r5), "+v"(r6), "+v"(r7)
        :
        : "memory"
    );
}

static __device__ __forceinline__ void global_load_b64_x8_claused(
    const void* p0, const void* q0,
    const void* p1, const void* q1,
    const void* p2, const void* q2,
    const void* p3, const void* q3,
    uint32_t    v_byte_off,
    uint2& r_p0, uint2& r_q0,
    uint2& r_p1, uint2& r_q1,
    uint2& r_p2, uint2& r_q2,
    uint2& r_p3, uint2& r_q3
) {
    // One 8-load VMEM clause: SGPR row bases (`saddr`) + shared VGPR lane offset. Earlyclobber
    // outputs never alias `v_byte_off`.
    asm volatile(
        "s_clause 0x7\n\t"
        "global_load_dwordx2 %0, %8, %9\n\t"
        "global_load_dwordx2 %1, %8, %10\n\t"
        "global_load_dwordx2 %2, %8, %11\n\t"
        "global_load_dwordx2 %3, %8, %12\n\t"
        "global_load_dwordx2 %4, %8, %13\n\t"
        "global_load_dwordx2 %5, %8, %14\n\t"
        "global_load_dwordx2 %6, %8, %15\n\t"
        "global_load_dwordx2 %7, %8, %16"
        : "=&v"(r_p0), "=&v"(r_q0), "=&v"(r_p1), "=&v"(r_q1),
          "=&v"(r_p2), "=&v"(r_q2), "=&v"(r_p3), "=&v"(r_q3)
        : "v"(v_byte_off),
          "s"(p0), "s"(q0), "s"(p1), "s"(q1),
          "s"(p2), "s"(q2), "s"(p3), "s"(q3)
    );
}

static __device__ __forceinline__ uint32_t sgpr_const_u32(uint32_t val) {
    uint32_t r;
    asm("s_mov_b32 %0, %1" : "=s"(r) : "i"(val));
    return r;
}

static __device__ __forceinline__ uint4 transpose_4x4_bytes_vperm(
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3
) {
    // in : d_j = 4 rows/cols (bytes 0..3) for K-step j
    // out: out.c = 4 K-steps (bytes 0..3) for row/col c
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

// 63 + (p - q) per byte == p + (q ^ 63) for p, q in [0, 63]  ->  single 8-byte `v_xad_u32`.
static __device__ __forceinline__ uint32_t swar_diff_plus63(
    uint32_t u_pos, uint32_t u_neg, uint32_t s_c3f
) {
    return (u_neg ^ s_c3f) + u_pos;
}

static __device__ __forceinline__ void mma_8x8_block(
    int32_t (&acc)[8][16],
    uint32_t c_off,
    const uint4& a_lo,
    const uint4& a_hi,
    const uint4& b_lo,
    const uint4& b_hi
) {
    const int32_t a[8] = {
        static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y),
        static_cast<int32_t>(a_lo.z), static_cast<int32_t>(a_lo.w),
        static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y),
        static_cast<int32_t>(a_hi.z), static_cast<int32_t>(a_hi.w)
    };
    const int32_t b[8] = {
        static_cast<int32_t>(b_lo.x), static_cast<int32_t>(b_lo.y),
        static_cast<int32_t>(b_lo.z), static_cast<int32_t>(b_lo.w),
        static_cast<int32_t>(b_hi.x), static_cast<int32_t>(b_hi.y),
        static_cast<int32_t>(b_hi.z), static_cast<int32_t>(b_hi.w)
    };
    // Quadrants in operand-arrival order (a_lo x b_lo, a_lo x b_hi, then a_hi rows).
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            uint32_t c = (r & 1u) ? (3u - ci) : ci;
            acc[r][c_off + c] = prl_sdot4_nowrap(a[r], b[c], acc[r][c_off + c]);
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            uint32_t c = (r & 1u) ? (7u - ci) : (4u + ci);
            acc[r][c_off + c] = prl_sdot4_nowrap(a[r], b[c], acc[r][c_off + c]);
        }
    }
    #pragma unroll
    for (uint32_t r = 4u; r < 8u; ++r) {
        #pragma unroll
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            uint32_t c = (r & 1u) ? (7u - ci) : ci;
            acc[r][c_off + c] = prl_sdot4_nowrap(a[r], b[c], acc[r][c_off + c]);
        }
    }
}

static __device__ __forceinline__ uint32_t v_xor3_raw(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("v_xor3_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

static __device__ __forceinline__ uint32_t fold_acc_8x16(const int32_t acc[8][16]) {
    // XOR of all 128 accumulators: 4 strictly independent `v_xor3_b32` chains (prevents LLVM
    // reassociation into a single 63-deep RAW-dependent serial chain).
    uint32_t x0 = static_cast<uint32_t>(acc[0][0]);
    uint32_t x1 = static_cast<uint32_t>(acc[2][0]);
    uint32_t x2 = static_cast<uint32_t>(acc[4][0]);
    uint32_t x3 = static_cast<uint32_t>(acc[6][0]);
    #pragma unroll
    for (uint32_t c = 1u; c < 15u; c += 2u) {
        x0 = v_xor3_raw(x0, static_cast<uint32_t>(acc[0][c]), static_cast<uint32_t>(acc[0][c + 1u]));
        x1 = v_xor3_raw(x1, static_cast<uint32_t>(acc[2][c]), static_cast<uint32_t>(acc[2][c + 1u]));
        x2 = v_xor3_raw(x2, static_cast<uint32_t>(acc[4][c]), static_cast<uint32_t>(acc[4][c + 1u]));
        x3 = v_xor3_raw(x3, static_cast<uint32_t>(acc[6][c]), static_cast<uint32_t>(acc[6][c + 1u]));
    }
    x0 = v_xor3_raw(x0, static_cast<uint32_t>(acc[0][15]), static_cast<uint32_t>(acc[1][0]));
    x1 = v_xor3_raw(x1, static_cast<uint32_t>(acc[2][15]), static_cast<uint32_t>(acc[3][0]));
    x2 = v_xor3_raw(x2, static_cast<uint32_t>(acc[4][15]), static_cast<uint32_t>(acc[5][0]));
    x3 = v_xor3_raw(x3, static_cast<uint32_t>(acc[6][15]), static_cast<uint32_t>(acc[7][0]));
    #pragma unroll
    for (uint32_t c = 1u; c < 15u; c += 2u) {
        x0 = v_xor3_raw(x0, static_cast<uint32_t>(acc[1][c]), static_cast<uint32_t>(acc[1][c + 1u]));
        x1 = v_xor3_raw(x1, static_cast<uint32_t>(acc[3][c]), static_cast<uint32_t>(acc[3][c + 1u]));
        x2 = v_xor3_raw(x2, static_cast<uint32_t>(acc[5][c]), static_cast<uint32_t>(acc[5][c + 1u]));
        x3 = v_xor3_raw(x3, static_cast<uint32_t>(acc[7][c]), static_cast<uint32_t>(acc[7][c + 1u]));
    }
    x0 = v_xor3_raw(x0, static_cast<uint32_t>(acc[1][15]), x1);
    x2 = v_xor3_raw(x2, static_cast<uint32_t>(acc[5][15]), x3);
    x0 = v_xor3_raw(x0, static_cast<uint32_t>(acc[3][15]), static_cast<uint32_t>(acc[7][15]));
    return x0 ^ x2;
}

static __device__ __forceinline__ uint32_t rotr32_b3(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static __device__ __forceinline__ void blake3_g_compact(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t mx, uint32_t my
) {
    a = a + b + mx; d = rotr32_b3(d ^ a, 16u);
    c = c + d;      b = rotr32_b3(b ^ c, 12u);
    a = a + b + my; d = rotr32_b3(d ^ a, 8u);
    c = c + d;      b = rotr32_b3(b ^ c, 7u);
}

// Compact rolled 7-round keyed BLAKE3 epilogue (~1 KiB vs ~5 KiB unrolled) so the entire
// K=64 ping-pong kernel + epilogue stays well below RDNA2's 32 KiB L0 I$ (0 I$ evictions).
static __device__ __forceinline__ void jackpot_hash_check_and_emit_compact(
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
        0u, 0u, 64u, (1u | 2u | 8u | 16u) // CHUNK_START | CHUNK_END | ROOT | KEYED_HASH
    };

    #pragma nounroll
    for (uint32_t r = 0u; r < 7u; ++r) {
        blake3_g_compact(s[0], s[4], s[8],  s[12], m[0],  m[1]);
        blake3_g_compact(s[1], s[5], s[9],  s[13], m[2],  m[3]);
        blake3_g_compact(s[2], s[6], s[10], s[14], m[4],  m[5]);
        blake3_g_compact(s[3], s[7], s[11], s[15], m[6],  m[7]);
        blake3_g_compact(s[0], s[5], s[10], s[15], m[8],  m[9]);
        blake3_g_compact(s[1], s[6], s[11], s[12], m[10], m[11]);
        blake3_g_compact(s[2], s[7], s[8],  s[13], m[12], m[13]);
        blake3_g_compact(s[3], s[4], s[9],  s[14], m[14], m[15]);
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

extern "C" __global__ __launch_bounds__(256, 1)
void prl_gemm_rdna2_dot4_basis_strided_8x16(
    const uint8_t*  __restrict__ basis_a_rm,          // [batch_size][ceil(search_m/128)][128 rank][128 rows] u8 in [0,63]
    const uint16_t* __restrict__ pairs_a,             // [batch_size][k] (pos | neg << 8)
    const uint8_t*  __restrict__ basis_b_rm,          // [ceil(n/256)][128 rank][256] u8 in [0,63] (from prl_hip_gen_basis_b_rm)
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
    if (rank != 128u || k == 0u || (k & 127u) != 0u || (row_start & 127u) != 0u) {
        return;
    }
    const uint32_t batch_idx = blockIdx.z;
    if (batch_idx >= batch_size) {
        return;
    }

    // M-major CTA order (tile_m fastest): concurrently resident WGs share one 32 KiB U_B tile.
    const uint32_t bid    = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t tile_n = bid / gridDim.y;
    const uint32_t tile_m = bid - tile_n * gridDim.y;

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }
    const uint32_t m_block_base = row_start + (tile_m << 7);
    const uint32_t n_block_base = tile_n << 8;
    if (m_block_base >= valid_rows_end || n_block_base >= n) {
        return;
    }

    struct alignas(16) Strided8x16Lds {
        uint4    b_stage[2][8][64];
        uint32_t jp[16][256];
        uint32_t u_a[128][32];
        uint4    a_stage[2][8][32];
    };
    static_assert(sizeof(Strided8x16Lds) == 57344u, "Strided8x16Lds must be exactly 56 KiB");
    __shared__ Strided8x16Lds s_lds;
    __shared__ uint32_t s_cancelled;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane    = tid & 31u;

    const uint32_t num_m_tiles_total = (search_m + 127u) >> 7;
    const uint8_t* u_a_tile_ptr = basis_a_rm
        + static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(num_m_tiles_total) * 16384ull
        + static_cast<uint64_t>(m_block_base >> 7) * 16384ull;
    const void* pairs_a_base = pairs_a + static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(k);
    const void* pairs_b_base = pairs_b;
    const uint8_t* u_b_tile  = basis_b_rm + static_cast<uint64_t>(tile_n) * 32768ull;
    const uint32_t lane_off8 = lane << 3;
    const uint32_t wave_off8 = __builtin_amdgcn_readfirstlane(wave_id << 3);

    const bool poll_enabled = (cancel_epoch_ptr != nullptr);

    auto issue_ub_loads = [&](uint32_t px, uint32_t py,
                              uint2& r_p0, uint2& r_q0, uint2& r_p1, uint2& r_q1,
                              uint2& r_p2, uint2& r_q2, uint2& r_p3, uint2& r_q3)
                              __attribute__((always_inline)) {
        global_load_b64_x8_claused(
            u_b_tile + ((px & 0x7Fu) << 8),         u_b_tile + (((px >> 8) & 0x7Fu) << 8),
            u_b_tile + (((px >> 16) & 0x7Fu) << 8), u_b_tile + (((px >> 24) & 0x7Fu) << 8),
            u_b_tile + ((py & 0x7Fu) << 8),         u_b_tile + (((py >> 8) & 0x7Fu) << 8),
            u_b_tile + (((py >> 16) & 0x7Fu) << 8), u_b_tile + (((py >> 24) & 0x7Fu) << 8),
            lane_off8,
            r_p0, r_q0, r_p1, r_q1, r_p2, r_q2, r_p3, r_q3
        );
    };

    // Hoisted SGPR constant for `v_xad_u32` (8-byte VOP3, keeps SGPRs <= 64).
    const uint32_t s_c3f = sgpr_const_u32(0x3F3F3F3Fu);

    // 1. One-shot coalesced U_A tile load (16 KiB) + zero the jackpot ring.
    {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(u_a_tile_ptr);
        uint4*       dst_u4 = reinterpret_cast<uint4*>(s_lds.u_a);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dst_u4[(i << 8) + tid] = src_u4[(i << 8) + tid];
        }
    }
    #pragma unroll
    for (uint32_t s = 0u; s < 16u; ++s) {
        s_lds.jp[s][tid] = 0u;
    }

    // 2. Chunk-0 operands: U_B loads now; U_A gather after the U_A barrier.
    uint64_t pb0_64 = s_load_u64_sgpr(pairs_b_base, wave_off8);
    uint64_t pa0_64 = s_load_u64_sgpr(pairs_a_base, wave_off8);
    lds_workgroup_barrier_pin(pb0_64, pa0_64); // U_A visible + pb0/pa0 landed!
    {
        const uint32_t pb0_x = static_cast<uint32_t>(pb0_64);
        const uint32_t pb0_y = static_cast<uint32_t>(pb0_64 >> 32);
        const uint32_t pa0_x = static_cast<uint32_t>(pa0_64);
        const uint32_t pa0_y = static_cast<uint32_t>(pa0_64 >> 32);

        uint2 ub_p0, ub_q0, ub_p1, ub_q1, ub_p2, ub_q2, ub_p3, ub_q3;
        issue_ub_loads(pb0_x, pb0_y, ub_p0, ub_q0, ub_p1, ub_q1, ub_p2, ub_q2, ub_p3, ub_q3);

        uint32_t ua_p0 = s_lds.u_a[pa0_x & 0x7Fu][lane];
        uint32_t ua_q0 = s_lds.u_a[(pa0_x >> 8) & 0x7Fu][lane];
        uint32_t ua_p1 = s_lds.u_a[(pa0_x >> 16) & 0x7Fu][lane];
        uint32_t ua_q1 = s_lds.u_a[(pa0_x >> 24) & 0x7Fu][lane];
        uint32_t ua_p2 = s_lds.u_a[pa0_y & 0x7Fu][lane];
        uint32_t ua_q2 = s_lds.u_a[(pa0_y >> 8) & 0x7Fu][lane];
        uint32_t ua_p3 = s_lds.u_a[(pa0_y >> 16) & 0x7Fu][lane];
        uint32_t ua_q3 = s_lds.u_a[(pa0_y >> 24) & 0x7Fu][lane];
        s_lds.a_stage[0][wave_id][lane] = transpose_4x4_bytes_vperm(
            swar_diff_plus63(ua_p0, ua_q0, s_c3f), swar_diff_plus63(ua_p1, ua_q1, s_c3f),
            swar_diff_plus63(ua_p2, ua_q2, s_c3f), swar_diff_plus63(ua_p3, ua_q3, s_c3f)
        );
        wait_vmcnt0_u2x8(ub_p0, ub_q0, ub_p1, ub_q1, ub_p2, ub_q2, ub_p3, ub_q3);
        s_lds.b_stage[0][wave_id][lane] = transpose_4x4_bytes_vperm(
            swar_diff_plus63(ub_p0.x, ub_q0.x, s_c3f), swar_diff_plus63(ub_p1.x, ub_q1.x, s_c3f),
            swar_diff_plus63(ub_p2.x, ub_q2.x, s_c3f), swar_diff_plus63(ub_p3.x, ub_q3.x, s_c3f)
        );
        s_lds.b_stage[0][wave_id][lane + 32u] = transpose_4x4_bytes_vperm(
            swar_diff_plus63(ub_p0.y, ub_q0.y, s_c3f), swar_diff_plus63(ub_p1.y, ub_q1.y, s_c3f),
            swar_diff_plus63(ub_p2.y, ub_q2.y, s_c3f), swar_diff_plus63(ub_p3.y, ub_q3.y, s_c3f)
        );
    }

    // 8x4 Wave32 tile mapping (wave covers 8 ty x 4 tx): conflict-free `ds_read_b128` on A and B.
    const uint32_t ty = ((wave_id >> 2) << 3) | (lane >> 2); // 0..15
    const uint32_t tx = ((wave_id & 3u) << 2) | (lane & 3u);  // 0..15

    int32_t acc[8][16];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        #pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
            acc[r][c] = 0;
        }
    }

    const uint32_t num_chunks = __builtin_amdgcn_readfirstlane(k >> 5); // K=32 per chunk
    const uint32_t last_chunk = __builtin_amdgcn_readfirstlane(num_chunks - 1u);

    // Loop-carried prefetched pairs (for the chunk after the one being computed).
    const uint32_t off1 = __builtin_amdgcn_readfirstlane(64u + wave_off8);
    uint64_t pb_cur = s_load_u64_sgpr(pairs_b_base, off1);
    uint64_t pa_cur = s_load_u64_sgpr(pairs_a_base, off1);
    lds_workgroup_barrier_pin(pb_cur, pa_cur);

    // One K=32 chunk with compile-time ping-pong stages (`cur_st`, `nxt_st`) so all 48
    // `ds_read_b128` and 3 `ds_write_b128` fold their stage bases into 16-bit immediate offsets
    // (ZERO dynamic stage-address VALU!).
    auto run_chunk_k32 = [&](uint32_t cur_st, uint32_t nxt_st,
                             uint32_t chunk_id) __attribute__((always_inline)) {
        // kw = 0 operands first (consumption order) so dot4 starts right after the barrier.
        uint4 a_lo[2], a_hi[2];
        a_lo[0]  = s_lds.a_stage[cur_st][0][ty + 0u];
        uint4 b0 = s_lds.b_stage[cur_st][0][tx + 0u];
        uint4 b1 = s_lds.b_stage[cur_st][0][tx + 16u];
        a_hi[0]  = s_lds.a_stage[cur_st][0][ty + 16u];
        uint4 b2 = s_lds.b_stage[cur_st][0][tx + 32u];
        uint4 b3 = s_lds.b_stage[cur_st][0][tx + 48u];

        const uint32_t pbx = static_cast<uint32_t>(pb_cur);
        const uint32_t pby = static_cast<uint32_t>(pb_cur >> 32);
        const uint32_t pax = static_cast<uint32_t>(pa_cur);
        const uint32_t pay = static_cast<uint32_t>(pa_cur >> 32);

        uint2 ub_p0{}, ub_q0{}, ub_p1{}, ub_q1{}, ub_p2{}, ub_q2{}, ub_p3{}, ub_q3{};
        uint32_t ua_p0 = 0u, ua_q0 = 0u, ua_p1 = 0u, ua_q1 = 0u;
        uint32_t ua_p2 = 0u, ua_q2 = 0u, ua_p3 = 0u, ua_q3 = 0u;
        asm volatile("" ::: "memory");

        #pragma unroll
        for (uint32_t kw = 0u; kw < 8u; ++kw) {
            const uint32_t cur_ab = kw & 1u;
            const uint32_t nxt_ab = cur_ab ^ 1u;

            mma_8x8_block(acc, 0u, a_lo[cur_ab], a_hi[cur_ab], b0, b1);

            if (kw == 0u) {
                // Next-chunk U_B: one 8-load clause, ~512+ dot4/SIMD ahead of its use at kw = 4.
                issue_ub_loads(pbx, pby, ub_p0, ub_q0, ub_p1, ub_q1, ub_p2, ub_q2, ub_p3, ub_q3);
            }
            if (kw < 7u) {
                const uint32_t nkw = kw + 1u;
                a_lo[nxt_ab] = s_lds.a_stage[cur_st][nkw][ty + 0u];
                b0           = s_lds.b_stage[cur_st][nkw][tx + 0u];
                b1           = s_lds.b_stage[cur_st][nkw][tx + 16u];
                a_hi[nxt_ab] = s_lds.a_stage[cur_st][nkw][ty + 16u];
            }
            if (kw == 1u) {
                // Split next-chunk U_A gather 4 + 4 across kw=1..2 so lgkmcnt stays <= 10.
                ua_p0 = s_lds.u_a[pax & 0x7Fu][lane];
                ua_q0 = s_lds.u_a[(pax >> 8) & 0x7Fu][lane];
                ua_p1 = s_lds.u_a[(pax >> 16) & 0x7Fu][lane];
                ua_q1 = s_lds.u_a[(pax >> 24) & 0x7Fu][lane];
            }
            if (kw == 2u) {
                ua_p2 = s_lds.u_a[pay & 0x7Fu][lane];
                ua_q2 = s_lds.u_a[(pay >> 8) & 0x7Fu][lane];
                ua_p3 = s_lds.u_a[(pay >> 16) & 0x7Fu][lane];
                ua_q3 = s_lds.u_a[(pay >> 24) & 0x7Fu][lane];
            }
            if (kw == 3u) {
                s_lds.a_stage[nxt_st][wave_id][lane] = transpose_4x4_bytes_vperm(
                    swar_diff_plus63(ua_p0, ua_q0, s_c3f), swar_diff_plus63(ua_p1, ua_q1, s_c3f),
                    swar_diff_plus63(ua_p2, ua_q2, s_c3f), swar_diff_plus63(ua_p3, ua_q3, s_c3f)
                );
            }
            if (kw == 5u) {
                // Wait for claused U_B loads ~640+ dot4/SIMD after kw=0 issue.
                wait_vmcnt0_u2x8(ub_p0, ub_q0, ub_p1, ub_q1, ub_p2, ub_q2, ub_p3, ub_q3);
                s_lds.b_stage[nxt_st][wave_id][lane] = transpose_4x4_bytes_vperm(
                    swar_diff_plus63(ub_p0.x, ub_q0.x, s_c3f), swar_diff_plus63(ub_p1.x, ub_q1.x, s_c3f),
                    swar_diff_plus63(ub_p2.x, ub_q2.x, s_c3f), swar_diff_plus63(ub_p3.x, ub_q3.x, s_c3f)
                );
            }
            if (kw == 6u) {
                s_lds.b_stage[nxt_st][wave_id][lane + 32u] = transpose_4x4_bytes_vperm(
                    swar_diff_plus63(ub_p0.y, ub_q0.y, s_c3f), swar_diff_plus63(ub_p1.y, ub_q1.y, s_c3f),
                    swar_diff_plus63(ub_p2.y, ub_q2.y, s_c3f), swar_diff_plus63(ub_p3.y, ub_q3.y, s_c3f)
                );
            }
            if (kw == 7u) {
                // Prefetch pairs for `chunk_id + 2` in one `s_clause 0x1` after all `kw = 7` LDS
                // reads were issued at `kw = 6`, hiding SMEM latency behind the final 64 `v_dot4c`.
                uint32_t c2;
                asm("s_min_u32 %0, %1, %2" : "=s"(c2) : "s"(chunk_id + 2u), "s"(last_chunk));
                const uint32_t off2 = __builtin_amdgcn_readfirstlane((c2 << 6) + wave_off8);
                s_load_u64_pair_claused(pairs_b_base, pairs_a_base, off2, pb_cur, pa_cur);
            }

            mma_8x8_block(acc, 8u, a_lo[cur_ab], a_hi[cur_ab], b2, b3);

            if (kw < 7u) {
                const uint32_t nkw = kw + 1u;
                b2 = s_lds.b_stage[cur_st][nkw][tx + 32u];
                b3 = s_lds.b_stage[cur_st][nkw][tx + 48u];
            }
            asm volatile("" ::: "memory");
        }
    };

    // Main loop: 2-chunk explicit ping-pong (K=64/iter, ~11 KiB loop + ~1 KiB compact epilogue
    // << 32 KiB L0 I$ — zero I$ conflict misses across 2 resident WGs/WGP and zero dynamic
    // stage-address VALU; `k` is guaranteed a multiple of 128).
    uint32_t slice_idx_mod16 = 0u;
    uint32_t cancelled       = 0u;

    for (uint32_t chunk = 0u; chunk < num_chunks; chunk += 2u) {
        run_chunk_k32(0u, 1u, chunk + 0u);
        lds_workgroup_barrier_pin(pb_cur, pa_cur);

        run_chunk_k32(1u, 0u, chunk + 1u);

        // Every K=128 slice: fold all 128 cumulative accumulators into this thread's jp column.
        // Issue `prev` load before `fold_acc_8x16` and pin both `folded` and `prev` so `ds_read_b32`
        // hides behind all 64 parallel `v_xor3_b32` instead of hoisting `lgkmcnt(0)` mid-fold.
        if (((chunk + 2u) & 3u) == 0u) {
            uint32_t prev   = s_lds.jp[slice_idx_mod16][tid];
            uint32_t folded = fold_acc_8x16(acc);
            asm volatile("" : "+v"(folded), "+v"(prev));
            s_lds.jp[slice_idx_mod16][tid] = rotl32(prev, 13u) ^ folded;
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;

            // Optional cooperative cancellation probe every 8 slices (K=1024): tid == 0
            // writes s_cancelled BEFORE the existing end-of-iteration workgroup barrier so
            // all 8 waves observe a single workgroup-uniform decision after the barrier.
            if (poll_enabled && ((chunk & 31u) == 30u)) {
                if (tid == 0u) {
                    uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
            }
        }

        lds_workgroup_barrier_pin(pb_cur, pa_cur);

        if (poll_enabled && ((chunk & 31u) == 30u)) {
            if (__builtin_amdgcn_readfirstlane(s_cancelled) != 0u) {
                cancelled = 1u;
                chunk     = num_chunks - 2u;
            }
        }
    }

    if (cancelled != 0u) {
        return;
    }

    // Epilogue: all 256 threads hash their own strided 8x16 tile (100% utilization).
    //   rows: row_base + {0..3, 64..67}; cols: col_base + {0..3, 64..67, 128..131, 192..195}
    const uint32_t row_base = m_block_base + (ty << 2);
    const uint32_t col_base = n_block_base + (tx << 2);
    if (row_base + 67u < valid_rows_end && col_base + 195u < n) {
        if (poll_enabled && __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED) != expected_epoch) {
            return;
        }
        const uint32_t* seed_ptr = a_noise_seeds_words + static_cast<uint64_t>(batch_idx) * 8ull;
        uint32_t seed_a[8];
        uint32_t bound_le[8];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            seed_a[i]   = __builtin_amdgcn_readfirstlane(seed_ptr[i]);
            bound_le[i] = __builtin_amdgcn_readfirstlane(bound_le_words[i]);
        }
        uint32_t jp_msg[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            jp_msg[i] = s_lds.jp[i][tid];
        }
        const uint64_t my_nonce = (nonces != nullptr)
            ? nonces[batch_idx]
            : (base_nonce + static_cast<uint64_t>(batch_idx));
        jackpot_hash_check_and_emit_compact(
            seed_a, bound_le, jp_msg, my_nonce, row_base, col_base, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}
