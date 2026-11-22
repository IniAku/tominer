// Clean-room AMD RDNA2 Wave32 `v_dot4_i32_i8` NoisyGEMM + Keyed-BLAKE3 Jackpot Kernel.
// Compiled offline with `-mno-wavefrontsize64 -DPRL_RDNA2_DOT4=1`.
//
// Fast path (`tile_h == 16 && tile_w == 16`):
//   128x128 macro-tile (8x8 = 64 Pearl 16x16 tiles per CTA), M-major CTA swizzle (`GROUP_N = 4`)
//   for L2/Infinity-Cache locality, coalesced 64B global loads into K-major XOR-swizzled LDS
//   (0 bank conflicts), 8x8 per-thread register blocking, 4-lane butterfly shuffle XOR-fold every
//   `rank` slice, and 64-parallel final keyed-BLAKE3 jackpot checks.
// Fallback path (`tile_h != 16 || tile_w != 16`):
//   Generic `tile_h * tile_w <= 256` single-tile path covering extended self-test shapes
//   (`8x16`, `8x32`, `2x64`, `1x256`, `256x1`, etc.).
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

extern "C" __global__ __launch_bounds__(256, 2)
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
    constexpr uint32_t LDS_STRIDE_128 = 132u; // 128 + 4 words: 16 B aligned & 0-bank-conflict stride

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || k == 0u || rank == 0u) {
        return;
    }

    // Unified static LDS (~16.9 KiB): K-major XOR-swizzled 128x128 stages overlaid with jackpot buffer.
    __shared__ alignas(16) union {
        struct {
            int32_t a[16][LDS_STRIDE_128];
            int32_t b[16][LDS_STRIDE_128];
        } macro;
        int32_t  gen_ab[MAX_AB_ROWS][K_PAD_WORDS];
        uint32_t jp[64][16];
    } s_mem;

    __shared__ uint32_t s_seed_a[8];
    __shared__ uint32_t s_bound_le[8];
    __shared__ uint32_t s_cancelled;

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed_a[tid] = a_noise_seed_words[tid];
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

    if (tile_h == 16u && tile_w == 16u) {
        // M-major CTA swizzling (`GROUP_N = 4`) for L2 / Infinity Cache reuse across B.
        uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
        constexpr uint32_t GROUP_N = 4u;
        uint32_t group_size = gridDim.y * GROUP_N;
        uint32_t group_id = bid / group_size;
        uint32_t first_n = group_id * GROUP_N;
        uint32_t group_n_w = (first_n + GROUP_N <= gridDim.x) ? GROUP_N : (gridDim.x - first_n);
        uint32_t in_group = bid - group_id * group_size;
        uint32_t tile_n = first_n + (in_group % group_n_w);
        uint32_t tile_m = in_group / group_n_w;
        uint32_t macro_row_base = row_start + tile_m * 128u;
        uint32_t macro_col_base = tile_n * 128u;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        // Partition 256 threads (8 Wave32s) into 64 Pearl 16x16 tiles (4 lanes/tile, 8x8 per thread).
        uint32_t tile_id = tid >> 2;
        uint32_t l4      = tid & 3u;
        uint32_t wave_id = tid >> 5;
        uint32_t lane    = tid & 31u;
        uint32_t t_m     = ((wave_id >> 1) << 1) + ((lane >> 4) & 1u);
        uint32_t t_n     = ((wave_id & 1u) << 2) + ((lane >> 2) & 3u);
        uint32_t my_r    = (t_m << 4) + ((l4 >> 1) << 3);
        uint32_t my_c    = (t_n << 4) + ((l4 & 1u) << 3);

        // Coalesced 64 B/row global load mapping: 4 threads per row cover K=64 (16 bytes each).
        uint32_t ld_row0 = tid >> 2;
        uint32_t ld_row1 = ld_row0 + 64u;
        uint32_t ld_v4   = tid & 3u;
        uint32_t kw_base = ld_v4 << 2;
        uint32_t swiz_bit = (ld_v4 & 2u) ? 8u : 0u;
        uint32_t swiz_row0 = ld_row0 ^ swiz_bit;
        uint32_t swiz_row1 = ld_row1 ^ swiz_bit;

        uint32_t g_row0 = macro_row_base + ld_row0;
        uint32_t g_row1 = macro_row_base + ld_row1;
        uint32_t g_col0 = macro_col_base + ld_row0;
        uint32_t g_col1 = macro_col_base + ld_row1;
        bool     va0    = (g_row0 < valid_rows_end);
        bool     va1    = (g_row1 < valid_rows_end);
        bool     vb0    = (g_col0 < n);
        bool     vb1    = (g_col1 < n);

        const int8_t* ptr_a0 = noise_a + static_cast<uint64_t>(g_row0) * static_cast<uint64_t>(k) + (ld_v4 << 4);
        const int8_t* ptr_a1 = noise_a + static_cast<uint64_t>(g_row1) * static_cast<uint64_t>(k) + (ld_v4 << 4);
        const int8_t* ptr_b0 = noise_b_t + static_cast<uint64_t>(g_col0) * static_cast<uint64_t>(k) + (ld_v4 << 4);
        const int8_t* ptr_b1 = noise_b_t + static_cast<uint64_t>(g_col1) * static_cast<uint64_t>(k) + (ld_v4 << 4);

        int32_t acc[8][8];
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                acc[r][c] = 0;
            }
        }
        uint32_t jp0 = 0u, jp1 = 0u, jp2 = 0u, jp3 = 0u;
        uint32_t slice_idx_mod16 = 0u;

        uint32_t num_chunks = k >> 6;
        for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
            if ((chunk & 3u) == 0u && cancel_epoch_ptr != nullptr) {
                if (tid == 0u) {
                    uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
                __syncthreads();
                if (s_cancelled != 0u) {
                    return;
                }
            }

            uint32_t k_off = chunk << 6;
            uint4 ga0 = va0 ? *reinterpret_cast<const uint4*>(ptr_a0 + k_off) : uint4{0u, 0u, 0u, 0u};
            uint4 ga1 = va1 ? *reinterpret_cast<const uint4*>(ptr_a1 + k_off) : uint4{0u, 0u, 0u, 0u};
            uint4 gb0 = vb0 ? *reinterpret_cast<const uint4*>(ptr_b0 + k_off) : uint4{0u, 0u, 0u, 0u};
            uint4 gb1 = vb1 ? *reinterpret_cast<const uint4*>(ptr_b1 + k_off) : uint4{0u, 0u, 0u, 0u};

            s_mem.macro.a[kw_base + 0u][swiz_row0] = static_cast<int32_t>(ga0.x);
            s_mem.macro.a[kw_base + 1u][swiz_row0] = static_cast<int32_t>(ga0.y);
            s_mem.macro.a[kw_base + 2u][swiz_row0] = static_cast<int32_t>(ga0.z);
            s_mem.macro.a[kw_base + 3u][swiz_row0] = static_cast<int32_t>(ga0.w);
            s_mem.macro.a[kw_base + 0u][swiz_row1] = static_cast<int32_t>(ga1.x);
            s_mem.macro.a[kw_base + 1u][swiz_row1] = static_cast<int32_t>(ga1.y);
            s_mem.macro.a[kw_base + 2u][swiz_row1] = static_cast<int32_t>(ga1.z);
            s_mem.macro.a[kw_base + 3u][swiz_row1] = static_cast<int32_t>(ga1.w);

            s_mem.macro.b[kw_base + 0u][swiz_row0] = static_cast<int32_t>(gb0.x);
            s_mem.macro.b[kw_base + 1u][swiz_row0] = static_cast<int32_t>(gb0.y);
            s_mem.macro.b[kw_base + 2u][swiz_row0] = static_cast<int32_t>(gb0.z);
            s_mem.macro.b[kw_base + 3u][swiz_row0] = static_cast<int32_t>(gb0.w);
            s_mem.macro.b[kw_base + 0u][swiz_row1] = static_cast<int32_t>(gb1.x);
            s_mem.macro.b[kw_base + 1u][swiz_row1] = static_cast<int32_t>(gb1.y);
            s_mem.macro.b[kw_base + 2u][swiz_row1] = static_cast<int32_t>(gb1.z);
            s_mem.macro.b[kw_base + 3u][swiz_row1] = static_cast<int32_t>(gb1.w);
            __syncthreads();

            #pragma unroll
            for (uint32_t kw = 0u; kw < 16u; ++kw) {
                uint32_t sw    = kw & 8u;
                uint32_t r_idx = my_r ^ sw;
                uint32_t c_idx = my_c ^ sw;
                uint4 a_lo = *reinterpret_cast<const uint4*>(&s_mem.macro.a[kw][r_idx]);
                uint4 a_hi = *reinterpret_cast<const uint4*>(&s_mem.macro.a[kw][r_idx + 4u]);
                uint4 b_lo = *reinterpret_cast<const uint4*>(&s_mem.macro.b[kw][c_idx]);
                uint4 b_hi = *reinterpret_cast<const uint4*>(&s_mem.macro.b[kw][c_idx + 4u]);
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
            __syncthreads();

            uint32_t k_done = (chunk + 1u) << 6;
            if ((k_done & rank_mask) == 0u) {
                uint32_t x = 0u;
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    #pragma unroll
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        x ^= static_cast<uint32_t>(acc[r][c]);
                    }
                }
                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
                if (l4 == (slice_idx_mod16 & 3u)) {
                    uint32_t slot = slice_idx_mod16 >> 2;
                    if (slot == 0u)      { jp0 = rotl32(jp0, 13u) ^ x; }
                    else if (slot == 1u) { jp1 = rotl32(jp1, 13u) ^ x; }
                    else if (slot == 2u) { jp2 = rotl32(jp2, 13u) ^ x; }
                    else                 { jp3 = rotl32(jp3, 13u) ^ x; }
                }
                slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            }
        }

        s_mem.jp[tile_id][l4]       = jp0;
        s_mem.jp[tile_id][l4 + 4u]  = jp1;
        s_mem.jp[tile_id][l4 + 8u]  = jp2;
        s_mem.jp[tile_id][l4 + 12u] = jp3;
        __syncthreads();

        if (tid < 64u) {
            uint32_t e_wave = tid >> 3;
            uint32_t e_tm   = ((e_wave >> 1) << 1) + ((tid >> 2) & 1u);
            uint32_t e_tn   = ((e_wave & 1u) << 2) + (tid & 3u);
            uint32_t ht_row_base = macro_row_base + (e_tm << 4);
            uint32_t ht_col_base = macro_col_base + (e_tn << 4);
            if (ht_row_base + 16u <= valid_rows_end && ht_col_base + 16u <= n) {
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

    // Generic fallback for non-16x16 geometries (8x16, 8x32, 2x64, etc.).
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
