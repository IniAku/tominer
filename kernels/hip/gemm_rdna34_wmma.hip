// Clean-room AMD RDNA3 (`gfx11xx`) / RDNA4 (`gfx12xx`) Wave32 INT8 WMMA NoisyGEMM + Jackpot Kernel.
// Compiled offline with `-mno-wavefrontsize64 -DPRL_RDNA_WMMA=1`.
// Fast path (`tile_h == 16 && tile_w == 16`): 64x64 macro-tile across 8 Wave32 wavefronts (2 16x16 tiles/wave)
// with zero-LDS Wave32 butterfly shuffle XOR-fold every `rank` slice.
// Fallback path (`tile_h != 16 || tile_w != 16`): generic `sudot4` single-tile path.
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

__device__ __forceinline__ uint32_t wave32_xor_reduce_i32x8(int32x8_t acc) {
    uint32_t x = static_cast<uint32_t>(acc[0]) ^ static_cast<uint32_t>(acc[1])
               ^ static_cast<uint32_t>(acc[2]) ^ static_cast<uint32_t>(acc[3])
               ^ static_cast<uint32_t>(acc[4]) ^ static_cast<uint32_t>(acc[5])
               ^ static_cast<uint32_t>(acc[6]) ^ static_cast<uint32_t>(acc[7]);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 16);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 8);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 4);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
    x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
    return x;
}

extern "C" __global__ __launch_bounds__(256, 4)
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
    constexpr uint32_t K_PAD_WORDS   = 12u;
    constexpr uint32_t MAX_AB_ROWS   = 257u;

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || k == 0u || rank == 0u) {
        return;
    }

    __shared__ alignas(16) union {
        struct {
            int32_t a[2][64][K_PAD_WORDS];
            int32_t b[2][64][K_PAD_WORDS];
        } macro;
        int32_t  gen_ab[MAX_AB_ROWS][K_PAD_WORDS];
        uint32_t jp[16][16];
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
        uint32_t macro_row_base = row_start + blockIdx.y * 64u;
        uint32_t macro_col_base = blockIdx.x * 64u;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        uint32_t wave_id = tid >> 5;   // 0..7
        uint32_t lane    = tid & 31u;  // 0..31
        uint32_t lane16  = lane & 15u; // 0..15
        uint32_t half    = lane >> 4;  // 0..1

        // Wave `wave_id` owns two adjacent 16x16 Pearl hash tiles along N:
        //   tile 0 = (ht_m, ht_n0), tile 1 = (ht_m, ht_n1) where ht_m = wave_id >> 1, ht_n0 = (wave_id & 1)*2.
        uint32_t ht_m  = wave_id >> 1;          // 0..3
        uint32_t ht_n0 = (wave_id & 1u) << 1;   // 0 or 2
        uint32_t a_row = (ht_m << 4) + lane16;
        uint32_t b_col0 = (ht_n0 << 4) + lane16;
        uint32_t b_col1 = ((ht_n0 + 1u) << 4) + lane16;

        bool     is_b_loader = (tid >= 128u);
        uint32_t ld_t        = is_b_loader ? (tid - 128u) : tid;
        uint32_t ld_idx      = ld_t >> 1;
        uint32_t ld_v4       = ld_t & 1u;
        uint32_t g_idx       = is_b_loader ? (macro_col_base + ld_idx) : (macro_row_base + ld_idx);
        bool     ld_valid    = is_b_loader ? (g_idx < n) : (g_idx < valid_rows_end);
        const int8_t* g_base = (is_b_loader ? noise_b_t : noise_a)
                             + static_cast<uint64_t>(g_idx) * static_cast<uint64_t>(k)
                             + (ld_v4 << 4);

        auto load_gmem_v4 = [&](uint32_t k_off) -> uint4 {
            if (ld_valid) {
                return *reinterpret_cast<const uint4*>(g_base + k_off);
            }
            return uint4{0u, 0u, 0u, 0u};
        };

        auto store_smem_v4 = [&](uint32_t stage, uint4 val) {
            uint4* dst = is_b_loader
                ? reinterpret_cast<uint4*>(&s_mem.macro.b[stage][ld_idx][ld_v4 << 2])
                : reinterpret_cast<uint4*>(&s_mem.macro.a[stage][ld_idx][ld_v4 << 2]);
            *dst = val;
        };

        int32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        int32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t my_jp0 = 0u;
        uint32_t my_jp1 = 0u;
        uint32_t slice_idx_mod16 = 0u;

        uint32_t num_chunks = k >> 5;
        store_smem_v4(0u, load_gmem_v4(0u));
        __syncthreads();

        uint32_t cur_stage = 0u;
        for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
            if ((chunk & 7u) == 0u && cancel_epoch_ptr != nullptr) {
                if (tid == 0u) {
                    uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
                __syncthreads();
                if (s_cancelled != 0u) {
                    return;
                }
            }

            uint32_t next_chunk = chunk + 1u;
            uint32_t next_stage = cur_stage ^ 1u;
            uint4 pref_v4 = {0u, 0u, 0u, 0u};
            if (next_chunk < num_chunks) {
                pref_v4 = load_gmem_v4(next_chunk << 5);
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t k_w = ks << 2;
#if defined(PRL_TARGET_GFX12)
                uint32_t k_half_w = k_w + (half << 1);
                int32x2_t a_vec  = *reinterpret_cast<const int32x2_t*>(&s_mem.macro.a[cur_stage][a_row][k_half_w]);
                int32x2_t b_vec0 = *reinterpret_cast<const int32x2_t*>(&s_mem.macro.b[cur_stage][b_col0][k_half_w]);
                int32x2_t b_vec1 = *reinterpret_cast<const int32x2_t*>(&s_mem.macro.b[cur_stage][b_col1][k_half_w]);
                acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_vec, true, b_vec0, acc0, false);
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_vec, true, b_vec1, acc1, false);
#else
                int32x4_t a_vec  = *reinterpret_cast<const int32x4_t*>(&s_mem.macro.a[cur_stage][a_row][k_w]);
                int32x4_t b_vec0 = *reinterpret_cast<const int32x4_t*>(&s_mem.macro.b[cur_stage][b_col0][k_w]);
                int32x4_t b_vec1 = *reinterpret_cast<const int32x4_t*>(&s_mem.macro.b[cur_stage][b_col1][k_w]);
                acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec0, acc0, false);
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec1, acc1, false);
#endif
            }

            uint32_t k_done = (chunk + 1u) << 5;
            if ((k_done & rank_mask) == 0u) {
                uint32_t x0 = wave32_xor_reduce_i32x8(acc0);
                uint32_t x1 = wave32_xor_reduce_i32x8(acc1);
                if (lane16 == slice_idx_mod16) {
                    my_jp0 = rotl32(my_jp0, 13u) ^ x0;
                    my_jp1 = rotl32(my_jp1, 13u) ^ x1;
                }
                slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            }

            if (next_chunk < num_chunks) {
                store_smem_v4(next_stage, pref_v4);
                __syncthreads();
                cur_stage = next_stage;
            }
        }

        __syncthreads();
        if (lane < 16u) {
            s_mem.jp[wave_id * 2u + 0u][lane] = my_jp0;
            s_mem.jp[wave_id * 2u + 1u][lane] = my_jp1;
        }
        __syncthreads();

        if (tid < 16u) {
            uint32_t t_wave  = tid >> 1;
            uint32_t t_local = tid & 1u;
            uint32_t ht_row_base = macro_row_base + ((t_wave >> 1) << 4);
            uint32_t ht_col_base = macro_col_base + (((t_wave & 1u) * 2u + t_local) << 4);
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
