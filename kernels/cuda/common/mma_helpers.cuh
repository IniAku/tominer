// Clean-room NVIDIA Tensor Core MMA & async shared-memory copy helpers.
// Enforces non-saturating 32-bit wrapping INT8xINT8->INT32 accumulation (no `.satfinite`)
// for bit-exact parity with CPU `pow_ref.rs`.
//
// Fast path (`tile_h == 16 && tile_w == 16`):
//   64x128 macro-tile (4x8 = 32 Pearl 16x16 tiles per CTA), 2-stage double-buffered `cp.async`,
//   XOR-swizzled SMEM staging (`24 KiB` SMEM -> 4 CTAs/SM on Ada/Blackwell), 8 warps each owning
//   a 32x32 sub-block (4 Pearl 16x16 tiles via 2x4 `m16n8k32` MMA), and zero-SMEM register
//   warp-butterfly XOR-fold every `rank` slice.
// Fallback path (`tile_h != 16 || tile_w != 16`):
//   Generic `dp4a_s32` single-tile (`tile_h * tile_w <= 256`) path covering all extended self-test shapes.
#ifndef TOMINER_CUDA_MMA_HELPERS_CUH
#define TOMINER_CUDA_MMA_HELPERS_CUH

#include <stdint.h>
#include "common/pearl_math.cuh"

namespace tominer {
namespace mma {

__device__ __forceinline__ int32_t dp4a_s32(int32_t a4, int32_t b4, int32_t acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a4), "r"(b4), "r"(acc));
    return out;
#else
    uint32_t sum = static_cast<uint32_t>(acc);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        int32_t va = static_cast<int8_t>(static_cast<uint32_t>(a4) >> (i * 8u));
        int32_t vb = static_cast<int8_t>(static_cast<uint32_t>(b4) >> (i * 8u));
        sum += static_cast<uint32_t>(va * vb);
    }
    return static_cast<int32_t>(sum);
#endif
}

// Turing sm_75+ 8x8x16 signed INT8 Tensor Core MMA (wrapping s32 accumulation).
__device__ __forceinline__ void mma_m8n8k16_s8(
    int32_t& d0,
    int32_t& d1,
    uint32_t a0,
    uint32_t b0,
    int32_t  c0,
    int32_t  c1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1)
    );
#else
    (void)a0;
    (void)b0;
    d0 = c0;
    d1 = c1;
#endif
}

// Ampere sm_80+ / Ada sm_89 / Hopper sm_90 / Blackwell sm_100-120
// 16x8x32 signed INT8 Tensor Core MMA (wrapping s32 accumulation).
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0,
    int32_t& d1,
    int32_t& d2,
    int32_t& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    int32_t  c0,
    int32_t  c1,
    int32_t  c2,
    int32_t  c3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// 16-byte asynchronous global-to-shared copy (Ampere sm_80+ cp.async.cg.shared.global).
__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <bool UseCpAsync, bool LowMemClockHint>
__device__ __forceinline__ void gemm_m16n8k32_slice_impl(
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
    pearl::HitRecord* __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    constexpr uint32_t MACRO_K_WORDS = 16u;  // 64 B / 4
    constexpr uint32_t GEN_PAD_WORDS = 12u;  // 32 B / 4 + 4 pad words
    constexpr uint32_t MAX_AB_ROWS   = 257u;

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || k == 0u || rank == 0u) {
        return;
    }

    // 24.0 KiB unified static SMEM (`<= 48 KiB` default static limit, fits up to 4-5 CTAs/SM on Ada/Blackwell).
    __shared__ __align__(16) union {
        struct {
            int32_t a[2][64][MACRO_K_WORDS];
            int32_t b[2][128][MACRO_K_WORDS];
        } macro;
        int32_t  gen_ab[MAX_AB_ROWS][GEN_PAD_WORDS];
        uint32_t jp[32][16];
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
        constexpr uint32_t GROUP_N = 4u;
        uint32_t cta_linear = blockIdx.y * gridDim.x + blockIdx.x;
        uint32_t group_size = gridDim.y * GROUP_N;
        uint32_t group_id_n = cta_linear / group_size;
        uint32_t group_n_start = group_id_n * GROUP_N;
        uint32_t rem_n = gridDim.x - group_n_start;
        uint32_t width_n = (rem_n < GROUP_N) ? rem_n : GROUP_N;
        uint32_t in_group = cta_linear - group_id_n * group_size;
        uint32_t tile_m = in_group / width_n;
        uint32_t tile_n = group_n_start + (in_group - tile_m * width_n);
        uint32_t macro_row_base = row_start + tile_m * 64u;
        uint32_t macro_col_base = tile_n * 128u;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        uint32_t warp_id  = tid >> 5;   // 0..7
        uint32_t lane     = tid & 31u;  // 0..31
        uint32_t lane16   = lane & 15u; // 0..15
        uint32_t group_id = lane >> 2;  // 0..7
        uint32_t tid_in_g = lane & 3u;  // 0..3

        uint32_t warp_m = warp_id >> 2; // 0..1 (32 rows each)
        uint32_t warp_n = warp_id & 3u; // 0..3 (32 cols each = 2 Pearl 16x16 tiles)
        uint32_t w_r_base = warp_m << 5;
        uint32_t w_c_base = warp_n << 5;

        int32_t acc[2][4][4];
        #pragma unroll
        for (uint32_t wm = 0u; wm < 2u; ++wm) {
            #pragma unroll
            for (uint32_t wn = 0u; wn < 4u; ++wn) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    acc[wm][wn][q] = 0;
                }
            }
        }
        uint32_t my_jp_ht[2][2] = {{0u, 0u}, {0u, 0u}};
        uint32_t slice_idx_mod16 = 0u;

        // 768 total 16 B chunks per 64 B K-stage:
        //   0..255   -> 64 rows of A x 4 chunks
        //   256..767 -> 128 cols of B_T x 4 chunks
        auto stage_ab = [&](uint32_t stage, uint32_t k_off) {
            #pragma unroll
            for (uint32_t step = 0u; step < 3u; ++step) {
                uint32_t idx = tid + step * 256u;
                if (idx < 256u) {
                    uint32_t r = idx >> 2;
                    uint32_t v = idx & 3u;
                    uint32_t v_swiz = v ^ (r & 3u);
                    int32_t* dst = &s_mem.macro.a[stage][r][v_swiz << 2];
                    uint32_t g_r = macro_row_base + r;
                    if (g_r < valid_rows_end) {
                        const int8_t* src = noise_a
                            + static_cast<uint64_t>(g_r) * static_cast<uint64_t>(k)
                            + k_off + (v << 4);
                        if constexpr (UseCpAsync) {
                            cp_async_cg_16b(dst, src);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(dst) = uint4{0u, 0u, 0u, 0u};
                    }
                } else {
                    uint32_t b_idx = idx - 256u;
                    uint32_t c = b_idx >> 2;
                    uint32_t v = b_idx & 3u;
                    uint32_t v_swiz = v ^ (c & 3u);
                    int32_t* dst = &s_mem.macro.b[stage][c][v_swiz << 2];
                    uint32_t g_c = macro_col_base + c;
                    if (g_c < n) {
                        const int8_t* src = noise_b_t
                            + static_cast<uint64_t>(g_c) * static_cast<uint64_t>(k)
                            + k_off + (v << 4);
                        if constexpr (UseCpAsync) {
                            cp_async_cg_16b(dst, src);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(dst) = uint4{0u, 0u, 0u, 0u};
                    }
                }
            }
            if constexpr (UseCpAsync) {
                cp_async_commit();
            }
        };

        constexpr uint32_t CANCEL_CHUNK_MASK = 31u; // check cancel_epoch at chunk 0 and every 2048 K-bytes
        uint32_t num_chunks = k >> 6; // k / 64

        if (num_chunks > 0u) {
            stage_ab(0u, 0u);
            uint32_t cur_stage = 0u;

            for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
                uint32_t next_chunk = chunk + 1u;
                uint32_t next_stage = cur_stage ^ 1u;
                if (next_chunk < num_chunks) {
                    stage_ab(next_stage, next_chunk << 6);
                    if constexpr (UseCpAsync) {
                        cp_async_wait_group<1>();
                    }
                } else {
                    if constexpr (UseCpAsync) {
                        cp_async_wait_group<0>();
                    }
                }
                __syncthreads();

                if ((chunk & CANCEL_CHUNK_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                    if (tid == 0u) {
                        uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
                        s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                    }
                    __syncthreads();
                    if (s_cancelled != 0u) {
                        if constexpr (UseCpAsync) {
                            cp_async_wait_group<0>();
                            __syncthreads();
                        }
                        return;
                    }
                }

                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t v_even = ks << 1;
                    uint32_t v_odd  = v_even | 1u;
                    uint32_t swiz_e = (v_even ^ (group_id & 3u)) << 2;
                    uint32_t swiz_o = (v_odd  ^ (group_id & 3u)) << 2;

                    uint32_t a0[2], a1[2], a2[2], a3[2];
                    #pragma unroll
                    for (uint32_t wm = 0u; wm < 2u; ++wm) {
                        uint32_t r0 = w_r_base + (wm << 4) + group_id;
                        uint32_t r1 = r0 + 8u;
                        a0[wm] = static_cast<uint32_t>(s_mem.macro.a[cur_stage][r0][swiz_e + tid_in_g]);
                        a1[wm] = static_cast<uint32_t>(s_mem.macro.a[cur_stage][r1][swiz_e + tid_in_g]);
                        a2[wm] = static_cast<uint32_t>(s_mem.macro.a[cur_stage][r0][swiz_o + tid_in_g]);
                        a3[wm] = static_cast<uint32_t>(s_mem.macro.a[cur_stage][r1][swiz_o + tid_in_g]);
                    }

                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (uint32_t wn = 0u; wn < 4u; ++wn) {
                        uint32_t bc = w_c_base + (wn << 3) + group_id;
                        b0[wn] = static_cast<uint32_t>(s_mem.macro.b[cur_stage][bc][swiz_e + tid_in_g]);
                        b1[wn] = static_cast<uint32_t>(s_mem.macro.b[cur_stage][bc][swiz_o + tid_in_g]);
                    }

                    #pragma unroll
                    for (uint32_t wm = 0u; wm < 2u; ++wm) {
                        #pragma unroll
                        for (uint32_t wn = 0u; wn < 4u; ++wn) {
                            mma_m16n8k32_s8(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a0[wm], a1[wm], a2[wm], a3[wm],
                                b0[wn], b1[wn],
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]
                            );
                        }
                    }

                    uint32_t k_done = (chunk << 6) + ((ks + 1u) << 5);
                    if ((k_done & rank_mask) == 0u) {
                        #pragma unroll
                        for (uint32_t hm = 0u; hm < 2u; ++hm) {
                            #pragma unroll
                            for (uint32_t hn = 0u; hn < 2u; ++hn) {
                                uint32_t wn0 = hn << 1;
                                uint32_t wn1 = wn0 | 1u;
                                uint32_t x = static_cast<uint32_t>(acc[hm][wn0][0])
                                           ^ static_cast<uint32_t>(acc[hm][wn0][1])
                                           ^ static_cast<uint32_t>(acc[hm][wn0][2])
                                           ^ static_cast<uint32_t>(acc[hm][wn0][3])
                                           ^ static_cast<uint32_t>(acc[hm][wn1][0])
                                           ^ static_cast<uint32_t>(acc[hm][wn1][1])
                                           ^ static_cast<uint32_t>(acc[hm][wn1][2])
                                           ^ static_cast<uint32_t>(acc[hm][wn1][3]);
                                x ^= pearl::shfl_xor_u32(0xFFFFFFFFu, x, 16);
                                x ^= pearl::shfl_xor_u32(0xFFFFFFFFu, x, 8);
                                x ^= pearl::shfl_xor_u32(0xFFFFFFFFu, x, 4);
                                x ^= pearl::shfl_xor_u32(0xFFFFFFFFu, x, 2);
                                x ^= pearl::shfl_xor_u32(0xFFFFFFFFu, x, 1);
                                if (lane16 == slice_idx_mod16) {
                                    my_jp_ht[hm][hn] = pearl::rotl32(my_jp_ht[hm][hn], 13u) ^ x;
                                }
                            }
                        }
                        slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
                    }
                }

                __syncthreads();
                cur_stage = next_stage;
            }
        }

        if (lane < 16u) {
            uint32_t w_base = warp_id << 2;
            s_mem.jp[w_base + 0u][lane] = my_jp_ht[0][0];
            s_mem.jp[w_base + 1u][lane] = my_jp_ht[0][1];
            s_mem.jp[w_base + 2u][lane] = my_jp_ht[1][0];
            s_mem.jp[w_base + 3u][lane] = my_jp_ht[1][1];
        }
        __syncthreads();

        if (tid < 32u) {
            uint32_t tw   = tid >> 2;
            uint32_t tl   = tid & 3u;
            uint32_t tw_m = tw >> 2;
            uint32_t tw_n = tw & 3u;
            uint32_t ht_row_base = macro_row_base + (tw_m << 5) + ((tl >> 1) << 4);
            uint32_t ht_col_base = macro_col_base + (tw_n << 5) + ((tl & 1u) << 4);
            if (ht_row_base + 16u <= valid_rows_end && ht_col_base + 16u <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    jp_msg[i] = s_mem.jp[tid][i];
                }
                pearl::jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_row_base, ht_col_base, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
        return;
    }

    // Generic DP4A fallback for non-16x16 geometries (8x16, 8x32, 2x64, etc.).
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

    for (uint32_t k_base = 0u; k_base < k; k_base += 32u) {
        if ((k_base & 255u) == 0u && cancel_epoch_ptr != nullptr) {
            if (tid == 0u) {
                uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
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
            uint4 a0 = *reinterpret_cast<const uint4*>(&s_mem.gen_ab[tr][0]);
            uint4 a1 = *reinterpret_cast<const uint4*>(&s_mem.gen_ab[tr][4]);
            uint4 b0 = *reinterpret_cast<const uint4*>(&s_mem.gen_ab[tile_h + tc][0]);
            uint4 b1 = *reinterpret_cast<const uint4*>(&s_mem.gen_ab[tile_h + tc][4]);
            acc = dp4a_s32(static_cast<int32_t>(a0.x), static_cast<int32_t>(b0.x), acc);
            acc = dp4a_s32(static_cast<int32_t>(a0.y), static_cast<int32_t>(b0.y), acc);
            acc = dp4a_s32(static_cast<int32_t>(a0.z), static_cast<int32_t>(b0.z), acc);
            acc = dp4a_s32(static_cast<int32_t>(a0.w), static_cast<int32_t>(b0.w), acc);
            acc = dp4a_s32(static_cast<int32_t>(a1.x), static_cast<int32_t>(b1.x), acc);
            acc = dp4a_s32(static_cast<int32_t>(a1.y), static_cast<int32_t>(b1.y), acc);
            acc = dp4a_s32(static_cast<int32_t>(a1.z), static_cast<int32_t>(b1.z), acc);
            acc = dp4a_s32(static_cast<int32_t>(a1.w), static_cast<int32_t>(b1.w), acc);
        }
        __syncthreads();

        uint32_t k_done = k_base + 32u;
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
                s_gen_jp[slice_idx_mod16] = pearl::rotl32(s_gen_jp[slice_idx_mod16], 13u) ^ xored;
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            __syncthreads();
        }
    }

    if (tid == 0u) {
        pearl::jackpot_hash_check_and_emit(
            s_seed_a, s_bound_le, s_gen_jp, nonce, row_base, col_base, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}

}  // namespace mma
}  // namespace tominer

#endif  // TOMINER_CUDA_MMA_HELPERS_CUH
