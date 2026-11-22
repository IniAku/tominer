// Clean-room NVIDIA Tensor Core MMA & async shared-memory copy helpers.
// Enforces non-saturating 32-bit wrapping INT8xINT8->INT32 accumulation (no `.satfinite`)
// for bit-exact parity with CPU `pow_ref.rs`.
//
// Fast path (`tile_h == 16 && tile_w == 16`):
//   128x128 macro-tile (8x8 = 64 Pearl 16x16 tiles per CTA), 3-stage `cp.async.cg`,
//   `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, bank-conflict-free XOR-swizzled SMEM
//   (`48.0 KiB` static SMEM), 8 warps each owning a 64x32 sub-block (8 Pearl tiles via
//   4x4 `m16n8k32` MMA), GROUP_N=4 M-major CTA swizzling, and warp-butterfly XOR-fold.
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

// Warp-synchronous 4x (8x8 b16) shared-memory matrix load (`sm_75+`).
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#else
    (void)smem_ptr;
    r0 = 0u; r1 = 0u; r2 = 0u; r3 = 0u;
#endif
}

// Block-wide predicate OR reduction barrier (zero shared memory).
__device__ __forceinline__ uint32_t syncthreads_or_u32(uint32_t pred) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm volatile(
        "{\n\t"
        ".reg .pred %%p_in, %%p_out;\n\t"
        "setp.ne.u32 %%p_in, %1, 0;\n\t"
        "bar.red.or.pred %%p_out, 0, %%p_in;\n\t"
        "selp.u32 %0, 1, 0, %%p_out;\n\t"
        "}\n"
        : "=r"(out)
        : "r"(pred)
    );
    return out;
#else
    return pred;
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

    // Exact 49,152 B (48.0 KiB) unified static SMEM union (within default 48 KiB limit).
    __shared__ __align__(16) union {
        struct {
            int32_t a[3][128][MACRO_K_WORDS];
            int32_t b[3][128][MACRO_K_WORDS];
        } macro;
        struct {
            uint32_t jp[64][16];
            uint32_t seed_a[8];
            uint32_t bound_le[8];
        } epilogue;
        struct {
            int32_t  ab[MAX_AB_ROWS][GEN_PAD_WORDS];
            int32_t  c_tile[256];
            uint32_t jp[16];
            uint32_t seed_a[8];
            uint32_t bound_le[8];
        } gen;
    } s_mem;

    uint32_t tid = threadIdx.x;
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
        uint32_t macro_row_base = row_start + tile_m * 128u;
        uint32_t macro_col_base = tile_n * 128u;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        uint32_t warp_id  = tid >> 5;   // 0..7
        uint32_t lane     = tid & 31u;  // 0..31
        uint32_t lane16   = lane & 15u; // 0..15

        // Each warp owns a 64x32 sub-block = 4x2 = 8 Pearl 16x16 tiles (`hm=0..3, hn=0..1`),
        // computed via 4x4 `m16n8k32` MMAs (`wm=0..3, wn=0..3`).
        uint32_t warp_m   = warp_id >> 2; // 0..1 (64 rows each)
        uint32_t warp_n   = warp_id & 3u; // 0..3 (32 cols each)
        uint32_t w_r_base = warp_m << 6;
        uint32_t w_c_base = warp_n << 5;

        int32_t acc[4][4][4];
        #pragma unroll
        for (uint32_t wm = 0u; wm < 4u; ++wm) {
            #pragma unroll
            for (uint32_t wn = 0u; wn < 4u; ++wn) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    acc[wm][wn][q] = 0;
                }
            }
        }
        uint32_t my_jp_ht[4][2] = {
            {0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}
        };
        uint32_t slice_idx_mod16 = 0u;

        // Stages 128 rows of A (512 16B chunks = 2x256) and 128 cols of B_T (512 16B chunks = 2x256)
        // using bank-conflict-free XOR swizzle `v ^ ((idx_row >> 1) & 3u)`.
        auto stage_ab = [&](uint32_t stage, uint32_t k_off) {
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                uint32_t idx = tid + step * 256u;
                uint32_t r = idx >> 2;
                uint32_t v = idx & 3u;
                uint32_t v_swiz = v ^ ((r >> 1) & 3u);
                int32_t* dst_a = &s_mem.macro.a[stage][r][v_swiz << 2];
                uint32_t g_r = macro_row_base + r;
                if (g_r < valid_rows_end) {
                    const int8_t* src_a = noise_a
                        + static_cast<uint64_t>(g_r) * static_cast<uint64_t>(k)
                        + k_off + (v << 4);
                    if constexpr (UseCpAsync) {
                        cp_async_cg_16b(dst_a, src_a);
                    } else {
                        *reinterpret_cast<uint4*>(dst_a) = *reinterpret_cast<const uint4*>(src_a);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst_a) = uint4{0u, 0u, 0u, 0u};
                }

                int32_t* dst_b = &s_mem.macro.b[stage][r][v_swiz << 2];
                uint32_t g_c = macro_col_base + r;
                if (g_c < n) {
                    const int8_t* src_b = noise_b_t
                        + static_cast<uint64_t>(g_c) * static_cast<uint64_t>(k)
                        + k_off + (v << 4);
                    if constexpr (UseCpAsync) {
                        cp_async_cg_16b(dst_b, src_b);
                    } else {
                        *reinterpret_cast<uint4*>(dst_b) = *reinterpret_cast<const uint4*>(src_b);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst_b) = uint4{0u, 0u, 0u, 0u};
                }
            }
            if constexpr (UseCpAsync) {
                cp_async_commit();
            }
        };

        (void)LowMemClockHint;
        constexpr uint32_t CANCEL_CHUNK_MASK = 31u; // check cancel_epoch at chunk 0 and every 2048 K-bytes
        uint32_t num_chunks = k >> 6; // k / 64

        if (num_chunks > 0u) {
            stage_ab(0u, 0u);
            if (num_chunks > 1u) {
                stage_ab(1u, 64u);
            }
            uint32_t cur_stage = 0u;

            for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
                if constexpr (UseCpAsync) {
                    if (chunk + 1u < num_chunks) {
                        cp_async_wait_group<1>();
                    } else {
                        cp_async_wait_group<0>();
                    }
                }
                __syncthreads();

                if (chunk + 2u < num_chunks) {
                    uint32_t prefetch_stage = (cur_stage == 0u) ? 2u : (cur_stage - 1u);
                    stage_ab(prefetch_stage, (chunk + 2u) << 6);
                }

                if ((chunk & CANCEL_CHUNK_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                    uint32_t cancel_local = 0u;
                    if (tid == 0u) {
                        uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
                        cancel_local = (cur_epoch != expected_epoch) ? 1u : 0u;
                    }
                    if (syncthreads_or_u32(cancel_local) != 0u) {
                        if constexpr (UseCpAsync) {
                            cp_async_wait_group<0>();
                            __syncthreads();
                        }
                        return;
                    }
                }

                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t b_r0[2], b_r1[2], b_r2[2], b_r3[2];
                    #pragma unroll
                    for (uint32_t hn = 0u; hn < 2u; ++hn) {
                        uint32_t b_col = w_c_base + (hn << 4) + ((lane >> 4) << 3) + (lane & 7u);
                        uint32_t b_vec = (ks << 1) | ((lane >> 3) & 1u);
                        uint32_t b_v_swiz = b_vec ^ ((b_col >> 1) & 3u);
                        ldmatrix_x4(
                            b_r0[hn], b_r1[hn], b_r2[hn], b_r3[hn],
                            &s_mem.macro.b[cur_stage][b_col][b_v_swiz << 2]
                        );
                    }

                    #pragma unroll
                    for (uint32_t wm = 0u; wm < 4u; ++wm) {
                        uint32_t a0, a1, a2, a3;
                        uint32_t a_row = w_r_base + (wm << 4) + (lane & 15u);
                        uint32_t a_vec = (ks << 1) | (lane >> 4);
                        uint32_t a_v_swiz = a_vec ^ ((a_row >> 1) & 3u);
                        ldmatrix_x4(
                            a0, a1, a2, a3,
                            &s_mem.macro.a[cur_stage][a_row][a_v_swiz << 2]
                        );

                        mma_m16n8k32_s8(
                            acc[wm][0][0], acc[wm][0][1], acc[wm][0][2], acc[wm][0][3],
                            a0, a1, a2, a3,
                            b_r0[0], b_r1[0],
                            acc[wm][0][0], acc[wm][0][1], acc[wm][0][2], acc[wm][0][3]
                        );
                        mma_m16n8k32_s8(
                            acc[wm][1][0], acc[wm][1][1], acc[wm][1][2], acc[wm][1][3],
                            a0, a1, a2, a3,
                            b_r2[0], b_r3[0],
                            acc[wm][1][0], acc[wm][1][1], acc[wm][1][2], acc[wm][1][3]
                        );
                        mma_m16n8k32_s8(
                            acc[wm][2][0], acc[wm][2][1], acc[wm][2][2], acc[wm][2][3],
                            a0, a1, a2, a3,
                            b_r0[1], b_r1[1],
                            acc[wm][2][0], acc[wm][2][1], acc[wm][2][2], acc[wm][2][3]
                        );
                        mma_m16n8k32_s8(
                            acc[wm][3][0], acc[wm][3][1], acc[wm][3][2], acc[wm][3][3],
                            a0, a1, a2, a3,
                            b_r2[1], b_r3[1],
                            acc[wm][3][0], acc[wm][3][1], acc[wm][3][2], acc[wm][3][3]
                        );
                    }

                    uint32_t k_done = (chunk << 6) + ((ks + 1u) << 5);
                    if ((k_done & rank_mask) == 0u) {
                        #pragma unroll
                        for (uint32_t hm = 0u; hm < 4u; ++hm) {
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

                cur_stage = (cur_stage == 2u) ? 0u : (cur_stage + 1u);
            }
            if constexpr (UseCpAsync) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        if (tid < 8u) {
            s_mem.epilogue.seed_a[tid] = a_noise_seed_words[tid];
            s_mem.epilogue.bound_le[tid] = bound_le_words[tid];
        }
        if (lane < 16u) {
            uint32_t w_base = warp_id << 3;
            #pragma unroll
            for (uint32_t hm = 0u; hm < 4u; ++hm) {
                s_mem.epilogue.jp[w_base + (hm << 1) + 0u][lane] = my_jp_ht[hm][0];
                s_mem.epilogue.jp[w_base + (hm << 1) + 1u][lane] = my_jp_ht[hm][1];
            }
        }
        __syncthreads();

        if (tid < 64u) {
            uint32_t tw_m = tid >> 5;
            uint32_t tw_n = (tid >> 3) & 3u;
            uint32_t hm   = (tid & 7u) >> 1;
            uint32_t hn   = tid & 1u;
            uint32_t ht_row_base = macro_row_base + (tw_m << 6) + (hm << 4);
            uint32_t ht_col_base = macro_col_base + (tw_n << 5) + (hn << 4);
            if (ht_row_base + 16u <= valid_rows_end && ht_col_base + 16u <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    jp_msg[i] = s_mem.epilogue.jp[tid][i];
                }
                pearl::jackpot_hash_check_and_emit(
                    s_mem.epilogue.seed_a, s_mem.epilogue.bound_le, jp_msg, nonce,
                    ht_row_base, ht_col_base, job_gen,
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

    if (tid < 8u) {
        s_mem.gen.seed_a[tid] = a_noise_seed_words[tid];
        s_mem.gen.bound_le[tid] = bound_le_words[tid];
    }
    if (tid < 16u) {
        s_mem.gen.jp[tid] = 0u;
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
            uint32_t cancel_local = 0u;
            if (tid == 0u) {
                uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
                cancel_local = (cur_epoch != expected_epoch) ? 1u : 0u;
            }
            if (syncthreads_or_u32(cancel_local) != 0u) {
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
                *reinterpret_cast<uint4*>(&s_mem.gen.ab[r][v << 2]) = src[v];
            } else {
                uint32_t b_idx = idx - a_vecs_total;
                uint32_t c = b_idx >> 1;
                uint32_t v = b_idx & 1u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    noise_b_t + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
                );
                *reinterpret_cast<uint4*>(&s_mem.gen.ab[tile_h + c][v << 2]) = src[v];
            }
        }
        __syncthreads();

        if (tid < tile_cells) {
            uint4 a0 = *reinterpret_cast<const uint4*>(&s_mem.gen.ab[tr][0]);
            uint4 a1 = *reinterpret_cast<const uint4*>(&s_mem.gen.ab[tr][4]);
            uint4 b0 = *reinterpret_cast<const uint4*>(&s_mem.gen.ab[tile_h + tc][0]);
            uint4 b1 = *reinterpret_cast<const uint4*>(&s_mem.gen.ab[tile_h + tc][4]);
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
                s_mem.gen.c_tile[tid] = acc;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t xored = 0u;
                for (uint32_t i = 0u; i < tile_cells; ++i) {
                    xored ^= static_cast<uint32_t>(s_mem.gen.c_tile[i]);
                }
                s_mem.gen.jp[slice_idx_mod16] = pearl::rotl32(s_mem.gen.jp[slice_idx_mod16], 13u) ^ xored;
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            __syncthreads();
        }
    }

    if (tid == 0u) {
        pearl::jackpot_hash_check_and_emit(
            s_mem.gen.seed_a, s_mem.gen.bound_le, s_mem.gen.jp, nonce, row_base, col_base, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}

}  // namespace mma
}  // namespace tominer

#endif  // TOMINER_CUDA_MMA_HELPERS_CUH
