// Clean-room NVIDIA Tensor Core MMA & async shared-memory copy helpers.
// Enforces non-saturating 32-bit wrapping INT8xINT8->INT32 accumulation (no `.satfinite`)
// for bit-exact parity with CPU `pow_ref.rs`.
#ifndef TOMINER_CUDA_MMA_HELPERS_CUH
#define TOMINER_CUDA_MMA_HELPERS_CUH

#include <stdint.h>
#include "common/pearl_math.cuh"

namespace tominer {
namespace mma {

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

// Cooperatively stage A[row_base..+tile_h, k_base..+64] and B_T[col_base..+tile_w, k_base..+64]
// into a contiguous 16-byte-aligned unified SMEM stage via `cp.async.cg.shared.global` (16 B).
__device__ __forceinline__ void stage_ab_cp_async(
    int32_t*       stage_ab,
    const int8_t*  a_mat,
    const int8_t*  b_t_mat,
    uint32_t       row_base,
    uint32_t       col_base,
    uint32_t       k,
    uint32_t       k_base,
    uint32_t       a_vecs_total,
    uint32_t       ab_vecs_total,
    uint32_t       tid,
    uint32_t       block_threads
) {
    for (uint32_t idx = tid; idx < ab_vecs_total; idx += block_threads) {
        if (idx < a_vecs_total) {
            uint32_t r = idx >> 2;
            uint32_t v = idx & 3u;
            const int8_t* src = a_mat
                + static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(k)
                + k_base + (v << 4);
            cp_async_cg_16b(&stage_ab[idx << 2], src);
        } else {
            uint32_t b_idx = idx - a_vecs_total;
            uint32_t c = b_idx >> 2;
            uint32_t v = b_idx & 3u;
            const int8_t* src = b_t_mat
                + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k)
                + k_base + (v << 4);
            cp_async_cg_16b(&stage_ab[idx << 2], src);
        }
    }
    cp_async_commit();
}

// Synchronous 128-bit vectorized `uint4` staging fallback when `UseCpAsync == false`.
__device__ __forceinline__ void stage_ab_sync_v4(
    int32_t*       stage_ab,
    const int8_t*  a_mat,
    const int8_t*  b_t_mat,
    uint32_t       row_base,
    uint32_t       col_base,
    uint32_t       k,
    uint32_t       k_base,
    uint32_t       a_vecs_total,
    uint32_t       ab_vecs_total,
    uint32_t       tid,
    uint32_t       block_threads
) {
    uint4* dst_base = reinterpret_cast<uint4*>(stage_ab);
    for (uint32_t idx = tid; idx < ab_vecs_total; idx += block_threads) {
        const uint4* src_v4;
        if (idx < a_vecs_total) {
            uint32_t r = idx >> 2;
            uint32_t v = idx & 3u;
            src_v4 = reinterpret_cast<const uint4*>(
                a_mat + static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(k) + k_base
            ) + v;
        } else {
            uint32_t b_idx = idx - a_vecs_total;
            uint32_t c = b_idx >> 2;
            uint32_t v = b_idx & 3u;
            src_v4 = reinterpret_cast<const uint4*>(
                b_t_mat + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
            ) + v;
        }
        uint32_t x = src_v4->x;
        uint32_t y = src_v4->y;
        uint32_t z = src_v4->z;
        uint32_t w = src_v4->w;
        uint4* dst_v4 = &dst_base[idx];
        dst_v4->x = x;
        dst_v4->y = y;
        dst_v4->z = z;
        dst_v4->w = w;
    }
}

// Shared core for m16n8k32 Tensor Core NoisyGEMM slice execution (`sm_80`..`sm_120` + PTX).
// Parameterized on `UseCpAsync` and `LowMemClockHint` (for `-DPRL_MEM405=1` / `-DPRL_L2_PERSIST=1`).
template <bool UseCpAsync, bool LowMemClockHint>
__device__ __forceinline__ void gemm_m16n8k32_slice_impl(
    const int8_t*   __restrict__ a_mat,
    const int8_t*   __restrict__ b_t_mat,
    const uint32_t* __restrict__ k_job_words,
    const uint8_t*  __restrict__ root_a,
    const uint8_t*  __restrict__ root_b,
    const uint8_t*  __restrict__ target_be,
    uint32_t                     m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     tile_h,
    uint32_t                     tile_w,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint64_t                     nonce_base,
    uint32_t                     nonce_count,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    pearl::HitRecord* __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    constexpr uint32_t K_CHUNK_BYTES = 64u;
    constexpr uint32_t K_CHUNK_WORDS = 16u;  // 64 B / 4 = 16 i32 words (2 x K=32 MMA steps)
    constexpr uint32_t K_CHUNK_VECS4 = 4u;   // 64 B / 16 = 4 uint4 vectors
    constexpr uint32_t MAX_AB_ROWS   = 257u; // max(tile_h + tile_w) for tile_h * tile_w <= 256
    constexpr uint32_t DBUF_MAX_ROWS = 128u; // 2 stages * 128 * 64 B = 16,384 B <= 16,448 B

    uint32_t tile_cells = tile_h * tile_w;
    uint32_t ab_rows = tile_h + tile_w;
    if (tile_cells == 0u || tile_cells > 256u || ab_rows > MAX_AB_ROWS || nonce_count == 0u) {
        return;
    }

    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > row_start + row_count || row_base + tile_h > m || col_base + tile_w > n) {
        return;
    }

    // Compact unified static SMEM (~16.2 KiB total, 0 B dynamic SMEM):
    // holds either 2 async double-buffer stages (when tile_h + tile_w <= 128: <= 16 KiB)
    // or 1 single stage (when tile_h + tile_w <= 257: <= 16.06 KiB), overlaid with
    // disjoint post-K-loop reduction and nonce-tile buffers.
    __shared__ __align__(16) union {
        int32_t ab[MAX_AB_ROWS * K_CHUNK_WORDS];
        int32_t c_partial[2 * 256];
        int32_t c_tile[256];
    } s_mem;
    __shared__ uint32_t s_k_job[8];
    __shared__ uint32_t s_nu[8];
    __shared__ uint8_t  s_root_a[32];
    __shared__ uint8_t  s_root_b[32];
    __shared__ uint8_t  s_target_be[32];
    __shared__ uint32_t s_cancelled;

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_k_job[tid] = k_job_words[tid];
    }
    if (tid < 32u) {
        s_root_a[tid] = root_a[tid];
        s_root_b[tid] = root_b[tid];
        s_target_be[tid] = target_be[tid];
    }
    if (tid == 0u) {
        s_cancelled = 0u;
    }
    __syncthreads();

    uint32_t warp_id = tid >> 5;   // 0..7
    uint32_t lane    = tid & 31u;  // 0..31
    uint32_t group_id = lane >> 2; // 0..7
    uint32_t tid_in_g = lane & 3u; // 0..3

    uint32_t m_tiles = (tile_h + 15u) >> 4;
    uint32_t n_tiles = (tile_w + 7u) >> 3;
    uint32_t num_subtiles = m_tiles * n_tiles;

    // 2 K=32 MMA steps per 64 B chunk -> up to 2-way K split across warps when num_subtiles <= 4.
    uint32_t k_splits = (num_subtiles <= 4u) ? 2u : 1u;
    uint32_t active_warps = (num_subtiles <= 8u) ? (num_subtiles * k_splits) : 8u;
    if (active_warps > 8u) {
        active_warps = 8u;
    }

    uint32_t a_vecs_total = tile_h * K_CHUNK_VECS4;
    uint32_t ab_vecs_total = ab_rows * K_CHUNK_VECS4;
    uint32_t a_stage_words = tile_h * K_CHUNK_WORDS;
    uint32_t stage_words = ab_rows * K_CHUNK_WORDS;

    bool single_subtile_per_warp = (num_subtiles <= 8u);
    uint32_t my_subtile = single_subtile_per_warp ? (warp_id / k_splits) : warp_id;
    uint32_t my_ksplit  = single_subtile_per_warp ? (warp_id % k_splits) : 0u;
    uint32_t ks_step_count = 2u / k_splits;
    uint32_t ks_begin = my_ksplit * ks_step_count;

    // Under low-memclock (`-DPRL_MEM405=1`), poll cancel_epoch every 512 K-bytes to reduce PCIe snoops.
    constexpr uint32_t CANCEL_K_MASK = LowMemClockHint ? 511u : 255u;

    if (single_subtile_per_warp) {
        uint32_t sub_m = my_subtile / n_tiles;
        uint32_t sub_n = my_subtile - sub_m * n_tiles;
        uint32_t sub_r = sub_m << 4;
        uint32_t sub_c = sub_n << 3;
        uint32_t r0 = sub_r + group_id;
        uint32_t r1 = sub_r + group_id + 8u;
        uint32_t b_col = sub_c + group_id;

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

        if constexpr (UseCpAsync) {
            if (ab_rows <= DBUF_MAX_ROWS) {
                // 2-stage double-buffered cp.async K-loop pipelining (`cp_async_wait_group<1>()` overlap).
                // Covers 16x16, 8x16, 8x32, 2x64 within <= 16.5 KiB total static SMEM.
                uint32_t num_chunks = k >> 6;
                if (num_chunks > 0u) {
                    stage_ab_cp_async(
                        &s_mem.ab[0], a_mat, b_t_mat, row_base, col_base, k, 0u,
                        a_vecs_total, ab_vecs_total, tid, blockDim.x
                    );

                    uint32_t cur_stage = 0u;
                    for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
                        uint32_t next_chunk = chunk + 1u;
                        uint32_t next_stage = cur_stage ^ 1u;

                        if (next_chunk < num_chunks) {
                            stage_ab_cp_async(
                                &s_mem.ab[next_stage * stage_words], a_mat, b_t_mat,
                                row_base, col_base, k, next_chunk << 6,
                                a_vecs_total, ab_vecs_total, tid, blockDim.x
                            );
                            cp_async_wait_group<1>();
                        } else {
                            cp_async_wait_group<0>();
                        }
                        __syncthreads();

                        if (((chunk << 6) & CANCEL_K_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                            if (tid == 0u) {
                                uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
                                s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                            }
                            __syncthreads();
                            if (s_cancelled != 0u) {
                                cp_async_wait_group<0>();
                                __syncthreads();
                                return;
                            }
                        }

                        if (warp_id < active_warps) {
                            const int32_t* st_a = &s_mem.ab[cur_stage * stage_words];
                            const int32_t* st_b = st_a + a_stage_words;
                            for (uint32_t ks = 0u; ks < ks_step_count; ++ks) {
                                uint32_t k_w = (ks_begin + ks) << 3;
                                uint32_t a0 = (r0 < tile_h) ? static_cast<uint32_t>(st_a[r0 * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                                uint32_t a1 = (r1 < tile_h) ? static_cast<uint32_t>(st_a[r1 * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                                uint32_t a2 = (r0 < tile_h) ? static_cast<uint32_t>(st_a[r0 * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                                uint32_t a3 = (r1 < tile_h) ? static_cast<uint32_t>(st_a[r1 * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                                uint32_t b0 = (b_col < tile_w) ? static_cast<uint32_t>(st_b[b_col * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                                uint32_t b1 = (b_col < tile_w) ? static_cast<uint32_t>(st_b[b_col * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                            }
                        }
                        __syncthreads();
                        cur_stage = next_stage;
                    }
                }
            } else {
                // Safe single-stage cp.async path for skinny tiles (tile_h + tile_w > 128).
                const int32_t* st_a = &s_mem.ab[0];
                const int32_t* st_b = st_a + a_stage_words;
                for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
                    if ((k_base & CANCEL_K_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                        if (tid == 0u) {
                            uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
                            s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                        }
                        __syncthreads();
                        if (s_cancelled != 0u) {
                            return;
                        }
                    }

                    stage_ab_cp_async(
                        &s_mem.ab[0], a_mat, b_t_mat, row_base, col_base, k, k_base,
                        a_vecs_total, ab_vecs_total, tid, blockDim.x
                    );
                    cp_async_wait_group<0>();
                    __syncthreads();

                    if (warp_id < active_warps) {
                        for (uint32_t ks = 0u; ks < ks_step_count; ++ks) {
                            uint32_t k_w = (ks_begin + ks) << 3;
                            uint32_t a0 = (r0 < tile_h) ? static_cast<uint32_t>(st_a[r0 * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                            uint32_t a1 = (r1 < tile_h) ? static_cast<uint32_t>(st_a[r1 * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                            uint32_t a2 = (r0 < tile_h) ? static_cast<uint32_t>(st_a[r0 * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                            uint32_t a3 = (r1 < tile_h) ? static_cast<uint32_t>(st_a[r1 * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                            uint32_t b0 = (b_col < tile_w) ? static_cast<uint32_t>(st_b[b_col * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                            uint32_t b1 = (b_col < tile_w) ? static_cast<uint32_t>(st_b[b_col * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            // Synchronous vectorized uint4 staging path.
            const int32_t* st_a = &s_mem.ab[0];
            const int32_t* st_b = st_a + a_stage_words;
            for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
                if ((k_base & CANCEL_K_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                    if (tid == 0u) {
                        uint32_t cur_epoch = pearl::ld_global_cv_u32(cancel_epoch_ptr);
                        s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                    }
                    __syncthreads();
                    if (s_cancelled != 0u) {
                        return;
                    }
                }

                stage_ab_sync_v4(
                    &s_mem.ab[0], a_mat, b_t_mat, row_base, col_base, k, k_base,
                    a_vecs_total, ab_vecs_total, tid, blockDim.x
                );
                __syncthreads();

                if (warp_id < active_warps) {
                    for (uint32_t ks = 0u; ks < ks_step_count; ++ks) {
                        uint32_t k_w = (ks_begin + ks) << 3;
                        uint32_t a0 = (r0 < tile_h) ? static_cast<uint32_t>(st_a[r0 * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                        uint32_t a1 = (r1 < tile_h) ? static_cast<uint32_t>(st_a[r1 * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                        uint32_t a2 = (r0 < tile_h) ? static_cast<uint32_t>(st_a[r0 * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                        uint32_t a3 = (r1 < tile_h) ? static_cast<uint32_t>(st_a[r1 * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                        uint32_t b0 = (b_col < tile_w) ? static_cast<uint32_t>(st_b[b_col * K_CHUNK_WORDS + k_w + tid_in_g]) : 0u;
                        uint32_t b1 = (b_col < tile_w) ? static_cast<uint32_t>(st_b[b_col * K_CHUNK_WORDS + k_w + 4u + tid_in_g]) : 0u;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                    }
                }
                __syncthreads();
            }
        }

        if (warp_id < active_warps) {
            uint32_t split_off = my_ksplit * 256u;
            uint32_t out_c0 = sub_c + (tid_in_g << 1);
            uint32_t out_c1 = out_c0 + 1u;
            if (r0 < tile_h) {
                if (out_c0 < tile_w) s_mem.c_partial[split_off + r0 * tile_w + out_c0] = d0;
                if (out_c1 < tile_w) s_mem.c_partial[split_off + r0 * tile_w + out_c1] = d1;
            }
            if (r1 < tile_h) {
                if (out_c0 < tile_w) s_mem.c_partial[split_off + r1 * tile_w + out_c0] = d2;
                if (out_c1 < tile_w) s_mem.c_partial[split_off + r1 * tile_w + out_c1] = d3;
            }
        }
        __syncthreads();
    } else {
        // Fallback for skinny tiles requiring > 8 16x8 subtiles (e.g. 1x256, 256x1).
        for (uint32_t st = warp_id; st < num_subtiles; st += 8u) {
            uint32_t sub_m = st / n_tiles;
            uint32_t sub_n = st - sub_m * n_tiles;
            uint32_t sub_r = sub_m << 4;
            uint32_t sub_c = sub_n << 3;
            uint32_t r0 = sub_r + group_id;
            uint32_t r1 = sub_r + group_id + 8u;
            uint32_t b_col = sub_c + group_id;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

            for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t k_off = k_base + (ks << 5);
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, b0 = 0u, b1 = 0u;
                    if (r0 < tile_h) {
                        const int32_t* ap = reinterpret_cast<const int32_t*>(
                            a_mat + static_cast<uint64_t>(row_base + r0) * static_cast<uint64_t>(k) + k_off
                        );
                        a0 = static_cast<uint32_t>(ap[tid_in_g]);
                        a2 = static_cast<uint32_t>(ap[4u + tid_in_g]);
                    }
                    if (r1 < tile_h) {
                        const int32_t* ap = reinterpret_cast<const int32_t*>(
                            a_mat + static_cast<uint64_t>(row_base + r1) * static_cast<uint64_t>(k) + k_off
                        );
                        a1 = static_cast<uint32_t>(ap[tid_in_g]);
                        a3 = static_cast<uint32_t>(ap[4u + tid_in_g]);
                    }
                    if (b_col < tile_w) {
                        const int32_t* bp = reinterpret_cast<const int32_t*>(
                            b_t_mat + static_cast<uint64_t>(col_base + b_col) * static_cast<uint64_t>(k) + k_off
                        );
                        b0 = static_cast<uint32_t>(bp[tid_in_g]);
                        b1 = static_cast<uint32_t>(bp[4u + tid_in_g]);
                    }
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
            }

            uint32_t out_c0 = sub_c + (tid_in_g << 1);
            uint32_t out_c1 = out_c0 + 1u;
            if (r0 < tile_h) {
                if (out_c0 < tile_w) s_mem.c_partial[r0 * tile_w + out_c0] = d0;
                if (out_c1 < tile_w) s_mem.c_partial[r0 * tile_w + out_c1] = d1;
            }
            if (r1 < tile_h) {
                if (out_c0 < tile_w) s_mem.c_partial[r1 * tile_w + out_c0] = d2;
                if (out_c1 < tile_w) s_mem.c_partial[r1 * tile_w + out_c1] = d3;
            }
        }
        __syncthreads();
    }

    int32_t cell_acc = 0;
    uint32_t tr = 0u;
    uint32_t tc = 0u;
    if (tid < tile_cells) {
        uint32_t sum_u = 0u;
        uint32_t splits = single_subtile_per_warp ? k_splits : 1u;
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            sum_u += static_cast<uint32_t>(s_mem.c_partial[sp * 256u + tid]);
        }
        cell_acc = static_cast<int32_t>(sum_u);
        tr = tid / tile_w;
        tc = tid - tr * tile_w;
    }
    __syncthreads();

    uint64_t blk_nonce_base = nonce_base
        + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(nonce_count);

    pearl::evaluate_nonces_and_emit_hits(
        tid, tile_cells, row_base, col_base, tr, tc, cell_acc,
        s_k_job, s_root_a, s_root_b, s_target_be,
        m, n, k, rank, blk_nonce_base, nonce_count, job_gen,
        cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap,
        s_nu, s_mem.c_tile, s_cancelled
    );
}

}  // namespace mma
}  // namespace tominer

#endif  // TOMINER_CUDA_MMA_HELPERS_CUH
