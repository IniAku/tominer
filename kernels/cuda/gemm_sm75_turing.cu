// Clean-room NVIDIA Turing (`sm_75`) INT8 Tensor Core NoisyGEMM + BLAKE3 Ticket Kernel.
// Uses `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (non-saturating 32-bit wrap).
// Supports both stock (`-DPRL_LANE_TURING_BASE=1`) and bandwidth-frugal AZV3 (`-DPRL_LANE_AZV3=1 -DPRL_H2W64=1`)
// lanes for RTX 2060-2080 Ti and CMP 40HX/50HX at 405/810 MHz GDDR6.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/mma_helpers.cuh"
#include "common/pearl_math.cuh"

using namespace tominer::blake3;
using namespace tominer::mma;
using namespace tominer::pearl;

#if defined(PRL_LANE_AZV3)
#define PRL_SM75_MIN_BLOCKS 2
#define PRL_SM75_CANCEL_MASK 511u
#else
#define PRL_SM75_MIN_BLOCKS 2
#define PRL_SM75_CANCEL_MASK 255u
#endif

extern "C" __global__ __launch_bounds__(256, PRL_SM75_MIN_BLOCKS)
void prl_gemm_sm75_tile(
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
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    constexpr uint32_t K_CHUNK_BYTES = 64u;
    constexpr uint32_t K_CHUNK_WORDS = 16u;  // 64 B / 4 = 16 i32 words (4 x K=16 MMA steps)

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || nonce_count == 0u) {
        return;
    }

    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > row_start + row_count || row_base + tile_h > m || col_base + tile_w > n) {
        return;
    }

    // Static shared memory ~= 37.2 KiB (fits within Turing 64 KiB SMEM / 48 KiB default static limit).
    __shared__ int32_t  s_a[256 * K_CHUNK_WORDS];
    __shared__ int32_t  s_b[256 * K_CHUNK_WORDS];
    __shared__ int32_t  s_c_partial[4 * 256];
    __shared__ int32_t  s_c_tile[256];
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

    uint32_t warp_id  = tid >> 5;   // 0..7
    uint32_t lane     = tid & 31u;  // 0..31
    uint32_t group_id = lane >> 2;  // 0..7
    uint32_t tid_in_g = lane & 3u;  // 0..3

    uint32_t m_tiles = (tile_h + 7u) >> 3;
    uint32_t n_tiles = (tile_w + 7u) >> 3;
    uint32_t num_subtiles = m_tiles * n_tiles;

    // 4 K=16 MMA steps per 64 B chunk -> split across warps when num_subtiles <= 4.
    // For AZV3 h2w64 (2x64 tile), m_tiles=1, n_tiles=8 -> num_subtiles=8, 1 warp per 8x8 subtile!
    uint32_t k_splits = (num_subtiles <= 2u) ? 4u : ((num_subtiles <= 4u) ? 2u : 1u);
    uint32_t active_warps = (num_subtiles <= 8u) ? (num_subtiles * k_splits) : 8u;
    if (active_warps > 8u) {
        active_warps = 8u;
    }

    uint32_t a_words_total = tile_h * K_CHUNK_WORDS;
    uint32_t b_words_total = tile_w * K_CHUNK_WORDS;

    bool single_subtile_per_warp = (num_subtiles <= 8u);
    uint32_t my_subtile = single_subtile_per_warp ? (warp_id / k_splits) : warp_id;
    uint32_t my_ksplit  = single_subtile_per_warp ? (warp_id % k_splits) : 0u;
    uint32_t ks_step_count = 4u / k_splits;
    uint32_t ks_begin = my_ksplit * ks_step_count;

    if (single_subtile_per_warp) {
        uint32_t sub_m = my_subtile / n_tiles;
        uint32_t sub_n = my_subtile - sub_m * n_tiles;
        uint32_t sub_r = sub_m << 3;
        uint32_t sub_c = sub_n << 3;
        uint32_t a_row = sub_r + group_id;
        uint32_t b_col = sub_c + group_id;

        int32_t d0 = 0, d1 = 0;

        for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
            if ((k_base & PRL_SM75_CANCEL_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                if (tid == 0u) {
                    uint32_t cur_epoch = ld_global_cv_u32(cancel_epoch_ptr);
                    s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
                }
                __syncthreads();
                if (s_cancelled != 0u) {
                    return;
                }
            }

            for (uint32_t idx = tid; idx < a_words_total; idx += blockDim.x) {
                uint32_t r = idx >> 4;
                uint32_t w = idx & 15u;
                const int32_t* a_row_i32 = reinterpret_cast<const int32_t*>(
                    a_mat + static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(k) + k_base
                );
                s_a[idx] = a_row_i32[w];
            }
            for (uint32_t idx = tid; idx < b_words_total; idx += blockDim.x) {
                uint32_t c = idx >> 4;
                uint32_t w = idx & 15u;
                const int32_t* b_row_i32 = reinterpret_cast<const int32_t*>(
                    b_t_mat + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
                );
                s_b[idx] = b_row_i32[w];
            }
            __syncthreads();

            if (warp_id < active_warps) {
                for (uint32_t ks = 0u; ks < ks_step_count; ++ks) {
                    uint32_t k_w = (ks_begin + ks) << 2;
                    uint32_t a0 = (a_row < tile_h)
                        ? static_cast<uint32_t>(s_a[a_row * K_CHUNK_WORDS + k_w + tid_in_g])
                        : 0u;
                    uint32_t b0 = (b_col < tile_w)
                        ? static_cast<uint32_t>(s_b[b_col * K_CHUNK_WORDS + k_w + tid_in_g])
                        : 0u;
                    mma_m8n8k16_s8(d0, d1, a0, b0, d0, d1);
                }
            }
            __syncthreads();
        }

        if (warp_id < active_warps && a_row < tile_h) {
            uint32_t split_off = my_ksplit * 256u;
            uint32_t out_c0 = sub_c + (tid_in_g << 1);
            uint32_t out_c1 = out_c0 + 1u;
            if (out_c0 < tile_w) s_c_partial[split_off + a_row * tile_w + out_c0] = d0;
            if (out_c1 < tile_w) s_c_partial[split_off + a_row * tile_w + out_c1] = d1;
        }
        __syncthreads();
    } else {
        for (uint32_t st = warp_id; st < num_subtiles; st += 8u) {
            uint32_t sub_m = st / n_tiles;
            uint32_t sub_n = st - sub_m * n_tiles;
            uint32_t sub_r = sub_m << 3;
            uint32_t sub_c = sub_n << 3;
            uint32_t a_row = sub_r + group_id;
            uint32_t b_col = sub_c + group_id;
            int32_t d0 = 0, d1 = 0;

            for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    uint32_t k_off = k_base + (ks << 4);
                    uint32_t a0 = 0u, b0 = 0u;
                    if (a_row < tile_h) {
                        const int32_t* ap = reinterpret_cast<const int32_t*>(
                            a_mat + static_cast<uint64_t>(row_base + a_row) * static_cast<uint64_t>(k) + k_off
                        );
                        a0 = static_cast<uint32_t>(ap[tid_in_g]);
                    }
                    if (b_col < tile_w) {
                        const int32_t* bp = reinterpret_cast<const int32_t*>(
                            b_t_mat + static_cast<uint64_t>(col_base + b_col) * static_cast<uint64_t>(k) + k_off
                        );
                        b0 = static_cast<uint32_t>(bp[tid_in_g]);
                    }
                    mma_m8n8k16_s8(d0, d1, a0, b0, d0, d1);
                }
            }

            if (a_row < tile_h) {
                uint32_t out_c0 = sub_c + (tid_in_g << 1);
                uint32_t out_c1 = out_c0 + 1u;
                if (out_c0 < tile_w) s_c_partial[a_row * tile_w + out_c0] = d0;
                if (out_c1 < tile_w) s_c_partial[a_row * tile_w + out_c1] = d1;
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
            sum_u += static_cast<uint32_t>(s_c_partial[sp * 256u + tid]);
        }
        cell_acc = static_cast<int32_t>(sum_u);
        tr = tid / tile_w;
        tc = tid - tr * tile_w;
    }

    uint64_t blk_nonce_base = nonce_base
        + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(nonce_count);

    evaluate_nonces_and_emit_hits(
        tid, tile_cells, row_base, col_base, tr, tc, cell_acc,
        s_k_job, s_root_a, s_root_b, s_target_be,
        m, n, k, rank, blk_nonce_base, nonce_count, job_gen,
        cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap,
        s_nu, s_c_tile, s_cancelled
    );
}
