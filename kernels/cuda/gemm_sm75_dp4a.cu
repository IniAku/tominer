// Clean-room universal NVIDIA Turing+ (`sm_75` PTX) INT8 DP4A NoisyGEMM + BLAKE3 Ticket Kernel.
// Uses native `dp4a.s32.s32` (non-saturating 32-bit wrapping INT8xINT8->INT32 dot4) on CUDA cores
// so all `sm_75` GPUs (including TU116/TU117 GTX 1650/1660 without Tensor Cores) execute safely
// with bit-exact parity against CPU `pow_ref.rs`.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/pearl_math.cuh"

using tominer::pearl::HitRecord;
using tominer::pearl::evaluate_nonces_and_emit_hits;
using tominer::pearl::ld_global_cv_u32;

namespace {

__device__ __forceinline__ int32_t dp4a_s8(int32_t a4, int32_t b4, int32_t acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a4), "r"(b4), "r"(acc));
    return out;
#else
    uint32_t sum = static_cast<uint32_t>(acc);
    for (uint32_t i = 0u; i < 4u; ++i) {
        int32_t va = static_cast<int8_t>(static_cast<uint32_t>(a4) >> (i * 8u));
        int32_t vb = static_cast<int8_t>(static_cast<uint32_t>(b4) >> (i * 8u));
        sum += static_cast<uint32_t>(va * vb);
    }
    return static_cast<int32_t>(sum);
#endif
}

}  // namespace

// Launch geometry:
//   blockDim = (256, 1, 1)
//   gridDim  = (n / tile_w, row_count / tile_h, grid_z)
// Uses pure static `__shared__` memory (33.6 KiB, 0 B dynamic shared memory).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_sm75_dp4a_tile(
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
    constexpr uint32_t K_CHUNK_WORDS = 16u;  // 64 bytes / 4 = 16 packed i8x4 words

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || nonce_count == 0u) {
        return;
    }

    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > row_start + row_count || row_base + tile_h > m || col_base + tile_w > n) {
        return;
    }

    __shared__ __align__(16) int32_t s_a[256 * K_CHUNK_WORDS];
    __shared__ __align__(16) int32_t s_b[256 * K_CHUNK_WORDS];
    __shared__ int32_t  s_c_tile[256];
    __shared__ int32_t  s_c_partial[128];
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

    // Two-way K-chunk split when tile_cells <= 128 so all 256 threads contribute dp4a MACs.
    bool split_k = (tile_cells <= 128u) && (blockDim.x >= tile_cells * 2u);
    uint32_t active_threads = split_k ? (tile_cells * 2u) : tile_cells;
    uint32_t cell_idx = (tid < active_threads) ? (split_k ? (tid % tile_cells) : tid) : 0u;
    uint32_t k_half = (split_k && tid >= tile_cells) ? 1u : 0u;
    uint32_t tr = cell_idx / tile_w;
    uint32_t tc = cell_idx - tr * tile_w;

    int32_t acc = 0;
    uint32_t a_words_total = tile_h * K_CHUNK_WORDS;
    uint32_t b_words_total = tile_w * K_CHUNK_WORDS;

    for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
        if ((k_base & 255u) == 0u && cancel_epoch_ptr != nullptr) {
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

        if (tid < active_threads) {
            const int32_t* a_ptr = &s_a[tr * K_CHUNK_WORDS];
            const int32_t* b_ptr = &s_b[tc * K_CHUNK_WORDS];
            if (split_k) {
                uint32_t w_start = k_half * 8u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    acc = dp4a_s8(a_ptr[w_start + w], b_ptr[w_start + w], acc);
                }
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < K_CHUNK_WORDS; ++w) {
                    acc = dp4a_s8(a_ptr[w], b_ptr[w], acc);
                }
            }
        }
        __syncthreads();
    }

    if (split_k) {
        if (tid >= tile_cells && tid < active_threads) {
            s_c_partial[tid - tile_cells] = acc;
        }
        __syncthreads();
        if (tid < tile_cells) {
            acc = static_cast<int32_t>(
                static_cast<uint32_t>(acc) + static_cast<uint32_t>(s_c_partial[tid])
            );
        }
    }

    uint64_t blk_nonce_base = nonce_base
        + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(nonce_count);

    evaluate_nonces_and_emit_hits(
        tid, tile_cells, row_base, col_base, tr, tc, acc,
        s_k_job, s_root_a, s_root_b, s_target_be,
        m, n, k, rank, blk_nonce_base, nonce_count, job_gen,
        cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap,
        s_nu, s_c_tile, s_cancelled
    );
}
