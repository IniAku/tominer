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
// Uses compact static `__shared__` memory (~16.2 KiB, 0 B dynamic shared memory).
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
    constexpr uint32_t K_CHUNK_VECS4 = 4u;   // 64 bytes / 16 = 4 uint4 vectors
    constexpr uint32_t MAX_AB_ROWS   = 257u; // max(tile_h + tile_w) for tile_h * tile_w <= 256

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || nonce_count == 0u) {
        return;
    }

    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > row_start + row_count || row_base + tile_h > m || col_base + tile_w > n) {
        return;
    }

    // Compact unified static SMEM (~16.2 KiB total, 0 B dynamic SMEM):
    // overlays A+B staging buffer with disjoint post-K-loop reduction and nonce-tile buffers.
    __shared__ __align__(16) union {
        int32_t ab[MAX_AB_ROWS * K_CHUNK_WORDS];
        int32_t c_partial[128];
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

    // Two-way K-chunk split when tile_cells <= 128 so all 256 threads contribute dp4a MACs.
    bool split_k = (tile_cells <= 128u) && (blockDim.x >= tile_cells * 2u);
    uint32_t active_threads = split_k ? (tile_cells * 2u) : tile_cells;
    uint32_t cell_idx = (tid < active_threads) ? (split_k ? (tid % tile_cells) : tid) : 0u;
    uint32_t k_half = (split_k && tid >= tile_cells) ? 1u : 0u;
    uint32_t tr = cell_idx / tile_w;
    uint32_t tc = cell_idx - tr * tile_w;

    int32_t acc = 0;
    uint32_t a_vecs_total = tile_h * K_CHUNK_VECS4;
    uint32_t b_vecs_total = tile_w * K_CHUNK_VECS4;
    uint32_t ab_vecs_total = a_vecs_total + b_vecs_total;
    int32_t* s_a = &s_mem.ab[0];
    int32_t* s_b = &s_mem.ab[tile_h * K_CHUNK_WORDS];
    uint4*   s_ab_v4 = reinterpret_cast<uint4*>(s_mem.ab);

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

        // Cooperatively stage A and B_T into unified SMEM using 128-bit packed `uint4` loads
        // (rows are 16-byte aligned because k % 128 == 0 and K_CHUNK_BYTES == 64).
        for (uint32_t idx = tid; idx < ab_vecs_total; idx += blockDim.x) {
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
            // Explicit field copy guarantees 128-bit `ld.global.v4.b32` + `st.shared.v4.b32`
            // under both `nvcc` and `clang++ --cuda-device-only` (avoiding 64-bit memcpy lowering).
            uint32_t x = src_v4->x;
            uint32_t y = src_v4->y;
            uint32_t z = src_v4->z;
            uint32_t w = src_v4->w;
            uint4* dst_v4 = &s_ab_v4[idx];
            dst_v4->x = x;
            dst_v4->y = y;
            dst_v4->z = z;
            dst_v4->w = w;
        }
        __syncthreads();

        if (tid < active_threads) {
            const uint4* a_ptr_v4 = reinterpret_cast<const uint4*>(&s_a[tr * K_CHUNK_WORDS]);
            const uint4* b_ptr_v4 = reinterpret_cast<const uint4*>(&s_b[tc * K_CHUNK_WORDS]);
            if (split_k) {
                uint32_t v_start = k_half * 2u;
                #pragma unroll
                for (uint32_t v = 0u; v < 2u; ++v) {
                    uint4 av = a_ptr_v4[v_start + v];
                    uint4 bv = b_ptr_v4[v_start + v];
                    acc = dp4a_s8(static_cast<int32_t>(av.x), static_cast<int32_t>(bv.x), acc);
                    acc = dp4a_s8(static_cast<int32_t>(av.y), static_cast<int32_t>(bv.y), acc);
                    acc = dp4a_s8(static_cast<int32_t>(av.z), static_cast<int32_t>(bv.z), acc);
                    acc = dp4a_s8(static_cast<int32_t>(av.w), static_cast<int32_t>(bv.w), acc);
                }
            } else {
                #pragma unroll
                for (uint32_t v = 0u; v < K_CHUNK_VECS4; ++v) {
                    uint4 av = a_ptr_v4[v];
                    uint4 bv = b_ptr_v4[v];
                    acc = dp4a_s8(static_cast<int32_t>(av.x), static_cast<int32_t>(bv.x), acc);
                    acc = dp4a_s8(static_cast<int32_t>(av.y), static_cast<int32_t>(bv.y), acc);
                    acc = dp4a_s8(static_cast<int32_t>(av.z), static_cast<int32_t>(bv.z), acc);
                    acc = dp4a_s8(static_cast<int32_t>(av.w), static_cast<int32_t>(bv.w), acc);
                }
            }
        }
        __syncthreads();
    }

    if (split_k) {
        if (tid >= tile_cells && tid < active_threads) {
            s_mem.c_partial[tid - tile_cells] = acc;
        }
        __syncthreads();
        if (tid < tile_cells) {
            acc = static_cast<int32_t>(
                static_cast<uint32_t>(acc) + static_cast<uint32_t>(s_mem.c_partial[tid])
            );
        }
        __syncthreads();
    }

    uint64_t blk_nonce_base = nonce_base
        + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(nonce_count);

    evaluate_nonces_and_emit_hits(
        tid, tile_cells, row_base, col_base, tr, tc, acc,
        s_k_job, s_root_a, s_root_b, s_target_be,
        m, n, k, rank, blk_nonce_base, nonce_count, job_gen,
        cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap,
        s_nu, s_mem.c_tile, s_cancelled
    );
}
