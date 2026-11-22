// Clean-room AMD RDNA2 Wave32 `v_dot4_i32_i8` NoisyGEMM + BLAKE3 Ticket Kernel.
// Compiled offline with `-mwavefrontsize64=false -DPRL_RDNA2_DOT4=1`.
// Guarantees bit-exact 32-bit wrapping INT8xINT8->INT32 accumulation (clamp=false)
// matching CPU `pow_ref.rs` across all valid geometries (m%128, n%256, k%128, rank=128)
// and tile shapes (tile_h * tile_w <= 256, e.g. 8x16, 8x32, 2x64).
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

// Launch geometry:
//   blockDim = (256, 1, 1)  (8 Wave32 wavefronts)
//   gridDim  = (n / tile_w, row_count / tile_h, grid_z)
// Coordinate convention:
//   tile_row = row_start + blockIdx.y * tile_h  (top-left matrix row, multiple of tile_h)
//   tile_col = blockIdx.x * tile_w              (top-left matrix col, multiple of tile_w)
// Nonce mapping:
//   Each block evaluates `nonce_count` nonces starting at `nonce_base + blockIdx.z * nonce_count`,
//   reusing the exact A * B_T dot product across all nonces in the loop.
extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_rdna2_dot4_slice(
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

    // Compact unified static LDS (~16.2 KiB total, 0 B dynamic LDS):
    // overlays A+B staging buffer with disjoint post-K-loop reduction and nonce-tile buffers.
    __shared__ alignas(16) union {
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

    // Two-way K-chunk split when tile_cells <= 128 so all 256 threads contribute sdot4 MACs.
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
        // Cooperative cancellation check every 256 K-steps.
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

        // Cooperatively stage A and B_T into unified LDS using 128-bit packed `uint4` loads
        // (rows are 16-byte aligned because k % 128 == 0 and K_CHUNK_BYTES == 64).
        for (uint32_t idx = tid; idx < ab_vecs_total; idx += blockDim.x) {
            if (idx < a_vecs_total) {
                uint32_t r = idx >> 2;
                uint32_t v = idx & 3u;
                const uint4* a_row_v4 = reinterpret_cast<const uint4*>(
                    a_mat + static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(k) + k_base
                );
                s_ab_v4[idx] = a_row_v4[v];
            } else {
                uint32_t b_idx = idx - a_vecs_total;
                uint32_t c = b_idx >> 2;
                uint32_t v = b_idx & 3u;
                const uint4* b_row_v4 = reinterpret_cast<const uint4*>(
                    b_t_mat + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
                );
                s_ab_v4[idx] = b_row_v4[v];
            }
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
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.x), static_cast<int32_t>(bv.x), acc);
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.y), static_cast<int32_t>(bv.y), acc);
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.z), static_cast<int32_t>(bv.z), acc);
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.w), static_cast<int32_t>(bv.w), acc);
                }
            } else {
                #pragma unroll
                for (uint32_t v = 0u; v < K_CHUNK_VECS4; ++v) {
                    uint4 av = a_ptr_v4[v];
                    uint4 bv = b_ptr_v4[v];
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.x), static_cast<int32_t>(bv.x), acc);
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.y), static_cast<int32_t>(bv.y), acc);
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.z), static_cast<int32_t>(bv.z), acc);
                    acc = prl_sdot4_nowrap(static_cast<int32_t>(av.w), static_cast<int32_t>(bv.w), acc);
                }
            }
        }
        __syncthreads();
    }

    // Merge 2-way K-split partial accumulators with exact wrapping 32-bit addition.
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

    for (uint32_t ni = 0u; ni < nonce_count; ++ni) {
        if ((ni & 15u) == 0u && cancel_epoch_ptr != nullptr) {
            if (tid == 0u) {
                uint32_t cur_epoch = __atomic_load_n(cancel_epoch_ptr, __ATOMIC_RELAXED);
                s_cancelled = (cur_epoch != expected_epoch) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancelled != 0u) {
                return;
            }
        }

        uint64_t nonce = blk_nonce_base + static_cast<uint64_t>(ni);
        if (tid == 0u) {
            compute_nonce_seed(s_k_job, nonce, m, n, k, rank, s_nu);
        }
        __syncthreads();

        if (tid < tile_cells) {
            int32_t noise = pearl_noise32(s_nu, row_base + tr, col_base + tc);
            s_mem.c_tile[tid] = static_cast<int32_t>(
                static_cast<uint32_t>(acc) + static_cast<uint32_t>(noise)
            );
        }
        __syncthreads();

        if (tid == 0u) {
            uint8_t c_tile_hash[32];
            blake3_keyed_hash_multi(
                s_k_job,
                reinterpret_cast<const uint8_t*>(s_mem.c_tile),
                tile_cells * 4u,
                c_tile_hash
            );

            uint8_t ticket_msg[112];
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                ticket_msg[i] = s_root_a[i];
                ticket_msg[32u + i] = s_root_b[i];
                ticket_msg[80u + i] = c_tile_hash[i];
            }
            store_le64(ticket_msg + 64u, nonce);
            store_le32(ticket_msg + 72u, row_base);
            store_le32(ticket_msg + 76u, col_base);

            uint8_t ticket_digest[32];
            blake3_keyed_hash_multi(
                KEY_PEARL_TICKET_DOMAIN_WORDS,
                ticket_msg,
                112u,
                ticket_digest
            );

            if (meets_target_be(ticket_digest, s_target_be)) {
                uint32_t slot = atomicAdd(hit_count_ptr, 1u);
                if (slot < hit_ring_cap) {
                    HitRecord& rec = hit_ring[slot];
                    rec.nonce = nonce;
                    rec.tile_row = row_base;
                    rec.tile_col = col_base;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        rec.ticket_digest[i] = ticket_digest[i];
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        rec.sample_words[i] = (i < tile_cells) ? s_mem.c_tile[i] : 0;
                    }
                    rec.job_gen = job_gen;
                    rec._pad = 0ull;
                }
            }
        }
        __syncthreads();
    }
}
