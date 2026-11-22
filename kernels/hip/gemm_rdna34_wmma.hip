// Clean-room AMD RDNA3 (`gfx11xx`) / RDNA4 (`gfx12xx`) Wave32 INT8 WMMA NoisyGEMM + BLAKE3 Ticket Kernel.
// Compiled offline with `-mno-wavefrontsize64 -DPRL_RDNA_WMMA=1`.
// Guarantees bit-exact 32-bit wrapping INT8xINT8->INT32 accumulation (clamp=false)
// matching CPU `pow_ref.rs` across all valid geometries (m%128, n%256, k%128, rank=128)
// and tile shapes (tile_h * tile_w <= 256, e.g. 16x16, 8x16, 8x32, 2x64).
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
void prl_gemm_rdna34_wmma_slice(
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
    constexpr uint32_t K_CHUNK_WORDS = 16u;  // 64 bytes / 4 = 16 packed i8x4 words (4 WMMA K=16 steps)

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || nonce_count == 0u) {
        return;
    }

    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > row_start + row_count || row_base + tile_h > m || col_base + tile_w > n) {
        return;
    }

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

    uint32_t wave_id = tid >> 5;   // 0..7
    uint32_t lane    = tid & 31u;  // 0..31
    uint32_t half    = lane >> 4;  // 0 (lanes 0..15) or 1 (lanes 16..31)
    uint32_t rc      = lane & 15u; // 0..15

    uint32_t m_tiles = (tile_h + 15u) >> 4;
    uint32_t n_tiles = (tile_w + 15u) >> 4;
    uint32_t num_subtiles = m_tiles * n_tiles;

    // Split the 4 K=16 WMMA steps per 64-byte K-chunk across up to 4 waves per sub-tile.
    uint32_t k_splits = (num_subtiles <= 2u) ? 4u : ((num_subtiles <= 4u) ? 2u : 1u);
    uint32_t active_waves = (num_subtiles <= 8u) ? (num_subtiles * k_splits) : 8u;
    if (active_waves > 8u) {
        active_waves = 8u;
    }

    uint32_t a_words_total = tile_h * K_CHUNK_WORDS;
    uint32_t b_words_total = tile_w * K_CHUNK_WORDS;

    // Fast path: <= 8 total (subtile, k_split) assignments fit in 8 waves without looping over subtiles.
    bool single_subtile_per_wave = (num_subtiles <= 8u);
    uint32_t my_subtile = single_subtile_per_wave ? (wave_id / k_splits) : wave_id;
    uint32_t my_ksplit  = single_subtile_per_wave ? (wave_id % k_splits) : 0u;
    uint32_t ks_step_count = 4u / k_splits;
    uint32_t ks_begin = my_ksplit * ks_step_count;

    if (single_subtile_per_wave) {
        uint32_t sub_m = my_subtile / n_tiles;
        uint32_t sub_n = my_subtile - sub_m * n_tiles;
        uint32_t sub_r = sub_m << 4;
        uint32_t sub_c = sub_n << 4;
        uint32_t a_row = sub_r + rc;
        uint32_t b_col = sub_c + rc;

        int32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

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

            // Cooperatively stage A[row_base..row_base+tile_h, k_base..k_base+64] into LDS.
            for (uint32_t idx = tid; idx < a_words_total; idx += blockDim.x) {
                uint32_t r = idx >> 4;
                uint32_t w = idx & 15u;
                const int32_t* a_row_i32 = reinterpret_cast<const int32_t*>(
                    a_mat + static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(k) + k_base
                );
                s_a[idx] = a_row_i32[w];
            }

            // Cooperatively stage B_T[col_base..col_base+tile_w, k_base..k_base+64] into LDS.
            for (uint32_t idx = tid; idx < b_words_total; idx += blockDim.x) {
                uint32_t c = idx >> 4;
                uint32_t w = idx & 15u;
                const int32_t* b_row_i32 = reinterpret_cast<const int32_t*>(
                    b_t_mat + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
                );
                s_b[idx] = b_row_i32[w];
            }
            __syncthreads();

            if (wave_id < active_waves) {
                for (uint32_t ks = 0u; ks < ks_step_count; ++ks) {
                    uint32_t k_w = (ks_begin + ks) << 2;
#if defined(PRL_TARGET_GFX12)
                    uint32_t k_half_w = k_w + (half << 1);
                    int32x2_t a_vec = {0, 0};
                    if (a_row < tile_h) {
                        const int32_t* ap = &s_a[a_row * K_CHUNK_WORDS + k_half_w];
                        a_vec[0] = ap[0];
                        a_vec[1] = ap[1];
                    }
                    int32x2_t b_vec = {0, 0};
                    if (b_col < tile_w) {
                        const int32_t* bp = &s_b[b_col * K_CHUNK_WORDS + k_half_w];
                        b_vec[0] = bp[0];
                        b_vec[1] = bp[1];
                    }
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a_vec, true, b_vec, acc, false
                    );
#else
                    int32x4_t a_vec = {0, 0, 0, 0};
                    if (a_row < tile_h) {
                        const int32_t* ap = &s_a[a_row * K_CHUNK_WORDS + k_w];
                        a_vec[0] = ap[0];
                        a_vec[1] = ap[1];
                        a_vec[2] = ap[2];
                        a_vec[3] = ap[3];
                    }
                    int32x4_t b_vec = {0, 0, 0, 0};
                    if (b_col < tile_w) {
                        const int32_t* bp = &s_b[b_col * K_CHUNK_WORDS + k_w];
                        b_vec[0] = bp[0];
                        b_vec[1] = bp[1];
                        b_vec[2] = bp[2];
                        b_vec[3] = bp[3];
                    }
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_vec, true, b_vec, acc, false
                    );
#endif
                }
            }
            __syncthreads();
        }

        // Store wave accumulators into s_c_partial[my_ksplit * 256 + cell].
        if (wave_id < active_waves && b_col < tile_w) {
            uint32_t split_off = my_ksplit * 256u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
#if defined(PRL_TARGET_GFX12)
                uint32_t out_r = sub_r + (half << 3) + i;
#else
                uint32_t out_r = sub_r + (i << 1) + half;
#endif
                if (out_r < tile_h) {
                    s_c_partial[split_off + out_r * tile_w + b_col] = acc[i];
                }
            }
        }
        __syncthreads();
    } else {
        // Fallback path for tall/wide skinny tiles (> 8 16x16 subtiles, e.g. 256x1 or 1x256).
        for (uint32_t st = wave_id; st < num_subtiles; st += 8u) {
            uint32_t sub_m = st / n_tiles;
            uint32_t sub_n = st - sub_m * n_tiles;
            uint32_t sub_r = sub_m << 4;
            uint32_t sub_c = sub_n << 4;
            uint32_t a_row = sub_r + rc;
            uint32_t b_col = sub_c + rc;
            int32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

            for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    uint32_t k_off = k_base + (ks << 4);
#if defined(PRL_TARGET_GFX12)
                    uint32_t k_half_b = k_off + (half << 3);
                    int32x2_t a_vec = {0, 0};
                    if (a_row < tile_h) {
                        const int32_t* ap = reinterpret_cast<const int32_t*>(
                            a_mat + static_cast<uint64_t>(row_base + a_row) * static_cast<uint64_t>(k) + k_half_b
                        );
                        a_vec[0] = ap[0];
                        a_vec[1] = ap[1];
                    }
                    int32x2_t b_vec = {0, 0};
                    if (b_col < tile_w) {
                        const int32_t* bp = reinterpret_cast<const int32_t*>(
                            b_t_mat + static_cast<uint64_t>(col_base + b_col) * static_cast<uint64_t>(k) + k_half_b
                        );
                        b_vec[0] = bp[0];
                        b_vec[1] = bp[1];
                    }
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a_vec, true, b_vec, acc, false
                    );
#else
                    int32x4_t a_vec = {0, 0, 0, 0};
                    if (a_row < tile_h) {
                        const int32_t* ap = reinterpret_cast<const int32_t*>(
                            a_mat + static_cast<uint64_t>(row_base + a_row) * static_cast<uint64_t>(k) + k_off
                        );
                        a_vec[0] = ap[0];
                        a_vec[1] = ap[1];
                        a_vec[2] = ap[2];
                        a_vec[3] = ap[3];
                    }
                    int32x4_t b_vec = {0, 0, 0, 0};
                    if (b_col < tile_w) {
                        const int32_t* bp = reinterpret_cast<const int32_t*>(
                            b_t_mat + static_cast<uint64_t>(col_base + b_col) * static_cast<uint64_t>(k) + k_off
                        );
                        b_vec[0] = bp[0];
                        b_vec[1] = bp[1];
                        b_vec[2] = bp[2];
                        b_vec[3] = bp[3];
                    }
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_vec, true, b_vec, acc, false
                    );
#endif
                }
            }

            if (b_col < tile_w) {
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
#if defined(PRL_TARGET_GFX12)
                    uint32_t out_r = sub_r + (half << 3) + i;
#else
                    uint32_t out_r = sub_r + (i << 1) + half;
#endif
                    if (out_r < tile_h) {
                        s_c_partial[out_r * tile_w + b_col] = acc[i];
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reduce K-split partial accumulators with exact 32-bit unsigned wrapping addition.
    int32_t cell_acc = 0;
    uint32_t tr = 0u;
    uint32_t tc = 0u;
    if (tid < tile_cells) {
        uint32_t sum_u = 0u;
        uint32_t splits = single_subtile_per_wave ? k_splits : 1u;
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            sum_u += static_cast<uint32_t>(s_c_partial[sp * 256u + tid]);
        }
        cell_acc = static_cast<int32_t>(sum_u);
        tr = tid / tile_w;
        tc = tid - tr * tile_w;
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
            s_c_tile[tid] = static_cast<int32_t>(
                static_cast<uint32_t>(cell_acc) + static_cast<uint32_t>(noise)
            );
        }
        __syncthreads();

        if (tid == 0u) {
            uint8_t c_tile_hash[32];
            blake3_keyed_hash_multi(
                s_k_job,
                reinterpret_cast<const uint8_t*>(s_c_tile),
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
                        rec.sample_words[i] = (i < tile_cells) ? s_c_tile[i] : 0;
                    }
                    rec.job_gen = job_gen;
                    rec._pad = 0ull;
                }
            }
        }
        __syncthreads();
    }
}
