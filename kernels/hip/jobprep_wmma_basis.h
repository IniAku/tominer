// Clean-room AMD RDNA3 (`gfx11xx`) & RDNA4 (`gfx12xx`) Rank-128 Unsigned `[0..63]`
// Rank-Major Basis Generators for Basis-Resident Strided `8x16` WMMA GEMM (`base_fill = +63`).
//
// Designed to be `#include "jobprep_wmma_basis.h"` from `kernels/hip/jobprep.hip`
// (and self-contained for standalone compilation tests).
//
// Mathematical equivalence (per byte `p, q` from BLAKE3 digest):
//   `((p & 63) + 63) - (q & 63) == (p & 63) + ((q & 63) ^ 63)` in `[0, 126]`
//   (zero cross-byte carry/borrow across 4 packed bytes -> single `v_xad_u32` SWAR!).
//
// Exported symbols:
//   - `prl_hip_gen_basis_b_rdna3_rm`:   once-per-job RDNA3 `U_B` (`[ceil(N/32)][128][8]` u32,
//                                       `4 KiB`/wave strip, `32 MiB` at `N=262,144`).
//   - `prl_hip_seeds_pack_a_rdna3_rm`:  fused per-nonce (batched `blockIdx.z`) RDNA3 `U_A`
//                                       (`[B][ceil(M/128)][8][128][4]` u32, `16 KiB`/M-tile)
//                                       and/or `pairs_a` (`[B][K]` u16).
//   - `prl_hip_gen_basis_b_rdna4_rm`:   once-per-job RDNA4 `U_B` (`[ceil(N/64)][128][16]` u32,
//                                       `8 KiB`/wave strip, `32 MiB` at `N=262,144`).
//   - `prl_hip_seeds_pack_a_rdna4_rm`:  fused per-nonce (batched `blockIdx.z`) RDNA4 `U_A`
//                                       (`[B][ceil(M/256)][2][2][128][16]` u32, `32 KiB`/M-tile)
//                                       and/or `pairs_a` (`[B][K]` u16).
#ifndef TOMINER_HIP_JOBPREP_WMMA_BASIS_H
#define TOMINER_HIP_JOBPREP_WMMA_BASIS_H

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "common/blake3_device.h"
#include "common/pearl_math.h"

namespace tominer {
namespace pearl {

static __device__ __forceinline__ void wmma_basis_emit_pairs_a_block(
    const uint32_t s_key[8],
    uint32_t       p_idx,
    uint32_t       k,
    uint32_t       rank,
    uint16_t*      dst_pairs
) {
    uint32_t digest[8];
    get_random_hash_words(p_idx, 0u, s_key, 1u, digest);
    uint32_t rank_mask = rank - 1u;
    uint32_t c_base    = p_idx << 3;
    if (c_base + 8u <= k) {
        uint32_t packed[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t r0 = digest[p * 2u + 0u];
            uint32_t f0 = r0 & rank_mask;
            uint32_t s0 = f0 ^ (1u + mul_hi_u32(rank_mask, r0));
            uint32_t pair0 = (f0 & 0xFFu) | ((s0 & 0xFFu) << 8);

            uint32_t r1 = digest[p * 2u + 1u];
            uint32_t f1 = r1 & rank_mask;
            uint32_t s1 = f1 ^ (1u + mul_hi_u32(rank_mask, r1));
            uint32_t pair1 = (f1 & 0xFFu) | ((s1 & 0xFFu) << 8);

            packed[p] = pair0 | (pair1 << 16);
        }
        *reinterpret_cast<uint4*>(dst_pairs + c_base) =
            uint4{packed[0], packed[1], packed[2], packed[3]};
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t c = c_base + j;
            if (c < k) {
                uint32_t r = digest[j];
                uint32_t f = r & rank_mask;
                uint32_t s = f ^ (1u + mul_hi_u32(rank_mask, r));
                dst_pairs[c] = static_cast<uint16_t>((f & 0xFFu) | ((s & 0xFFu) << 8));
            }
        }
    }
}

}  // namespace pearl
}  // namespace tominer

// =============================================================================
// 1. RDNA3 (`gfx11xx`) Wave32 Rank-128 Unsigned `[0..63]` Basis Generators
// =============================================================================

// Generates RDNA3 tile-blocked rank-major unsigned `[0..63]` column basis `U_B`:
//   layout: `uint32_t out[ceil(num_cols / 32)][128 rank][8 c4]` (`4 KiB`/wave strip,
//           `32 MiB` total at `N = 262,144` — 100% resident in RX 7600's 32 MiB Infinity Cache).
// Within `[n32][rank][c4]` (`c4 = (n_i << 2) | c4_in4`, `n_i in 0..1`, `c4_in4 in 0..3`):
//   byte `j` (`0..3`) holds column `n32 * 32 + n_i * 16 + c4_in4 + 4 * j` (`0` if `>= num_cols`).
// Each WG processes 64 columns (`2` `n32` strips) = 256 BLAKE3 hashes (1 hash/thread).
//
// Buffer size: `ceil(num_cols / 32) * 4096` bytes (`rank == 128`).
// Launch:      grid = (ceil(num_cols / 64), 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_basis_b_rdna3_rm(
    const uint32_t* __restrict__ b_key_words,
    uint32_t                     num_cols,
    uint32_t                     rank,
    uint8_t*        __restrict__ out_basis_b_rm
) {
    if (rank != 128u) {
        return;
    }
    uint32_t wg_col_base = blockIdx.x << 6;
    if (wg_col_base >= num_cols) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) uint8_t s_buf[64][132]; // 64 cols x 128 ranks (+4B bank-conflict pad)

    uint32_t tid = threadIdx.x; // 0..255
    if (tid < 8u) {
        s_key[tid] = b_key_words[tid];
    }
    __syncthreads();

    uint32_t c_loc = tid >> 2; // 0..63
    uint32_t h_loc = tid & 3u; // 0..3 (rank 128 = 4 x 32-byte BLAKE3 blocks)
    uint32_t col   = wg_col_base + c_loc;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_buf[c_loc][h_loc << 5]);
    if (col < num_cols) {
        uint32_t digest[8];
        tominer::pearl::get_random_hash_words((col << 2) + h_loc, 1u, s_key, 0u, digest);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = digest[w] & 0x3F3F3F3Fu;
        }
    } else {
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = 0u;
        }
    }
    __syncthreads();

    uint32_t n32_base = blockIdx.x << 1;
    uint32_t r_loc    = tid >> 1; // 0..127 (rank)
    uint32_t n_i      = tid & 1u; // 0..1   (16-col WMMA tile inside 32-col strip)

    #pragma unroll
    for (uint32_t strip = 0u; strip < 2u; ++strip) {
        uint32_t n32 = n32_base + strip;
        if ((n32 << 5) < num_cols) {
            uint32_t cb = (strip << 5) + (n_i << 4);
            auto pack4 = [&](uint32_t c0) -> uint32_t {
                return static_cast<uint32_t>(s_buf[c0 + 0u][r_loc])
                     | (static_cast<uint32_t>(s_buf[c0 + 4u][r_loc]) << 8)
                     | (static_cast<uint32_t>(s_buf[c0 + 8u][r_loc]) << 16)
                     | (static_cast<uint32_t>(s_buf[c0 + 12u][r_loc]) << 24);
            };
            uint4 out_v = {
                pack4(cb + 0u), pack4(cb + 1u), pack4(cb + 2u), pack4(cb + 3u)
            };
            uint4* strip_dst = reinterpret_cast<uint4*>(
                out_basis_b_rm + (static_cast<uint64_t>(n32) << 12)
            );
            strip_dst[tid] = out_v;
        }
    }
}

// Fused per-nonce RDNA3 generator producing tile-blocked rank-major unsigned `[0..63]` `U_A`
// AND/OR compact `pairs_a` (`k` packed `uint16_t`: `pos | (neg << 8)`).
// Multi-nonce batching via `blockIdx.z` (`0 .. batch_size - 1`):
//   - `a_key_words`:    `[batch_size][8]`
//   - `out_basis_a_rm`: `[batch_size][ceil(search_m / 128)][8 m_i][128 rank][4 r4]` u32
//                       (`16 KiB`/M-tile; byte `j` = row `m_tile*128 + m_i*16 + r4 + 4*j`).
//   - `out_pairs_a`:    `[batch_size][k]` u16
// Either `out_basis_a_rm` or `out_pairs_a` may be nullptr to skip that output.
//
// Launch:
//   num_m_tiles  = out_basis_a_rm ? ceil(search_m / 128) : 0
//   num_pair_wgs = out_pairs_a    ? ceil(ceil(k / 8) / 256) : 0
//   grid  = (num_m_tiles + num_pair_wgs, 1, batch_size)
//   block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_seeds_pack_a_rdna3_rm(
    const uint32_t* __restrict__ a_key_words,
    uint32_t                     search_m,
    uint32_t                     k,
    uint32_t                     rank,
    uint8_t*        __restrict__ out_basis_a_rm,
    uint16_t*       __restrict__ out_pairs_a
) {
    if (rank != 128u) {
        return;
    }

    uint32_t batch_idx = blockIdx.z;
    uint32_t tid       = threadIdx.x;

    __shared__ uint32_t s_key[8];
    if (tid < 8u) {
        s_key[tid] = a_key_words[static_cast<uint64_t>(batch_idx) * 8ull + tid];
    }
    __syncthreads();

    uint32_t num_m_tiles = (out_basis_a_rm != nullptr) ? ((search_m + 127u) >> 7) : 0u;

    if (blockIdx.x < num_m_tiles) {
        __shared__ alignas(16) uint8_t s_buf[64][132]; // 64 rows x 128 ranks (+4B pad)

        uint32_t m_tile        = blockIdx.x;
        uint32_t row_tile_base = m_tile << 7;
        uint64_t tile_linear   = static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(num_m_tiles)
                               + static_cast<uint64_t>(m_tile);
        uint4* tile_dst_u4     = reinterpret_cast<uint4*>(out_basis_a_rm + (tile_linear << 14));

        uint32_t r_in_64 = tid >> 2; // 0..63
        uint32_t h_loc   = tid & 3u; // 0..3

        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t row    = row_tile_base + (half << 6) + r_in_64;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_buf[r_in_64][h_loc << 5]);
            if (row < search_m) {
                uint32_t digest[8];
                tominer::pearl::get_random_hash_words((row << 2) + h_loc, 0u, s_key, 0u, digest);
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst32[w] = digest[w] & 0x3F3F3F3Fu;
                }
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst32[w] = 0u;
                }
            }
            __syncthreads();

            // 4 m_i strips x 128 ranks = 512 uint4s (2 passes x 256 threads).
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                uint32_t idx   = (pass << 8) + tid;
                uint32_t m_loc = idx >> 7;   // 0..3
                uint32_t r_loc = idx & 127u; // 0..127
                uint32_t rb    = m_loc << 4;
                auto pack4 = [&](uint32_t r0) -> uint32_t {
                    return static_cast<uint32_t>(s_buf[r0 + 0u][r_loc])
                         | (static_cast<uint32_t>(s_buf[r0 + 4u][r_loc]) << 8)
                         | (static_cast<uint32_t>(s_buf[r0 + 8u][r_loc]) << 16)
                         | (static_cast<uint32_t>(s_buf[r0 + 12u][r_loc]) << 24);
                };
                uint4 out_v = {
                    pack4(rb + 0u), pack4(rb + 1u), pack4(rb + 2u), pack4(rb + 3u)
                };
                tile_dst_u4[(half << 9) + idx] = out_v;
            }
            __syncthreads();
        }
        return;
    }

    if (out_pairs_a == nullptr) {
        return;
    }
    uint32_t num_hashes = (k + 7u) >> 3;
    uint32_t p_wg       = blockIdx.x - num_m_tiles;
    uint32_t p_idx      = (p_wg << 8) + tid;
    if (p_idx >= num_hashes) {
        return;
    }
    uint16_t* dst_pairs = out_pairs_a + static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(k);
    tominer::pearl::wmma_basis_emit_pairs_a_block(s_key, p_idx, k, rank, dst_pairs);
}

// =============================================================================
// 2. RDNA4 (`gfx12xx`) Wave64 Rank-128 Unsigned `[0..63]` Basis Generators
// =============================================================================

// Generates RDNA4 Wave64 tile-blocked rank-major unsigned `[0..63]` column basis `U_B`:
//   layout: `uint32_t out[ceil(num_cols / 64)][128 rank][16 lane16]` (`8 KiB`/wave strip,
//           `32 MiB` total at `N = 262,144` — 100% resident in RX 9070 XT's 64 MiB Infinity Cache).
// Within `[n64][rank][lane16]` (`lane16 in 0..15`):
//   byte `n_i` (`0..3`) holds column `n64 * 64 + n_i * 16 + lane16` (`0` if `>= num_cols`).
// Each WG processes 64 columns (`1` `n64` strip) = 256 BLAKE3 hashes (1 hash/thread).
//
// Buffer size: `ceil(num_cols / 64) * 8192` bytes (`rank == 128`).
// Launch:      grid = (ceil(num_cols / 64), 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_basis_b_rdna4_rm(
    const uint32_t* __restrict__ b_key_words,
    uint32_t                     num_cols,
    uint32_t                     rank,
    uint8_t*        __restrict__ out_basis_b_rm
) {
    if (rank != 128u) {
        return;
    }
    uint32_t n64      = blockIdx.x;
    uint32_t col_base = n64 << 6;
    if (col_base >= num_cols) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) uint8_t s_buf[64][132]; // 64 cols x 128 ranks (+4B pad)

    uint32_t tid = threadIdx.x; // 0..255
    if (tid < 8u) {
        s_key[tid] = b_key_words[tid];
    }
    __syncthreads();

    uint32_t c_loc = tid >> 2; // 0..63
    uint32_t h_loc = tid & 3u; // 0..3
    uint32_t col   = col_base + c_loc;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_buf[c_loc][h_loc << 5]);
    if (col < num_cols) {
        uint32_t digest[8];
        tominer::pearl::get_random_hash_words((col << 2) + h_loc, 1u, s_key, 0u, digest);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = digest[w] & 0x3F3F3F3Fu;
        }
    } else {
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = 0u;
        }
    }
    __syncthreads();

    uint4* strip_dst = reinterpret_cast<uint4*>(
        out_basis_b_rm + (static_cast<uint64_t>(n64) << 13)
    );
    // 128 ranks x 4 uint4s (= 16 lane16 dwords) = 512 uint4s (2 passes x 256 threads).
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t idx   = (pass << 8) + tid;
        uint32_t r_loc = idx >> 2;       // 0..127
        uint32_t l0    = (idx & 3u) << 2; // 0, 4, 8, 12
        auto pack4 = [&](uint32_t l) -> uint32_t {
            return static_cast<uint32_t>(s_buf[0u  + l][r_loc])
                 | (static_cast<uint32_t>(s_buf[16u + l][r_loc]) << 8)
                 | (static_cast<uint32_t>(s_buf[32u + l][r_loc]) << 16)
                 | (static_cast<uint32_t>(s_buf[48u + l][r_loc]) << 24);
        };
        uint4 out_v = {
            pack4(l0 + 0u), pack4(l0 + 1u), pack4(l0 + 2u), pack4(l0 + 3u)
        };
        strip_dst[idx] = out_v;
    }
}

// Fused per-nonce RDNA4 Wave64 generator producing tile-blocked rank-major unsigned `[0..63]`
// `U_A` AND/OR compact `pairs_a` (`k` packed `uint16_t`: `pos | (neg << 8)`).
// Multi-nonce batching via `blockIdx.z` (`0 .. batch_size - 1`):
//   - `a_key_words`:    `[batch_size][8]`
//   - `out_basis_a_rm`: `[batch_size][ceil(search_m / 256)][2 wm][2 mq][128 rank][16 lane16]` u32
//                       (`32 KiB`/M-tile; byte `j` = row `m_tile*256 + wm*128 + (mq*4 + j)*16 + lane16`).
//   - `out_pairs_a`:    `[batch_size][k]` u16
// Either `out_basis_a_rm` or `out_pairs_a` may be nullptr to skip that output.
//
// Launch:
//   num_m_tiles  = out_basis_a_rm ? ceil(search_m / 256) : 0
//   num_pair_wgs = out_pairs_a    ? ceil(ceil(k / 8) / 256) : 0
//   grid  = (num_m_tiles + num_pair_wgs, 1, batch_size)
//   block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_seeds_pack_a_rdna4_rm(
    const uint32_t* __restrict__ a_key_words,
    uint32_t                     search_m,
    uint32_t                     k,
    uint32_t                     rank,
    uint8_t*        __restrict__ out_basis_a_rm,
    uint16_t*       __restrict__ out_pairs_a
) {
    if (rank != 128u) {
        return;
    }

    uint32_t batch_idx = blockIdx.z;
    uint32_t tid       = threadIdx.x;

    __shared__ uint32_t s_key[8];
    if (tid < 8u) {
        s_key[tid] = a_key_words[static_cast<uint64_t>(batch_idx) * 8ull + tid];
    }
    __syncthreads();

    uint32_t num_m_tiles = (out_basis_a_rm != nullptr) ? ((search_m + 255u) >> 8) : 0u;

    if (blockIdx.x < num_m_tiles) {
        __shared__ alignas(16) uint8_t s_buf[64][132]; // 64 rows x 128 ranks (+4B pad)

        uint32_t m_tile        = blockIdx.x;
        uint32_t row_tile_base = m_tile << 8;
        uint64_t tile_linear   = static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(num_m_tiles)
                               + static_cast<uint64_t>(m_tile);
        uint4* tile_dst_u4     = reinterpret_cast<uint4*>(out_basis_a_rm + (tile_linear << 15));

        uint32_t r_in_64 = tid >> 2; // 0..63
        uint32_t h_loc   = tid & 3u; // 0..3

        // 4 quarters (`q64 = (wm << 1) | mq`, 64 rows each = 4 x 16-row M-tiles).
        #pragma unroll
        for (uint32_t q64 = 0u; q64 < 4u; ++q64) {
            uint32_t row    = row_tile_base + (q64 << 6) + r_in_64;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_buf[r_in_64][h_loc << 5]);
            if (row < search_m) {
                uint32_t digest[8];
                tominer::pearl::get_random_hash_words((row << 2) + h_loc, 0u, s_key, 0u, digest);
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst32[w] = digest[w] & 0x3F3F3F3Fu;
                }
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst32[w] = 0u;
                }
            }
            __syncthreads();

            // 128 ranks x 4 uint4s (= 16 lane16 dwords) = 512 uint4s (2 passes x 256 threads).
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                uint32_t idx   = (pass << 8) + tid;
                uint32_t r_loc = idx >> 2;        // 0..127
                uint32_t l0    = (idx & 3u) << 2; // 0, 4, 8, 12
                auto pack4 = [&](uint32_t l) -> uint32_t {
                    return static_cast<uint32_t>(s_buf[0u  + l][r_loc])
                         | (static_cast<uint32_t>(s_buf[16u + l][r_loc]) << 8)
                         | (static_cast<uint32_t>(s_buf[32u + l][r_loc]) << 16)
                         | (static_cast<uint32_t>(s_buf[48u + l][r_loc]) << 24);
                };
                uint4 out_v = {
                    pack4(l0 + 0u), pack4(l0 + 1u), pack4(l0 + 2u), pack4(l0 + 3u)
                };
                tile_dst_u4[(q64 << 9) + idx] = out_v;
            }
            __syncthreads();
        }
        return;
    }

    if (out_pairs_a == nullptr) {
        return;
    }
    uint32_t num_hashes = (k + 7u) >> 3;
    uint32_t p_wg       = blockIdx.x - num_m_tiles;
    uint32_t p_idx      = (p_wg << 8) + tid;
    if (p_idx >= num_hashes) {
        return;
    }
    uint16_t* dst_pairs = out_pairs_a + static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(k);
    tominer::pearl::wmma_basis_emit_pairs_a_block(s_key, p_idx, k, rank, dst_pairs);
}

#endif  // TOMINER_HIP_JOBPREP_WMMA_BASIS_H
