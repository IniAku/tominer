// Clean-room AMD RDNA3 (`gfx11xx`) & RDNA4 (`gfx12xx`) K-Panel Packing & Fused A-Noise
// Generator Kernels for PearlHash Strided `8x16` WMMA GEMM (`base_fill = 0`).
//
// Designed to be `#include "jobprep_wmma_pack.h"` from `kernels/hip/jobprep.hip`
// (and self-contained for standalone compilation tests).
//
// Exported symbols:
//   - `prl_hip_pack_b_rdna3_k16`:     packs dense `noise_b_t` (`N x K`) once/job into RDNA3
//                                     Wave32 `16x16` K-panels (`256 B`/panel, `n32`-major).
//   - `prl_hip_gen_pack_a_rdna3_k16`: fused per-nonce (batched via `blockIdx.z`) `A` noise
//                                     generator + `128x32` K-panel packer (`4096 B`/chunk).
//   - `prl_hip_pack_b_rdna4_k64`:     packs dense `noise_b_t` (`N x K`) once/job into RDNA4
//                                     Wave64 `16x64` quad-step K-panels (`1024 B`/panel,
//                                     `n64`-major, exact GFX12 Wave64 lane K-quarter order).
//   - `prl_hip_gen_pack_a_rdna4_k64`: fused per-nonce (batched via `blockIdx.z`) `A` noise
//                                     generator + `256x64` quad-step K-panel packer
//                                     (`16384 B`/chunk, exact GFX12 Wave64 lane order).
#ifndef TOMINER_HIP_JOBPREP_WMMA_PACK_H
#define TOMINER_HIP_JOBPREP_WMMA_PACK_H

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "common/blake3_device.h"
#include "common/pearl_math.h"

namespace tominer {
namespace pearl {

__device__ __forceinline__ uint32_t wmma_pack_diff_i8x4_u16(
    const int8_t*   __restrict__ u_row,
    const uint16_t* __restrict__ pos_arr,
    const uint16_t* __restrict__ neg_arr,
    uint32_t                     c_base
) {
    int32_t d0 = static_cast<int32_t>(u_row[pos_arr[c_base + 0u]]) - static_cast<int32_t>(u_row[neg_arr[c_base + 0u]]);
    int32_t d1 = static_cast<int32_t>(u_row[pos_arr[c_base + 1u]]) - static_cast<int32_t>(u_row[neg_arr[c_base + 1u]]);
    int32_t d2 = static_cast<int32_t>(u_row[pos_arr[c_base + 2u]]) - static_cast<int32_t>(u_row[neg_arr[c_base + 2u]]);
    int32_t d3 = static_cast<int32_t>(u_row[pos_arr[c_base + 3u]]) - static_cast<int32_t>(u_row[neg_arr[c_base + 3u]]);

    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d0)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d3))) << 24);
}

__device__ __forceinline__ uint32_t wmma_pack_diff_i8x4_packed16(
    const int8_t*   __restrict__ u_row,
    const uint16_t* __restrict__ pairs,
    uint32_t                     c_base
) {
    uint32_t p0 = pairs[c_base + 0u];
    uint32_t p1 = pairs[c_base + 1u];
    uint32_t p2 = pairs[c_base + 2u];
    uint32_t p3 = pairs[c_base + 3u];
    int32_t d0 = static_cast<int32_t>(u_row[p0 & 0xFFu]) - static_cast<int32_t>(u_row[p0 >> 8]);
    int32_t d1 = static_cast<int32_t>(u_row[p1 & 0xFFu]) - static_cast<int32_t>(u_row[p1 >> 8]);
    int32_t d2 = static_cast<int32_t>(u_row[p2 & 0xFFu]) - static_cast<int32_t>(u_row[p2 >> 8]);
    int32_t d3 = static_cast<int32_t>(u_row[p3 & 0xFFu]) - static_cast<int32_t>(u_row[p3 >> 8]);

    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d0)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d3))) << 24);
}

}  // namespace pearl
}  // namespace tominer

// =============================================================================
// 1. RDNA3 (`gfx11xx`) Wave32 K=16 Panel Packing (`B` once/job, `A` fused/nonce)
// =============================================================================

// Packs dense `noise_b_t` (`n x k` row-major `int8_t`) once per job into RDNA3 Wave32
// `16x16` K-panels grouped by `32`-column wave strips (`n32 = col >> 5`):
//
//   out_u4[(((uint64_t)n32 * (k / 16) + k16) * 2 + n_i) * 16 + col16]
//     = 16 contiguous K-bytes `noise_b_t[n32*32 + n_i*16 + col16, k16*16 .. k16*16+15]`
//
// Each Wave32 lane `l` loads `col16 = l & 15` via `global_load_b128` directly into WMMA
// operand registers (lanes `0..15` and `16..31` load identical 16-byte rows, 0 shuffle,
// 0 B-LDS). Within any `K=128` slice (`8 x K16`), all 16 loads (`8 x 2 N-tiles`) sit at
// immediate offsets `0, 256, 512, ..., 3840` (`<= 4095`), fitting in GFX11 `global_load_b128`.
//
// Buffer size: exact `n * k` bytes (0 padding).
// Constraints: `n % 32 == 0`, `k % 128 == 0`.
// Launch:      grid = (n / 32, k / 128, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_pack_b_rdna3_k16(
    const int8_t* __restrict__ noise_b_t,
    uint32_t                   n,
    uint32_t                   k,
    int8_t*       __restrict__ out_b_packed
) {
    uint32_t n32     = blockIdx.x;
    uint32_t k128    = blockIdx.y;
    uint32_t num_n32 = n >> 5;
    uint32_t num_k16 = k >> 4;
    if (n32 >= num_n32 || (k128 << 3) >= num_k16) {
        return;
    }

    // Stage 32 cols x 128 K-bytes (`4096 B`) in LDS so both global reads (128 B/row)
    // and global writes (4096 B linear) are 100% coalesced full cache-line transactions.
    __shared__ alignas(16) uint4 s_tile[32][9]; // padded stride 9 (`uint4`) avoids bank conflicts

    uint32_t tid      = threadIdx.x; // 0..255
    uint32_t rd_col32 = tid >> 3;    // 0..31
    uint32_t rd_k16   = tid & 7u;    // 0..7 (16 B step inside K=128)

    uint64_t g_col   = (static_cast<uint64_t>(n32) << 5) + rd_col32;
    uint64_t g_k_off = (static_cast<uint64_t>(k128) << 7) + (static_cast<uint64_t>(rd_k16) << 4);
    uint4 val = *reinterpret_cast<const uint4*>(
        noise_b_t + g_col * static_cast<uint64_t>(k) + g_k_off
    );
    s_tile[rd_col32][rd_k16] = val;
    __syncthreads();

    uint32_t wr_k16   = tid >> 5;   // 0..7
    uint32_t wr_col32 = tid & 31u;  // 0..31 (`n_i = wr_col32 >> 4`, `col16 = wr_col32 & 15`)
    uint4 out_v = s_tile[wr_col32][wr_k16];

    uint64_t k16_base  = (static_cast<uint64_t>(k128) << 3);
    uint64_t dst_panel = (static_cast<uint64_t>(n32) * static_cast<uint64_t>(num_k16) + k16_base) << 5;
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_b_packed);
    dst_u4[dst_panel + tid] = out_v;
}

// Fused per-nonce `A` noise generator (`base_fill = 0`, bit-exact with `prl_jobprep_expand_noise`)
// + RDNA3 `128x32` K-panel packer (`256 B` per `16x16` panel, `4096 B` per `128x32` chunk):
//
//   out_u4[((b * (search_m / 128) + m128) * (k / 32) + k32) * 256 + (ks * 128 + row_in_128)]
//     = 16 contiguous K-bytes `A_b[m128*128 + row_in_128, k32*32 + ks*16 .. +15]`
//
// Supports multi-nonce batching via `blockIdx.z` (`b in 0..batch_size-1`); for `batch_size == 1`,
// pass a single 8-word `a_keys_words` buffer with `grid.z = 1`.
//
// Buffer size: exact `batch_size * search_m * k` bytes (32 MiB/nonce for `4096 x 8192`).
// Constraints: `search_m % 128 == 0`, `k % 32 == 0`, power-of-two `rank` in `32..=1024`.
// Launch:      grid = (search_m / 16, 1, batch_size), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_pack_a_rdna3_k16(
    const uint32_t* __restrict__ a_keys_words, // [batch_size][8] LE u32 words
    uint32_t                     search_m,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     batch_size,
    int8_t*         __restrict__ out_a_packed
) {
    uint32_t m16 = blockIdx.x;
    uint32_t b   = blockIdx.z;
    if (b >= batch_size || (m16 << 4) >= search_m || rank < 32u || rank > 1024u || (rank & (rank - 1u)) != 0u || (k & 31u) != 0u) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) int8_t s_u[16][1024]; // 16 KiB: uniform basis rows for 16 rows (rank <= 1024)
    __shared__ uint16_t s_pos[256];              // 512 B: pos indices for current K=256 tile
    __shared__ uint16_t s_neg[256];              // 512 B: neg indices for current K=256 tile

    uint32_t tid = threadIdx.x; // 0..255
    const uint32_t* key_src = a_keys_words + (static_cast<uint64_t>(b) << 3);
    if (tid < 8u) {
        s_key[tid] = key_src[tid];
    }
    __syncthreads();

    // 1. Expand uniform basis `U_A` for all 16 rows in this WG (`prepend_index = 0`, `is_b = 0`).
    uint32_t hashes_per_row = rank >> 5;
    uint32_t hashes_shift   = static_cast<uint32_t>(__ffs(static_cast<int>(hashes_per_row)) - 1);
    uint32_t hashes_mask    = hashes_per_row - 1u;
    uint32_t total_u_hashes = hashes_per_row << 4; // 16 * (rank / 32)
    uint32_t row_base       = m16 << 4;
    for (uint32_t idx = tid; idx < total_u_hashes; idx += 256u) {
        uint32_t r_local = idx >> hashes_shift;
        uint32_t h       = idx & hashes_mask;
        uint32_t blk_idx = ((row_base + r_local) << hashes_shift) + h;
        uint32_t digest[8];
        tominer::pearl::get_random_hash_words(blk_idx, 0u, s_key, 0u, digest);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_u[r_local][h << 5]);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = tominer::pearl::pack_uniform_i8x4(digest[w]);
        }
    }
    __syncthreads();

    // 2. Sweep `K` in `K=256` chunks (`16` sub-panels of `16x16` = `256` threads x `uint4`).
    uint32_t rank_mask = rank - 1u;
    uint32_t num_m128  = search_m >> 7;
    uint32_t num_k32   = k >> 5;
    uint32_t m128      = m16 >> 3;
    uint32_t m_in_8    = m16 & 7u;

    uint32_t sub_k16 = tid >> 4;  // 0..15 (which 16-col K slice inside K=256)
    uint32_t r_local = tid & 15u; // 0..15 (row within 16-row strip)
    uint32_t sub_k32 = sub_k16 >> 1;
    uint32_t ks      = sub_k16 & 1u;

    uint64_t nonce_m128_base = (static_cast<uint64_t>(b) * static_cast<uint64_t>(num_m128) + m128)
                             * static_cast<uint64_t>(num_k32);
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_a_packed);
    const int8_t* u_row = s_u[r_local];

    for (uint32_t k_base = 0u; k_base < k; k_base += 256u) {
        // Generate `256` sparse permutation pairs (`32` BLAKE3 hashes, `prepend_index = 1`).
        if (tid < 32u) {
            uint32_t c_hash = (k_base >> 3) + tid;
            if ((c_hash << 3) < k) {
                uint32_t digest[8];
                tominer::pearl::get_random_hash_words(c_hash, 0u, s_key, 1u, digest);
                uint32_t loc = tid << 3;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t r = digest[j];
                    uint32_t f = r & rank_mask;
                    uint32_t s = f ^ (1u + tominer::pearl::mul_hi_u32(rank_mask, r));
                    s_pos[loc + j] = static_cast<uint16_t>(f);
                    s_neg[loc + j] = static_cast<uint16_t>(s);
                }
            }
        }
        __syncthreads();

        uint32_t k32_idx = (k_base >> 5) + sub_k32;
        if (k32_idx < num_k32) {
            uint32_t c0 = sub_k16 << 4;
            uint4 packed;
            packed.x = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 0u);
            packed.y = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 4u);
            packed.z = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 8u);
            packed.w = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 12u);

            uint64_t chunk_off = (nonce_m128_base + k32_idx) << 8; // * 256 uint4s
            uint32_t in_chunk  = (ks << 7) + (m_in_8 << 4) + r_local;
            dst_u4[chunk_off + in_chunk] = packed;
        }
        __syncthreads();
    }
}

// =============================================================================
// 2. RDNA4 (`gfx12xx`) Wave64 K=64 Quad-Step Panel Packing (`B` once/job, `A` fused/nonce)
// =============================================================================
//
// Exact AMD GFX12 Wave64 `v_wmma_i32_16x16x16_iu8` operand mapping (verified against
// AMD's official `amd_matrix_instruction_calculator -a rdna4 -w 64`):
//   For Wave64 lane `l in 0..63`:
//     row/col within 16 = l & 15
//     k_quarter within K=16 = 8 * ((l >> 4) & 1) + 4 * (l >> 5)
//       * lanes  0..15 -> k =  0..3
//       * lanes 16..31 -> k =  8..11
//       * lanes 32..47 -> k =  4..7
//       * lanes 48..63 -> k = 12..15
//
// Quad-step `K=64` packing packs 4 consecutive K=16 steps (`+0, +16, +32, +48`) into one
// `uint4` (`16 B`) per Wave64 lane (`1024 B` per `16x64` panel), so ONE `global_load_b128`
// (`B`) and ONE `ds_load_b128` (`A`) feed FOUR consecutive `v_wmma_i32_16x16x16_iu8` ops!

// Packs dense `noise_b_t` (`n x k` row-major `int8_t`) once per job into RDNA4 Wave64
// `16x64` quad-step K-panels grouped by `64`-column wave strips (`n64 = col >> 6`):
//
//   out_u4[(((uint64_t)n64 * (k / 64) + k64) * 4 + n_i) * 64 + lane]
//     = uint4{ K[+0+kq..+3], K[+16+kq..+3], K[+32+kq..+3], K[+48+kq..+3] }
//       for col = n64*64 + n_i*16 + (lane & 15), kq = 8*((lane>>4)&1) + 4*(lane>>5).
//
// Buffer size: exact `n * k` bytes (0 padding).
// Constraints: `n % 64 == 0`, `k % 64 == 0`.
// Launch:      grid = (n / 64, k / 64, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_pack_b_rdna4_k64(
    const int8_t* __restrict__ noise_b_t,
    uint32_t                   n,
    uint32_t                   k,
    int8_t*       __restrict__ out_b_packed
) {
    uint32_t n64     = blockIdx.x;
    uint32_t k64     = blockIdx.y;
    uint32_t num_n64 = n >> 6;
    uint32_t num_k64 = k >> 6;
    if (n64 >= num_n64 || k64 >= num_k64) {
        return;
    }

    // Stage 64 cols x 64 K-bytes (`4096 B`) in LDS; stride 17 dwords avoids bank conflicts.
    __shared__ uint32_t s_tile[64][17];

    uint32_t tid      = threadIdx.x; // 0..255
    uint32_t rd_col64 = tid >> 2;    // 0..63
    uint32_t rd_v4    = tid & 3u;    // 0..3 (16 B chunk inside K=64)

    uint64_t g_col   = (static_cast<uint64_t>(n64) << 6) + rd_col64;
    uint64_t g_k_off = (static_cast<uint64_t>(k64) << 6) + (static_cast<uint64_t>(rd_v4) << 4);
    uint4 v = *reinterpret_cast<const uint4*>(
        noise_b_t + g_col * static_cast<uint64_t>(k) + g_k_off
    );
    uint32_t w_base = rd_v4 << 2;
    s_tile[rd_col64][w_base + 0u] = v.x;
    s_tile[rd_col64][w_base + 1u] = v.y;
    s_tile[rd_col64][w_base + 2u] = v.z;
    s_tile[rd_col64][w_base + 3u] = v.w;
    __syncthreads();

    uint32_t n_i        = tid >> 6;  // 0..3 (16-col N-tile inside 64-col wave strip)
    uint32_t l64        = tid & 63u; // 0..63 (Wave64 lane)
    uint32_t col64      = (n_i << 4) | (l64 & 15u);
    uint32_t kw_quarter = (((l64 >> 4) & 1u) << 1) | (l64 >> 5); // 0, 2, 1, 3 (word in K16)

    uint4 packed;
    packed.x = s_tile[col64][0u  + kw_quarter];
    packed.y = s_tile[col64][4u  + kw_quarter];
    packed.z = s_tile[col64][8u  + kw_quarter];
    packed.w = s_tile[col64][12u + kw_quarter];

    uint64_t chunk_u4 = (static_cast<uint64_t>(n64) * static_cast<uint64_t>(num_k64) + k64) << 8;
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_b_packed);
    dst_u4[chunk_u4 + tid] = packed;
}

// Fused per-nonce `A` noise generator (`base_fill = 0`, bit-exact with `prl_jobprep_expand_noise`)
// + RDNA4 Wave64 `256x64` quad-step K-panel packer (`1024 B` per `16x64` panel, `16384 B` per chunk):
//
//   out_u4[((b * (search_m / 256) + m256) * (k / 64) + k64) * 1024 + (m16_in_16 * 64 + lane)]
//     = uint4{ K[+0+kq..+3], K[+16+kq..+3], K[+32+kq..+3], K[+48+kq..+3] }
//       for row = m256*256 + m16_in_16*16 + (lane & 15), kq = 8*((lane>>4)&1) + 4*(lane>>5).
//
// Supports multi-nonce batching via `blockIdx.z` (`b in 0..batch_size-1`); for `batch_size == 1`,
// pass a single 8-word `a_keys_words` buffer with `grid.z = 1`.
//
// Buffer size: exact `batch_size * search_m * k` bytes (32 MiB/nonce for `4096 x 8192`).
// Constraints: `search_m % 256 == 0`, `k % 64 == 0`, power-of-two `rank` in `32..=1024`.
// Launch:      grid = (search_m / 16, 1, batch_size), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_pack_a_rdna4_k64(
    const uint32_t* __restrict__ a_keys_words, // [batch_size][8] LE u32 words
    uint32_t                     search_m,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     batch_size,
    int8_t*         __restrict__ out_a_packed
) {
    uint32_t m16 = blockIdx.x;
    uint32_t b   = blockIdx.z;
    if (b >= batch_size || (m16 << 4) >= search_m || rank < 32u || rank > 1024u || (rank & (rank - 1u)) != 0u || (k & 63u) != 0u) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) int8_t s_u[16][1024]; // 16 KiB: uniform basis for 16 rows
    __shared__ uint16_t s_pos[256];              // 512 B: pos indices for current K=256 tile
    __shared__ uint16_t s_neg[256];              // 512 B: neg indices for current K=256 tile

    uint32_t tid = threadIdx.x; // 0..255
    const uint32_t* key_src = a_keys_words + (static_cast<uint64_t>(b) << 3);
    if (tid < 8u) {
        s_key[tid] = key_src[tid];
    }
    __syncthreads();

    // 1. Expand uniform basis `U_A` for all 16 rows in this WG (`prepend_index = 0`, `is_b = 0`).
    uint32_t hashes_per_row = rank >> 5;
    uint32_t hashes_shift   = static_cast<uint32_t>(__ffs(static_cast<int>(hashes_per_row)) - 1);
    uint32_t hashes_mask    = hashes_per_row - 1u;
    uint32_t total_u_hashes = hashes_per_row << 4;
    uint32_t row_base       = m16 << 4;
    for (uint32_t idx = tid; idx < total_u_hashes; idx += 256u) {
        uint32_t r_local = idx >> hashes_shift;
        uint32_t h       = idx & hashes_mask;
        uint32_t blk_idx = ((row_base + r_local) << hashes_shift) + h;
        uint32_t digest[8];
        tominer::pearl::get_random_hash_words(blk_idx, 0u, s_key, 0u, digest);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_u[r_local][h << 5]);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = tominer::pearl::pack_uniform_i8x4(digest[w]);
        }
    }
    __syncthreads();

    // 2. Sweep `K` in `K=256` chunks (`4` quad-step `16x64` panels = `256` threads x `uint4`).
    uint32_t rank_mask = rank - 1u;
    uint32_t num_m256  = search_m >> 8;
    uint32_t num_k64   = k >> 6;
    uint32_t m256      = m16 >> 4;
    uint32_t m16_in_16 = m16 & 15u;

    uint32_t sub_k64   = tid >> 6;  // 0..3 (which 64-col K panel inside K=256)
    uint32_t l64       = tid & 63u; // 0..63 (Wave64 lane)
    uint32_t r_local   = l64 & 15u; // 0..15 (row within 16-row strip)
    uint32_t k_quarter = (((l64 >> 4) & 1u) << 3) | ((l64 >> 5) << 2); // 0, 8, 4, 12

    uint64_t nonce_m256_base = (static_cast<uint64_t>(b) * static_cast<uint64_t>(num_m256) + m256)
                             * static_cast<uint64_t>(num_k64);
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_a_packed);
    const int8_t* u_row = s_u[r_local];

    for (uint32_t k_base = 0u; k_base < k; k_base += 256u) {
        if (tid < 32u) {
            uint32_t c_hash = (k_base >> 3) + tid;
            if ((c_hash << 3) < k) {
                uint32_t digest[8];
                tominer::pearl::get_random_hash_words(c_hash, 0u, s_key, 1u, digest);
                uint32_t loc = tid << 3;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t r = digest[j];
                    uint32_t f = r & rank_mask;
                    uint32_t s = f ^ (1u + tominer::pearl::mul_hi_u32(rank_mask, r));
                    s_pos[loc + j] = static_cast<uint16_t>(f);
                    s_neg[loc + j] = static_cast<uint16_t>(s);
                }
            }
        }
        __syncthreads();

        uint32_t k64_idx = (k_base >> 6) + sub_k64;
        if (k64_idx < num_k64) {
            uint32_t c0 = (sub_k64 << 6) + k_quarter;
            uint4 packed;
            packed.x = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 0u);
            packed.y = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 16u);
            packed.z = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 32u);
            packed.w = tominer::pearl::wmma_pack_diff_i8x4_u16(u_row, s_pos, s_neg, c0 + 48u);

            uint64_t chunk_off = (nonce_m256_base + k64_idx) << 10; // * 1024 uint4s (16 KiB)
            uint32_t in_chunk  = (m16_in_16 << 6) + l64;
            dst_u4[chunk_off + in_chunk] = packed;
        }
        __syncthreads();
    }
}

// =============================================================================
// 3. Fused Once-Per-Job `B` Noise Generator + K-Panel Packers (Zero Intermediate `noise_b_t`)
// =============================================================================

// Fused once-per-job `B` noise generator (`base_fill = 0`, bit-exact with
// `prl_jobprep_expand_noise(is_b=1)` + `prl_hip_pack_b_rdna3_k16`) writing directly into
// RDNA3 Wave32 `16x16` K-panels (`out_b_packed`, `n * k` bytes) with zero intermediate `noise_b_t`.
//
// `pairs_b` is produced once per job by `prl_hip_gen_pairs(b_key_words, is_b=1, k, rank, pairs_b)`.
// Constraints: `n % 32 == 0`, `k % 128 == 0`, power-of-two `rank` in `32..=256` (standard: `128`).
// Launch:      grid = (n / 32, 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_pack_b_rdna3_k16(
    const uint32_t* __restrict__ b_key_words,  // [8] LE u32 words (`b_noise_seed`)
    const uint16_t* __restrict__ pairs_b,      // [k] packed `pos | (neg << 8)`
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    int8_t*         __restrict__ out_b_packed
) {
    uint32_t n32     = blockIdx.x;
    uint32_t num_n32 = n >> 5;
    uint32_t num_k16 = k >> 4;
    if (n32 >= num_n32 || (n & 31u) != 0u || (k & 127u) != 0u
        || rank < 32u || rank > 256u || (rank & (rank - 1u)) != 0u) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) int8_t s_u[32][256];  // 8 KiB: uniform basis for 32 cols (`rank <= 256`)
    __shared__ uint16_t s_pairs[128];            // 256 B: sparse `(pos, neg)` pairs for K=128

    uint32_t tid = threadIdx.x; // 0..255
    if (tid < 8u) {
        s_key[tid] = b_key_words[tid];
    }
    __syncthreads();

    // 1. Expand uniform basis `U_B` for all 32 columns in this strip (`is_b = 1`, `prepend_index = 0`).
    uint32_t hashes_per_col = rank >> 5;
    uint32_t hashes_shift   = static_cast<uint32_t>(__ffs(static_cast<int>(hashes_per_col)) - 1);
    uint32_t hashes_mask    = hashes_per_col - 1u;
    uint32_t total_u_hashes = hashes_per_col << 5; // 32 * (rank / 32)
    uint32_t col_base       = n32 << 5;
    for (uint32_t idx = tid; idx < total_u_hashes; idx += 256u) {
        uint32_t c_local = idx >> hashes_shift;
        uint32_t h       = idx & hashes_mask;
        uint32_t blk_idx = ((col_base + c_local) << hashes_shift) + h;
        uint32_t digest[8];
        tominer::pearl::get_random_hash_words(blk_idx, 1u, s_key, 0u, digest);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_u[c_local][h << 5]);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = tominer::pearl::pack_uniform_i8x4(digest[w]);
        }
    }
    __syncthreads();

    // 2. Sweep `K` in `K=128` chunks (`8 x K16` x `32` cols = `256` threads x `uint4` = 4 KiB coalesced).
    uint32_t wr_k16   = tid >> 5;   // 0..7
    uint32_t wr_col32 = tid & 31u;  // 0..31 (`n_i = wr_col32 >> 4`, `col16 = wr_col32 & 15`)
    uint32_t c0       = wr_k16 << 4;
    const int8_t* u_col = s_u[wr_col32];
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_b_packed);
    uint64_t strip_base_k16 = static_cast<uint64_t>(n32) * static_cast<uint64_t>(num_k16);
    uint32_t num_k128 = k >> 7;

    for (uint32_t k128 = 0u; k128 < num_k128; ++k128) {
        if (tid < 128u) {
            s_pairs[tid] = pairs_b[(k128 << 7) + tid];
        }
        __syncthreads();

        uint4 packed;
        packed.x = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, c0 + 0u);
        packed.y = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, c0 + 4u);
        packed.z = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, c0 + 8u);
        packed.w = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, c0 + 12u);

        uint64_t dst_panel = (strip_base_k16 + (static_cast<uint64_t>(k128) << 3)) << 5;
        dst_u4[dst_panel + tid] = packed;
        __syncthreads();
    }
}

// Fused once-per-job `B` noise generator (`base_fill = 0`, bit-exact with
// `prl_jobprep_expand_noise(is_b=1)` + `prl_hip_pack_b_rdna4_k64`) writing directly into
// RDNA4 Wave64 `16x64` quad-step K-panels (`out_b_packed`, `n * k` bytes) with zero intermediate `noise_b_t`.
//
// `pairs_b` is produced once per job by `prl_hip_gen_pairs(b_key_words, is_b=1, k, rank, pairs_b)`.
// Constraints: `n % 64 == 0`, `k % 64 == 0`, power-of-two `rank` in `32..=256` (standard: `128`).
// Launch:      grid = (n / 64, 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_pack_b_rdna4_k64(
    const uint32_t* __restrict__ b_key_words,  // [8] LE u32 words (`b_noise_seed`)
    const uint16_t* __restrict__ pairs_b,      // [k] packed `pos | (neg << 8)`
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    int8_t*         __restrict__ out_b_packed
) {
    uint32_t n64     = blockIdx.x;
    uint32_t num_n64 = n >> 6;
    uint32_t num_k64 = k >> 6;
    if (n64 >= num_n64 || (n & 63u) != 0u || (k & 63u) != 0u
        || rank < 32u || rank > 256u || (rank & (rank - 1u)) != 0u) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) int8_t s_u[64][256];  // 16 KiB: uniform basis for 64 cols (`rank <= 256`)
    __shared__ uint16_t s_pairs[64];             // 128 B: sparse `(pos, neg)` pairs for K=64

    uint32_t tid = threadIdx.x; // 0..255
    if (tid < 8u) {
        s_key[tid] = b_key_words[tid];
    }
    __syncthreads();

    // 1. Expand uniform basis `U_B` for all 64 columns in this strip (`is_b = 1`, `prepend_index = 0`).
    uint32_t hashes_per_col = rank >> 5;
    uint32_t hashes_shift   = static_cast<uint32_t>(__ffs(static_cast<int>(hashes_per_col)) - 1);
    uint32_t hashes_mask    = hashes_per_col - 1u;
    uint32_t total_u_hashes = hashes_per_col << 6; // 64 * (rank / 32)
    uint32_t col_base       = n64 << 6;
    for (uint32_t idx = tid; idx < total_u_hashes; idx += 256u) {
        uint32_t c_local = idx >> hashes_shift;
        uint32_t h       = idx & hashes_mask;
        uint32_t blk_idx = ((col_base + c_local) << hashes_shift) + h;
        uint32_t digest[8];
        tominer::pearl::get_random_hash_words(blk_idx, 1u, s_key, 0u, digest);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_u[c_local][h << 5]);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dst32[w] = tominer::pearl::pack_uniform_i8x4(digest[w]);
        }
    }
    __syncthreads();

    // 2. Sweep `K` in `K=64` quad-step chunks (`4` `16x64` panels = `256` threads x `uint4` = 4 KiB coalesced).
    uint32_t n_i       = tid >> 6;  // 0..3
    uint32_t l64       = tid & 63u; // 0..63 (Wave64 lane)
    uint32_t col64     = (n_i << 4) | (l64 & 15u);
    uint32_t k_quarter = (((l64 >> 4) & 1u) << 3) | ((l64 >> 5) << 2); // 0, 8, 4, 12
    const int8_t* u_col = s_u[col64];
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_b_packed);
    uint64_t strip_base_k64 = static_cast<uint64_t>(n64) * static_cast<uint64_t>(num_k64);

    for (uint32_t k64 = 0u; k64 < num_k64; ++k64) {
        if (tid < 64u) {
            s_pairs[tid] = pairs_b[(k64 << 6) + tid];
        }
        __syncthreads();

        uint4 packed;
        packed.x = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, 0u  + k_quarter);
        packed.y = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, 16u + k_quarter);
        packed.z = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, 32u + k_quarter);
        packed.w = tominer::pearl::wmma_pack_diff_i8x4_packed16(u_col, s_pairs, 48u + k_quarter);

        uint64_t chunk_u4 = (strip_base_k64 + k64) << 8;
        dst_u4[chunk_u4 + tid] = packed;
        __syncthreads();
    }
}

#endif  // TOMINER_HIP_JOBPREP_WMMA_PACK_H
