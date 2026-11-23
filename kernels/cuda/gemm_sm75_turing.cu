// Clean-room NVIDIA Turing (`sm_75`) INT8 Tensor Core NoisyGEMM + Jackpot Kernels (`P1-3`).
// Uses `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (non-saturating 32-bit wrapping).
//
// Exported kernels (both `__launch_bounds__(384, 1)` = 12 warps, <= 168 regs/thread,
// <= 60.75 KiB = 62,208 B dynamic SMEM within Turing's 64 KiB cap):
//   1. `prl_gemm_sm75_tile`:
//        Dense 128x256 macro-tile supporting `16x16` (128 tiles/CTA) and `8x16` (256 tiles/CTA)
//        via `m8n8k16` Tensor Core MMA, plus generic `dp4a_s32` fallback for other shapes.
//   2. `prl_gemm_sm75_compact_tile`:
//        Rank-128 basis-resident `U_A` (16 KiB) + `U_B` (32 KiB) + 12 KiB staging + 768 B meta
//        (= exact 60.75 KiB = 62,208 B dynamic SMEM) 128x256 Tensor Core kernel supporting
//        `16x16` and `8x16` with `m8n8k16` MMA.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/mma_helpers.cuh"
#include "common/pearl_math.cuh"

using namespace tominer::mma;
using namespace tominer::pearl;

#if defined(PRL_LANE_AZV3)
#define PRL_SM75_CANCEL_CHUNK_MASK 15u
#else
#define PRL_SM75_CANCEL_CHUNK_MASK 7u
#endif

// Exact 60.75 KiB (62,208 B) Turing dynamic SMEM map for `prl_gemm_sm75_compact_tile`:
//   [0x0000 .. 0x1000)   4 KiB  A_stage[128][32 B]
//   [0x1000 .. 0x3000)   8 KiB  B_stage[256][32 B]
//   [0x3000 .. 0x3300) 768 B    Metadata (seed_a[8], bound_le[8], schedule staging)
//   [0x3300 .. 0x7300)  16 KiB  Persistent U_A[128][128]
//   [0x7300 .. 0xF300)  32 KiB  Persistent U_B[256][128]
static constexpr uint32_t SM75_COMPACT_STAGE_A_OFF = 0x0000u;
static constexpr uint32_t SM75_COMPACT_STAGE_B_OFF = 0x1000u;
static constexpr uint32_t SM75_COMPACT_META_OFF    = 0x3000u;
static constexpr uint32_t SM75_COMPACT_UA_OFF      = 0x3300u;
static constexpr uint32_t SM75_COMPACT_UB_OFF      = 0x7300u;
static constexpr uint32_t SM75_DYNAMIC_SMEM_BYTES  = 0xF300u; // 62,208 B (60.75 KiB)

// Dense `prl_gemm_sm75_tile` dynamic SMEM layout (fits within 60.75 KiB):
//   macro A[2][128][12 u32] = 12,288 B, macro B[2][256][12 u32] = 24,576 B -> 36,864 B total.
//   epilogue jp[256][16 u32] = 16,384 B (overlays macro after K-loop).
static constexpr uint32_t SM75_K_PAD_WORDS = 12u; // 32 B + 16 B bank-pad = 48 B/row
static constexpr uint32_t SM75_DENSE_A_OFF = 0x0000u;
static constexpr uint32_t SM75_DENSE_B_OFF = 0x3000u; // 2 * 128 * 48 = 12,288 B
static constexpr uint32_t SM75_DENSE_META_OFF = 0x9000u; // 36,864 B

__device__ __forceinline__ uint32_t sm75_pack_i8x4(int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
    uint32_t lo = byte_perm_u32(static_cast<uint32_t>(d0), static_cast<uint32_t>(d1), 0x0040u);
    uint32_t hi = byte_perm_u32(static_cast<uint32_t>(d2), static_cast<uint32_t>(d3), 0x0040u);
    return byte_perm_u32(lo, hi, 0x5410u);
}

// ---------------------------------------------------------------------------
// Kernel 1: `prl_gemm_sm75_tile` (128x256 macro-tile, 384 threads, 16x16 & 8x16)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(384, 1)
void prl_gemm_sm75_tile(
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
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr uint32_t K_CHUNK_BYTES = 32u;
    constexpr uint32_t MAX_AB_ROWS   = 257u;

    uint32_t tile_cells = tile_h * tile_w;
    if (tile_cells == 0u || tile_cells > 256u || (tile_h + tile_w) > MAX_AB_ROWS || k == 0u || rank == 0u) {
        return;
    }

    uint32_t* s_seed_a   = reinterpret_cast<uint32_t*>(dyn_smem + SM75_DENSE_META_OFF);
    uint32_t* s_bound_le = reinterpret_cast<uint32_t*>(dyn_smem + SM75_DENSE_META_OFF + 32u);

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed_a[tid] = a_noise_seed_words[tid];
        s_bound_le[tid] = bound_le_words[tid];
    }
    __syncthreads();

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }
    uint32_t rank_mask = rank - 1u;

    const bool is_16x16 = (tile_h == 16u && tile_w == 16u);
    const bool is_8x16  = (tile_h == 8u  && tile_w == 16u);

    if (is_16x16 || is_8x16) {
        uint32_t macro_row_base = row_start + blockIdx.y * 128u;
        uint32_t macro_col_base = blockIdx.x * 256u;
        if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
            return;
        }

        int32_t* s_a = reinterpret_cast<int32_t*>(dyn_smem + SM75_DENSE_A_OFF); // [2][128][12]
        int32_t* s_b = reinterpret_cast<int32_t*>(dyn_smem + SM75_DENSE_B_OFF); // [2][256][12]

        uint32_t warp_id  = tid >> 5;   // 0..11 (12 warps; warps 0..7 compute 128x256, all 12 load)
        uint32_t lane     = tid & 31u;  // 0..31
        uint32_t lane16   = lane & 15u; // 0..15
        uint32_t group_id = lane >> 2;  // 0..7
        uint32_t tid_in_g = lane & 3u;  // 0..3

        // 8 compute warps: 2 warp-rows (64 rows each) x 4 warp-cols (64 cols each) = 128x256.
        // Each compute warp owns 8x8 `m8n8` MMA subtiles = 128 int32 accumulators (<= 168 regs/th).
        bool     is_compute = (warp_id < 8u);
        uint32_t warp_m     = warp_id >> 2; // 0..1
        uint32_t warp_n     = warp_id & 3u; // 0..3
        uint32_t w_r_base   = warp_m << 6;
        uint32_t w_c_base   = warp_n << 6;

        // Cooperative loader mapping: 384 threads x 2 uint4/thread = 768 uint4 =
        // 256 uint4 for A[128][32B] + 512 uint4 for B[256][32B].
        auto load_stage = [&](uint32_t stage, uint32_t k_off) {
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                uint32_t idx = tid + step * 384u; // 0..767
                if (idx < 256u) {
                    uint32_t r = idx >> 1;
                    uint32_t v = idx & 1u;
                    uint32_t g_r = macro_row_base + r;
                    uint4 val = uint4{0u, 0u, 0u, 0u};
                    if (g_r < valid_rows_end) {
                        val = *reinterpret_cast<const uint4*>(
                            noise_a + static_cast<uint64_t>(g_r) * static_cast<uint64_t>(k) + k_off + (v << 4)
                        );
                    }
                    *reinterpret_cast<uint4*>(s_a + ((stage * 128u + r) * SM75_K_PAD_WORDS) + (v << 2)) = val;
                } else {
                    uint32_t bi = idx - 256u; // 0..511
                    uint32_t c = bi >> 1;
                    uint32_t v = bi & 1u;
                    uint32_t g_c = macro_col_base + c;
                    uint4 val = uint4{0u, 0u, 0u, 0u};
                    if (g_c < n) {
                        val = *reinterpret_cast<const uint4*>(
                            noise_b_t + static_cast<uint64_t>(g_c) * static_cast<uint64_t>(k) + k_off + (v << 4)
                        );
                    }
                    *reinterpret_cast<uint4*>(s_b + ((stage * 256u + c) * SM75_K_PAD_WORDS) + (v << 2)) = val;
                }
            }
        };

        int32_t acc[8][8][2];
        #pragma unroll
        for (uint32_t sm = 0u; sm < 8u; ++sm) {
            #pragma unroll
            for (uint32_t sn = 0u; sn < 8u; ++sn) {
                acc[sm][sn][0] = 0;
                acc[sm][sn][1] = 0;
            }
        }
        uint32_t my_jp[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            my_jp[i] = 0u;
        }
        uint32_t slice_idx_mod16 = 0u;

        uint32_t num_chunks = k >> 5;
        load_stage(0u, 0u);
        __syncthreads();

        uint32_t cur_stage = 0u;
        for (uint32_t chunk = 0u; chunk < num_chunks; ++chunk) {
            if ((chunk & PRL_SM75_CANCEL_CHUNK_MASK) == 0u && cancel_epoch_ptr != nullptr) {
                uint32_t cancel_local = 0u;
                if (tid == 0u) {
                    cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
                }
                if (syncthreads_or_u32(cancel_local) != 0u) {
                    return;
                }
            }

            uint32_t next_chunk = chunk + 1u;
            uint32_t next_stage = cur_stage ^ 1u;
            if (next_chunk < num_chunks) {
                load_stage(next_stage, next_chunk << 5);
            }

            if (is_compute) {
                const int32_t* cur_a = s_a + (cur_stage * 128u * SM75_K_PAD_WORDS);
                const int32_t* cur_b = s_b + (cur_stage * 256u * SM75_K_PAD_WORDS);

                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t k_w = (ks << 2) + tid_in_g;
                    uint32_t a0[8];
                    #pragma unroll
                    for (uint32_t sm = 0u; sm < 8u; ++sm) {
                        uint32_t r = w_r_base + (sm << 3) + group_id;
                        a0[sm] = static_cast<uint32_t>(cur_a[r * SM75_K_PAD_WORDS + k_w]);
                    }
                    #pragma unroll
                    for (uint32_t sn = 0u; sn < 8u; ++sn) {
                        uint32_t c = w_c_base + (sn << 3) + group_id;
                        uint32_t b0 = static_cast<uint32_t>(cur_b[c * SM75_K_PAD_WORDS + k_w]);
                        #pragma unroll
                        for (uint32_t sm = 0u; sm < 8u; ++sm) {
                            mma_m8n8k16_s8(
                                acc[sm][sn][0], acc[sm][sn][1],
                                a0[sm], b0,
                                acc[sm][sn][0], acc[sm][sn][1]
                            );
                        }
                    }
                }

                uint32_t k_done = (chunk + 1u) << 5;
                if ((k_done & rank_mask) == 0u) {
                    if (is_16x16) {
                        #pragma unroll
                        for (uint32_t hm = 0u; hm < 4u; ++hm) {
                            uint32_t sm0 = hm << 1;
                            uint32_t sm1 = sm0 | 1u;
                            #pragma unroll
                            for (uint32_t hn = 0u; hn < 4u; ++hn) {
                                uint32_t sn0 = hn << 1;
                                uint32_t sn1 = sn0 | 1u;
                                uint32_t x = lop3_xor3(
                                    lop3_xor3(static_cast<uint32_t>(acc[sm0][sn0][0]), static_cast<uint32_t>(acc[sm0][sn0][1]), static_cast<uint32_t>(acc[sm0][sn1][0])),
                                    lop3_xor3(static_cast<uint32_t>(acc[sm0][sn1][1]), static_cast<uint32_t>(acc[sm1][sn0][0]), static_cast<uint32_t>(acc[sm1][sn0][1])),
                                    static_cast<uint32_t>(acc[sm1][sn1][0]) ^ static_cast<uint32_t>(acc[sm1][sn1][1])
                                );
                                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 16);
                                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 8);
                                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 4);
                                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
                                x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                                if (lane16 == slice_idx_mod16) {
                                    my_jp[(hm << 2) | hn] = rotl32(my_jp[(hm << 2) | hn], 13u) ^ x;
                                }
                            }
                        }
                    } else {
                        // 8x16: lanes 0..15 hold sm_sub=0 (even sm), lanes 16..31 hold sm_sub=1 (odd sm).
                        #pragma unroll
                        for (uint32_t hm = 0u; hm < 4u; ++hm) {
                            uint32_t sm0 = hm << 1;
                            uint32_t sm1 = sm0 | 1u;
                            #pragma unroll
                            for (uint32_t hn = 0u; hn < 4u; ++hn) {
                                uint32_t sn0 = hn << 1;
                                uint32_t sn1 = sn0 | 1u;
                                uint32_t x_top = lop3_xor3(
                                    static_cast<uint32_t>(acc[sm0][sn0][0]),
                                    static_cast<uint32_t>(acc[sm0][sn0][1]),
                                    static_cast<uint32_t>(acc[sm0][sn1][0]) ^ static_cast<uint32_t>(acc[sm0][sn1][1])
                                );
                                uint32_t x_bot = lop3_xor3(
                                    static_cast<uint32_t>(acc[sm1][sn0][0]),
                                    static_cast<uint32_t>(acc[sm1][sn0][1]),
                                    static_cast<uint32_t>(acc[sm1][sn1][0]) ^ static_cast<uint32_t>(acc[sm1][sn1][1])
                                );
                                x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 16);
                                x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 8);
                                x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 4);
                                x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 2);
                                x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 1);

                                x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 16);
                                x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 8);
                                x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 4);
                                x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 2);
                                x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 1);

                                uint32_t x_sel = (lane < 16u) ? x_top : x_bot;
                                if (lane16 == slice_idx_mod16) {
                                    my_jp[(hm << 2) | hn] = rotl32(my_jp[(hm << 2) | hn], 13u) ^ x_sel;
                                }
                            }
                        }
                    }
                    slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
                }
            }

            if (next_chunk < num_chunks) {
                __syncthreads();
                cur_stage = next_stage;
            }
        }

        __syncthreads();
        uint32_t* s_jp = reinterpret_cast<uint32_t*>(dyn_smem); // [256][16] = 16 KiB
        if (is_compute) {
            if (is_16x16) {
                if (lane < 16u) {
                    uint32_t w_base = warp_id << 4;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        s_jp[((w_base + t) << 4) + lane] = my_jp[t];
                    }
                }
            } else {
                uint32_t sub_r = lane >> 4;
                uint32_t w_base = (warp_id << 5) + (sub_r << 4);
                #pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) {
                    s_jp[((w_base + t) << 4) + lane16] = my_jp[t];
                }
            }
        }
        __syncthreads();

        uint32_t epilogue_tiles = is_16x16 ? 128u : 256u;
        if (tid < epilogue_tiles) {
            uint32_t ht_row_base = 0u;
            uint32_t ht_col_base = 0u;
            if (is_16x16) {
                uint32_t tw = tid >> 4;
                uint32_t hm = (tid >> 2) & 3u;
                uint32_t hn = tid & 3u;
                ht_row_base = macro_row_base + ((tw >> 2) << 6) + (hm << 4);
                ht_col_base = macro_col_base + ((tw & 3u) << 6) + (hn << 4);
            } else {
                uint32_t tw    = tid >> 5;
                uint32_t sub_r = (tid >> 4) & 1u;
                uint32_t hm    = (tid >> 2) & 3u;
                uint32_t hn    = tid & 3u;
                ht_row_base = macro_row_base + ((tw >> 2) << 6) + (hm << 4) + (sub_r << 3);
                ht_col_base = macro_col_base + ((tw & 3u) << 6) + (hn << 4);
            }
            if (ht_row_base + tile_h <= valid_rows_end && ht_col_base + tile_w <= n) {
                uint32_t jp_msg[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    jp_msg[i] = s_jp[(tid << 4) + i];
                }
                jackpot_hash_check_and_emit(
                    s_seed_a, s_bound_le, jp_msg, nonce, ht_row_base, ht_col_base, job_gen,
                    hit_ring, hit_count_ptr, hit_ring_cap
                );
            }
        }
        return;
    }

    // Generic DP4A fallback for other geometries (8x32, 16x12, 2x64, etc.).
    uint32_t row_base = row_start + blockIdx.y * tile_h;
    uint32_t col_base = blockIdx.x * tile_w;
    if (row_base + tile_h > valid_rows_end || col_base + tile_w > n) {
        return;
    }

    int32_t*  s_gen_ab = reinterpret_cast<int32_t*>(dyn_smem);
    int32_t*  s_gen_c  = s_gen_ab + (MAX_AB_ROWS * SM75_K_PAD_WORDS);
    uint32_t* s_gen_jp = reinterpret_cast<uint32_t*>(s_gen_c + 256u);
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

    for (uint32_t k_base = 0u; k_base < k; k_base += K_CHUNK_BYTES) {
        if ((k_base & 255u) == 0u && cancel_epoch_ptr != nullptr) {
            uint32_t cancel_local = 0u;
            if (tid == 0u) {
                cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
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
                *reinterpret_cast<uint4*>(s_gen_ab + r * SM75_K_PAD_WORDS + (v << 2)) = src[v];
            } else {
                uint32_t b_idx = idx - a_vecs_total;
                uint32_t c = b_idx >> 1;
                uint32_t v = b_idx & 1u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    noise_b_t + static_cast<uint64_t>(col_base + c) * static_cast<uint64_t>(k) + k_base
                );
                *reinterpret_cast<uint4*>(s_gen_ab + (tile_h + c) * SM75_K_PAD_WORDS + (v << 2)) = src[v];
            }
        }
        __syncthreads();

        if (tid < tile_cells) {
            uint4 a0 = *reinterpret_cast<const uint4*>(s_gen_ab + tr * SM75_K_PAD_WORDS + 0u);
            uint4 a1 = *reinterpret_cast<const uint4*>(s_gen_ab + tr * SM75_K_PAD_WORDS + 4u);
            uint4 b0 = *reinterpret_cast<const uint4*>(s_gen_ab + (tile_h + tc) * SM75_K_PAD_WORDS + 0u);
            uint4 b1 = *reinterpret_cast<const uint4*>(s_gen_ab + (tile_h + tc) * SM75_K_PAD_WORDS + 4u);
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

        uint32_t k_done = k_base + K_CHUNK_BYTES;
        if ((k_done & rank_mask) == 0u) {
            if (tid < tile_cells) {
                s_gen_c[tid] = acc;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t xored = 0u;
                for (uint32_t i = 0u; i < tile_cells; ++i) {
                    xored ^= static_cast<uint32_t>(s_gen_c[i]);
                }
                s_gen_jp[slice_idx_mod16] = rotl32(s_gen_jp[slice_idx_mod16], 13u) ^ xored;
            }
            slice_idx_mod16 = (slice_idx_mod16 + 1u) & 15u;
            __syncthreads();
        }
    }

    if (tid == 0u) {
        jackpot_hash_check_and_emit(
            s_seed_a, s_bound_le, s_gen_jp, nonce, row_base, col_base, job_gen,
            hit_ring, hit_count_ptr, hit_ring_cap
        );
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: `prl_gemm_sm75_compact_tile`
// Rank-128 basis-resident Turing (`sm_75`) 128x256 macro-tile kernel:
//   - 384 threads (12 warps), `__launch_bounds__(384, 1)` (<= 168 regs/thread)
//   - Exact 60.75 KiB (62,208 B) dynamic SMEM: U_A (16 KiB) + U_B (32 KiB) + staging (12 KiB) + meta (768 B)
//   - `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`, supports `16x16` and `8x16`
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(384, 1)
void prl_gemm_sm75_compact_tile(
    const int8_t*   __restrict__ u_a,
    const int8_t*   __restrict__ u_b_linear,
    const uint32_t* __restrict__ joint_schedule,
    const uint32_t* __restrict__ a_noise_seed_words,
    const uint32_t* __restrict__ bound_le_words,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     tile_h,
    uint32_t                     tile_w,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint64_t                     nonce,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    if (k == 0u || (k & 127u) != 0u) {
        return;
    }
    const bool is_16x16 = (tile_h == 16u && tile_w == 16u);
    const bool is_8x16  = (tile_h == 8u  && tile_w == 16u);
    if (!is_16x16 && !is_8x16) {
        return;
    }

    uint32_t valid_rows_end = row_start + row_count;
    if (search_m < valid_rows_end) {
        valid_rows_end = search_m;
    }
    uint32_t macro_row_base = row_start + blockIdx.y * 128u;
    uint32_t macro_col_base = blockIdx.x * 256u;
    if (macro_row_base >= valid_rows_end || macro_col_base >= n) {
        return;
    }

    int32_t*  s_stage_a  = reinterpret_cast<int32_t*>(dyn_smem + SM75_COMPACT_STAGE_A_OFF); // [128][8]
    int32_t*  s_stage_b  = reinterpret_cast<int32_t*>(dyn_smem + SM75_COMPACT_STAGE_B_OFF); // [256][8]
    uint32_t* s_seed_a   = reinterpret_cast<uint32_t*>(dyn_smem + SM75_COMPACT_META_OFF);
    uint32_t* s_bound_le = reinterpret_cast<uint32_t*>(dyn_smem + SM75_COMPACT_META_OFF + 32u);
    uint32_t* s_sched    = reinterpret_cast<uint32_t*>(dyn_smem + SM75_COMPACT_META_OFF + 64u); // 128 B
    int8_t*   s_u_a      = reinterpret_cast<int8_t*>(dyn_smem + SM75_COMPACT_UA_OFF);
    int8_t*   s_u_b      = reinterpret_cast<int8_t*>(dyn_smem + SM75_COMPACT_UB_OFF);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t lane16   = lane & 15u;
    const uint32_t group_id = lane >> 2;
    const uint32_t tid_in_g = lane & 3u;
    const bool     is_compute = (warp_id < 8u);
    const uint32_t w_r_base = (warp_id >> 2) << 6;
    const uint32_t w_c_base = (warp_id & 3u) << 6;

    if (tid < 8u) {
        s_seed_a[tid] = a_noise_seed_words[tid];
        s_bound_le[tid] = bound_le_words[tid];
    }

    // Load U_A[128][128] (16 KiB = 1024 uint4) + U_B[256][128] (32 KiB = 2048 uint4) = 3072 uint4 (8/thread) ONCE.
    #pragma unroll
    for (uint32_t step = 0u; step < 8u; ++step) {
        uint32_t idx = tid + step * 384u; // 0..3071
        if (idx < 1024u) {
            uint32_t r = idx >> 3;
            uint32_t v = idx & 7u;
            uint32_t g_r = macro_row_base + r;
            uint4 val = uint4{0u, 0u, 0u, 0u};
            if (g_r < valid_rows_end) {
                val = *reinterpret_cast<const uint4*>(
                    u_a + (static_cast<uint64_t>(g_r) << 7) + (v << 4)
                );
            }
            *reinterpret_cast<uint4*>(s_u_a + (r << 7) + (v << 4)) = val;
        } else {
            uint32_t bi = idx - 1024u; // 0..2047
            uint32_t c = bi >> 3;
            uint32_t v = bi & 7u;
            uint32_t g_c = macro_col_base + c;
            uint4 val = uint4{0u, 0u, 0u, 0u};
            if (g_c < n) {
                val = *reinterpret_cast<const uint4*>(
                    u_b_linear + (static_cast<uint64_t>(g_c) << 7) + (v << 4)
                );
            }
            *reinterpret_cast<uint4*>(s_u_b + (c << 7) + (v << 4)) = val;
        }
    }
    __syncthreads();

    int32_t acc[8][8][2];
    #pragma unroll
    for (uint32_t sm = 0u; sm < 8u; ++sm) {
        #pragma unroll
        for (uint32_t sn = 0u; sn < 8u; ++sn) {
            acc[sm][sn][0] = 0;
            acc[sm][sn][1] = 0;
        }
    }
    uint32_t my_jp[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        my_jp[i] = 0u;
    }

    uint32_t num_slices = k >> 7;
    for (uint32_t slice = 0u; slice < num_slices; ++slice) {
        if ((slice & 15u) == 0u && cancel_epoch_ptr != nullptr) {
            uint32_t cancel_local = 0u;
            if (tid == 0u) {
                cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
            }
            if (syncthreads_or_u32(cancel_local) != 0u) {
                return;
            }
        }

        const uint32_t* slice_sched = joint_schedule + (slice << 7);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (tid < 32u) {
                s_sched[tid] = slice_sched[(ks << 5) + tid];
            }
            __syncthreads();

            // All 384 threads cooperatively regenerate A_stage[128][8] + B_stage[256][8] = 3072 words (8/thread).
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                uint32_t widx = tid + step * 384u; // 0..3071
                uint32_t kw = widx & 7u;
                uint32_t e0 = s_sched[(kw << 2) + 0u];
                uint32_t e1 = s_sched[(kw << 2) + 1u];
                uint32_t e2 = s_sched[(kw << 2) + 2u];
                uint32_t e3 = s_sched[(kw << 2) + 3u];
                if (widx < 1024u) {
                    uint32_t r = widx >> 3;
                    const int8_t* row = s_u_a + (r << 7);
                    int32_t d0 = static_cast<int32_t>(row[(e0) & 0x7Fu]) - static_cast<int32_t>(row[(e0 >> 8) & 0x7Fu]);
                    int32_t d1 = static_cast<int32_t>(row[(e1) & 0x7Fu]) - static_cast<int32_t>(row[(e1 >> 8) & 0x7Fu]);
                    int32_t d2 = static_cast<int32_t>(row[(e2) & 0x7Fu]) - static_cast<int32_t>(row[(e2 >> 8) & 0x7Fu]);
                    int32_t d3 = static_cast<int32_t>(row[(e3) & 0x7Fu]) - static_cast<int32_t>(row[(e3 >> 8) & 0x7Fu]);
                    s_stage_a[(r << 3) + kw] = static_cast<int32_t>(sm75_pack_i8x4(d0, d1, d2, d3));
                } else {
                    uint32_t c = (widx - 1024u) >> 3;
                    const int8_t* row = s_u_b + (c << 7);
                    int32_t d0 = static_cast<int32_t>(row[(e0 >> 16) & 0x7Fu]) - static_cast<int32_t>(row[(e0 >> 24) & 0x7Fu]);
                    int32_t d1 = static_cast<int32_t>(row[(e1 >> 16) & 0x7Fu]) - static_cast<int32_t>(row[(e1 >> 24) & 0x7Fu]);
                    int32_t d2 = static_cast<int32_t>(row[(e2 >> 16) & 0x7Fu]) - static_cast<int32_t>(row[(e2 >> 24) & 0x7Fu]);
                    int32_t d3 = static_cast<int32_t>(row[(e3 >> 16) & 0x7Fu]) - static_cast<int32_t>(row[(e3 >> 24) & 0x7Fu]);
                    s_stage_b[(c << 3) + kw] = static_cast<int32_t>(sm75_pack_i8x4(d0, d1, d2, d3));
                }
            }
            __syncthreads();

            if (is_compute) {
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    uint32_t kw_off = (sub << 2) + tid_in_g;
                    uint32_t a0[8];
                    #pragma unroll
                    for (uint32_t sm = 0u; sm < 8u; ++sm) {
                        uint32_t r = w_r_base + (sm << 3) + group_id;
                        a0[sm] = static_cast<uint32_t>(s_stage_a[(r << 3) + kw_off]);
                    }
                    #pragma unroll
                    for (uint32_t sn = 0u; sn < 8u; ++sn) {
                        uint32_t c = w_c_base + (sn << 3) + group_id;
                        uint32_t b0 = static_cast<uint32_t>(s_stage_b[(c << 3) + kw_off]);
                        #pragma unroll
                        for (uint32_t sm = 0u; sm < 8u; ++sm) {
                            mma_m8n8k16_s8(
                                acc[sm][sn][0], acc[sm][sn][1],
                                a0[sm], b0,
                                acc[sm][sn][0], acc[sm][sn][1]
                            );
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (is_compute) {
            uint32_t slice_mod16 = slice & 15u;
            if (is_16x16) {
                #pragma unroll
                for (uint32_t hm = 0u; hm < 4u; ++hm) {
                    uint32_t sm0 = hm << 1;
                    uint32_t sm1 = sm0 | 1u;
                    #pragma unroll
                    for (uint32_t hn = 0u; hn < 4u; ++hn) {
                        uint32_t sn0 = hn << 1;
                        uint32_t sn1 = sn0 | 1u;
                        uint32_t x = lop3_xor3(
                            lop3_xor3(static_cast<uint32_t>(acc[sm0][sn0][0]), static_cast<uint32_t>(acc[sm0][sn0][1]), static_cast<uint32_t>(acc[sm0][sn1][0])),
                            lop3_xor3(static_cast<uint32_t>(acc[sm0][sn1][1]), static_cast<uint32_t>(acc[sm1][sn0][0]), static_cast<uint32_t>(acc[sm1][sn0][1])),
                            static_cast<uint32_t>(acc[sm1][sn1][0]) ^ static_cast<uint32_t>(acc[sm1][sn1][1])
                        );
                        x ^= shfl_xor_u32(0xFFFFFFFFu, x, 16);
                        x ^= shfl_xor_u32(0xFFFFFFFFu, x, 8);
                        x ^= shfl_xor_u32(0xFFFFFFFFu, x, 4);
                        x ^= shfl_xor_u32(0xFFFFFFFFu, x, 2);
                        x ^= shfl_xor_u32(0xFFFFFFFFu, x, 1);
                        if (lane16 == slice_mod16) {
                            my_jp[(hm << 2) | hn] = rotl32(my_jp[(hm << 2) | hn], 13u) ^ x;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t hm = 0u; hm < 4u; ++hm) {
                    uint32_t sm0 = hm << 1;
                    uint32_t sm1 = sm0 | 1u;
                    #pragma unroll
                    for (uint32_t hn = 0u; hn < 4u; ++hn) {
                        uint32_t sn0 = hn << 1;
                        uint32_t sn1 = sn0 | 1u;
                        uint32_t x_top = lop3_xor3(
                            static_cast<uint32_t>(acc[sm0][sn0][0]),
                            static_cast<uint32_t>(acc[sm0][sn0][1]),
                            static_cast<uint32_t>(acc[sm0][sn1][0]) ^ static_cast<uint32_t>(acc[sm0][sn1][1])
                        );
                        uint32_t x_bot = lop3_xor3(
                            static_cast<uint32_t>(acc[sm1][sn0][0]),
                            static_cast<uint32_t>(acc[sm1][sn0][1]),
                            static_cast<uint32_t>(acc[sm1][sn1][0]) ^ static_cast<uint32_t>(acc[sm1][sn1][1])
                        );
                        x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 16);
                        x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 8);
                        x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 4);
                        x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 2);
                        x_top ^= shfl_xor_u32(0xFFFFFFFFu, x_top, 1);

                        x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 16);
                        x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 8);
                        x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 4);
                        x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 2);
                        x_bot ^= shfl_xor_u32(0xFFFFFFFFu, x_bot, 1);

                        uint32_t x_sel = (lane < 16u) ? x_top : x_bot;
                        if (lane16 == slice_mod16) {
                            my_jp[(hm << 2) | hn] = rotl32(my_jp[(hm << 2) | hn], 13u) ^ x_sel;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    // Reuse [SM75_COMPACT_UA_OFF .. +16 KiB) for epilogue jp[256][16] (keeps s_seed_a/s_bound_le intact).
    uint32_t* s_jp = reinterpret_cast<uint32_t*>(dyn_smem + SM75_COMPACT_UA_OFF);
    if (is_compute) {
        if (is_16x16) {
            if (lane < 16u) {
                uint32_t w_base = warp_id << 4;
                #pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) {
                    s_jp[((w_base + t) << 4) + lane] = my_jp[t];
                }
            }
        } else {
            uint32_t sub_r = lane >> 4;
            uint32_t w_base = (warp_id << 5) + (sub_r << 4);
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                s_jp[((w_base + t) << 4) + lane16] = my_jp[t];
            }
        }
    }
    __syncthreads();

    uint32_t epilogue_tiles = is_16x16 ? 128u : 256u;
    if (tid < epilogue_tiles) {
        uint32_t ht_row_base = 0u;
        uint32_t ht_col_base = 0u;
        if (is_16x16) {
            uint32_t tw = tid >> 4;
            uint32_t hm = (tid >> 2) & 3u;
            uint32_t hn = tid & 3u;
            ht_row_base = macro_row_base + ((tw >> 2) << 6) + (hm << 4);
            ht_col_base = macro_col_base + ((tw & 3u) << 6) + (hn << 4);
        } else {
            uint32_t tw    = tid >> 5;
            uint32_t sub_r = (tid >> 4) & 1u;
            uint32_t hm    = (tid >> 2) & 3u;
            uint32_t hn    = tid & 3u;
            ht_row_base = macro_row_base + ((tw >> 2) << 6) + (hm << 4) + (sub_r << 3);
            ht_col_base = macro_col_base + ((tw & 3u) << 6) + (hn << 4);
        }
        if (ht_row_base + tile_h <= valid_rows_end && ht_col_base + tile_w <= n) {
            uint32_t jp_msg[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                jp_msg[i] = s_jp[(tid << 4) + i];
            }
            jackpot_hash_check_and_emit(
                s_seed_a, s_bound_le, jp_msg, nonce, ht_row_base, ht_col_base, job_gen,
                hit_ring, hit_count_ptr, hit_ring_cap
            );
        }
    }
}
