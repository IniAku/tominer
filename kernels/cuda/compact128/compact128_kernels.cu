// Clean-room `compact128` Rank-128 Basis-Resident CUDA Suite (`P0-1`).
// Targets `sm_86`, `sm_89`, `sm_120`, and `compute_80` PTX with exact bit-for-bit parity
// against `crates/tominer-pearl/src/pow_ref.rs`.
//
// High-throughput transposed `[rank][row/col]` basis architecture:
//   - `U_A` and `U_B` are stored transposed and biased `+32` in `[0, 63]` with 4-quadrant
//     word swizzle (`w ^ ((rank & 3) << 3)`).
//   - Cooperative k32 regeneration uses quarter-warp vectorized `LDS.32` (32 loads/warp,
//     down from 128 scalar `LDS.S8`), 3-op SWAR `int8x4` subtraction, warp-shuffle + 3-op
//     `PRMT` transpose, and 0-bank-conflict `STS.128` (`4` vector stores/warp).
//   - Hot `prl_compact_gemm_jackpot` uses 2-half `af[4][2]` + compact SMEM offsets so live
//     registers stay strictly within `<= 255` with zero `ptxas` local spills.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/mma_helpers.cuh"
#include "common/pearl_math.cuh"
#include "compact128/compact128_common.cuh"

using namespace tominer::blake3;
using namespace tominer::compact128;
using namespace tominer::mma;
using namespace tominer::pearl;

__constant__ uint32_t c_compact_blake3_iv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

__device__ __forceinline__ uint32_t warp_shfl_u32(uint32_t val, uint32_t src_lane) {
    uint32_t out;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;"
                 : "=r"(out)
                 : "r"(val), "r"(src_lane));
    return out;
}

__device__ __forceinline__ void blake3_keyed_64b_const_iv(
    const uint32_t key_words[8],
    uint32_t m0,  uint32_t m1,  uint32_t m2,  uint32_t m3,
    uint32_t m4,  uint32_t m5,  uint32_t m6,  uint32_t m7,
    uint32_t m8,  uint32_t m9,  uint32_t m10, uint32_t m11,
    uint32_t m12, uint32_t m13, uint32_t m14, uint32_t m15,
    uint32_t out_words[8]
) {
    uint32_t s[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s[i] = key_words[i];
    }
    s[8]  = c_compact_blake3_iv[0];
    s[9]  = c_compact_blake3_iv[1];
    s[10] = c_compact_blake3_iv[2];
    s[11] = c_compact_blake3_iv[3];
    s[12] = 0u;
    s[13] = 0u;
    s[14] = 64u;
    s[15] = FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT;

    uint32_t m[16] = {
        m0, m1, m2, m3, m4, m5, m6, m7,
        m8, m9, m10, m11, m12, m13, m14, m15
    };

    round_fn(s, m); permute_msg(m);
    round_fn(s, m); permute_msg(m);
    round_fn(s, m); permute_msg(m);
    round_fn(s, m); permute_msg(m);
    round_fn(s, m); permute_msg(m);
    round_fn(s, m); permute_msg(m);
    round_fn(s, m);

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_words[i] = s[i] ^ s[i + 8u];
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: `prl_compact_basis_b`
// Computes U_B biased +32 in [0, 63] once/job (`grid=(N/384, 1, 1)`, `block=256`).
// Stores each 384-col chunk transposed as `uint32_t[128 rank][96 col_word]` with
// `permute_b_col_16` + 4-quadrant word swizzle `swizzle_t_word(rank, col_w)`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void prl_compact_basis_b(
    const uint32_t* __restrict__ b_noise_seed_words,
    uint32_t                     n,
    int8_t*         __restrict__ out_u_b
) {
    uint32_t n_chunk = blockIdx.x;
    uint32_t col_chunk_base = n_chunk * CTA_N;
    if (col_chunk_base >= n) {
        return;
    }

    __shared__ uint32_t s_seed[8];
    __shared__ uint32_t s_tmp[128][33];

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed[tid] = b_noise_seed_words[tid];
    }
    __syncthreads();

    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_u_b)
        + static_cast<uint64_t>(n_chunk) * static_cast<uint64_t>(RANK * 96u);

    for (uint32_t sub = 0u; sub < 3u; ++sub) {
        // 128 cols x 4 hashes = 512 hashes (2 hashes/thread).
        #pragma unroll
        for (uint32_t iter = 0u; iter < 2u; ++iter) {
            uint32_t idx = tid + iter * 256u;
            uint32_t c_in_128 = idx >> 2; // 0..127
            uint32_t h = idx & 3u;        // 0..3
            uint32_t global_col = col_chunk_base + sub * 128u + c_in_128;
            uint32_t p_in_128 = permute_b_col_16(c_in_128);
            if (global_col < n) {
                uint32_t digest[8];
                get_random_hash_words((global_col << 2) + h, 1u, s_seed, 0u, digest);
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    s_tmp[p_in_128][(h << 3) + w] = unpack_uniform_u8x4_biased32(digest[w]);
                }
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    s_tmp[p_in_128][(h << 3) + w] = 0x20202020u; // 0 biased by +32
                }
            }
        }
        __syncthreads();

        // Transpose `[128 p_in_128][32 rank_word]` -> `[128 rank][32 col_word_swiz]`.
        // 4096 uint32 words / 256 threads = 16 words/thread.
        #pragma unroll
        for (uint32_t step = 0u; step < 16u; ++step) {
            uint32_t idx = tid + step * 256u;
            uint32_t rank = idx >> 5;       // 0..127
            uint32_t w_swiz = idx & 31u;    // 0..31
            uint32_t col_w = swizzle_t_word(rank, w_swiz);
            uint32_t c0 = col_w << 2;
            uint32_t rw = rank >> 2;
            uint32_t rb = rank & 3u;
            uint32_t sel01 = 0x0040u + rb * 0x0011u;
            uint32_t v0 = s_tmp[c0 + 0u][rw];
            uint32_t v1 = s_tmp[c0 + 1u][rw];
            uint32_t v2 = s_tmp[c0 + 2u][rw];
            uint32_t v3 = s_tmp[c0 + 3u][rw];
            out_u32[(sub << 12) + (rank << 5) + w_swiz] = pack_byte_q_x4_prmt(v0, v1, v2, v3, sel01);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: `prl_compact_pairs_b`
// Generates (p_B(l), q_B(l)) packed into uint16_t (`p_B | (q_B << 8)`) for l in [0, K).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void prl_compact_pairs_b(
    const uint32_t* __restrict__ b_noise_seed_words,
    uint32_t                     k,
    uint16_t*       __restrict__ out_pairs_b
) {
    __shared__ uint32_t s_seed[8];
    if (threadIdx.x < 8u) {
        s_seed[threadIdx.x] = b_noise_seed_words[threadIdx.x];
    }
    __syncthreads();

    uint32_t hash_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_hashes = (k + 7u) >> 3;
    if (hash_idx >= num_hashes) {
        return;
    }

    uint32_t digest[8];
    get_random_hash_words(hash_idx, 1u, s_seed, 1u, digest);

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t c = (hash_idx << 3) + j;
        if (c < k) {
            uint32_t rand_u32 = digest[j];
            uint32_t p = rand_u32 & 127u;
            uint32_t q = p ^ (1u + mul_hi_u32(127u, rand_u32));
            out_pairs_b[c] = static_cast<uint16_t>(p | (q << 8));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: `prl_compact_schedule_b`
// One threadblock per r=128 slice (`grid=(K/128, 1, 1)`, `block=128`).
// 4-color greedy partitioning into 32 4-term quarter-warp quads minimizing `(p_B & 3)` and
// `(q_B & 3)` quadrant bank collisions inside `s_u_b_T`.
// Output entry format: `(orig_local_idx << 16) | pair_b_u16`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2)
void prl_compact_schedule_b(
    const uint16_t* __restrict__ pairs_b,
    uint32_t                     k,
    uint32_t*       __restrict__ out_schedule_b
) {
    uint32_t slice = blockIdx.x;
    uint32_t slice_base = slice << 7;
    if (slice_base + 128u > k) {
        return;
    }

    __shared__ uint16_t s_pairs[128];
    __shared__ uint32_t s_out[128];

    uint32_t tid = threadIdx.x;
    s_pairs[tid] = pairs_b[slice_base + tid];
    __syncthreads();

    if (tid == 0u) {
        uint8_t used_p[16];
        uint8_t used_q[16];
        uint8_t cnt[16];
        #pragma unroll
        for (uint32_t g = 0u; g < 16u; ++g) {
            used_p[g] = 0u;
            used_q[g] = 0u;
            cnt[g] = 0u;
        }

        // 8-color greedy partitioning into 16 8-term simultaneous-step buckets (`4 stages x 4 steps`):
        // bucket `g in 0..15` (`stage = g >> 2`, `step = g & 3`), `slot in 0..7` (`k_group`) maps
        // bijectively onto `((g >> 2) << 5) | (slot << 2) | (g & 3)` so all 8 concurrent `k_group`s
        // executing `LDS.32` on `U_B_T` hit 8 disjoint 4-bank strips (`0..31`) with ~0 conflicts.
        for (uint32_t t = 0u; t < 128u; ++t) {
            uint16_t pair = s_pairs[t];
            uint8_t mp = static_cast<uint8_t>(1u << (pair & 7u));
            uint8_t mq = static_cast<uint8_t>(1u << ((pair >> 8) & 7u));

            uint32_t best_g = 0u;
            uint32_t best_score = 0xFFFFu;
            for (uint32_t g = 0u; g < 16u; ++g) {
                if (cnt[g] < 8u) {
                    uint32_t coll = ((used_p[g] & mp) ? 1u : 0u)
                                  + ((used_q[g] & mq) ? 1u : 0u);
                    uint32_t score = (coll << 4) | static_cast<uint32_t>(cnt[g]);
                    if (score < best_score) {
                        best_score = score;
                        best_g = g;
                        if (score == 0u) {
                            break;
                        }
                    }
                }
            }
            uint32_t slot = static_cast<uint32_t>(cnt[best_g]);
            cnt[best_g] = static_cast<uint8_t>(slot + 1u);
            used_p[best_g] |= mp;
            used_q[best_g] |= mq;
            uint32_t out_idx = ((best_g >> 2) << 5) | (slot << 2) | (best_g & 3u);
            s_out[out_idx] = (t << 16) | static_cast<uint32_t>(pair);
        }
    }
    __syncthreads();

    out_schedule_b[slice_base + tid] = s_out[tid];
}

// ---------------------------------------------------------------------------
// Kernel 4: `prl_compact_basis_a`
// Computes U_A biased +32 in [0, 63] per nonce batch B (`grid=(M_search/128, B, 1)`, `block=256`).
// Stores each 128-row block transposed as `uint32_t[128 rank][32 row_word_swiz]`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void prl_compact_basis_a(
    const uint32_t* __restrict__ a_noise_seeds_words,
    uint32_t                     search_m,
    uint32_t                     batch_size,
    int8_t*         __restrict__ out_u_a
) {
    uint32_t m_blk = blockIdx.x;
    uint32_t nonce_idx = blockIdx.y;
    uint32_t row_base = m_blk * CTA_M;
    if (nonce_idx >= batch_size || row_base >= search_m) {
        return;
    }

    __shared__ uint32_t s_seed[8];
    __shared__ uint32_t s_tmp[128][33];

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed[tid] = a_noise_seeds_words[(nonce_idx << 3) + tid];
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t iter = 0u; iter < 2u; ++iter) {
        uint32_t idx = tid + iter * 256u;
        uint32_t r_local = idx >> 2;
        uint32_t h = idx & 3u;
        uint32_t global_row = row_base + r_local;
        if (global_row < search_m) {
            uint32_t digest[8];
            get_random_hash_words((global_row << 2) + h, 0u, s_seed, 0u, digest);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s_tmp[r_local][(h << 3) + w] = unpack_uniform_u8x4_biased32(digest[w]);
            }
        } else {
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s_tmp[r_local][(h << 3) + w] = 0x20202020u;
            }
        }
    }
    __syncthreads();

    uint32_t m_blks = search_m >> 7;
    uint64_t blk_linear = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(m_blks)
        + static_cast<uint64_t>(m_blk);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_u_a) + (blk_linear << 12);

    #pragma unroll
    for (uint32_t step = 0u; step < 16u; ++step) {
        uint32_t idx = tid + step * 256u;
        uint32_t rank = idx >> 5;
        uint32_t w_swiz = idx & 31u;
        uint32_t row_w = swizzle_t_word(rank, w_swiz);
        uint32_t r0 = row_w << 2;
        uint32_t rw = rank >> 2;
        uint32_t rb = rank & 3u;
        uint32_t sel01 = 0x0040u + rb * 0x0011u;
        uint32_t v0 = s_tmp[r0 + 0u][rw];
        uint32_t v1 = s_tmp[r0 + 1u][rw];
        uint32_t v2 = s_tmp[r0 + 2u][rw];
        uint32_t v3 = s_tmp[r0 + 3u][rw];
        out_u32[idx] = pack_byte_q_x4_prmt(v0, v1, v2, v3, sel01);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: `prl_compact_pairs_a`
// Generates (p_A(l), q_A(l)) packed uint16_t[B x K] per nonce batch B.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void prl_compact_pairs_a(
    const uint32_t* __restrict__ a_noise_seeds_words,
    uint32_t                     k,
    uint32_t                     batch_size,
    uint16_t*       __restrict__ out_pairs_a
) {
    uint32_t nonce_idx = blockIdx.y;
    if (nonce_idx >= batch_size) {
        return;
    }

    __shared__ uint32_t s_seed[8];
    if (threadIdx.x < 8u) {
        s_seed[threadIdx.x] = a_noise_seeds_words[(nonce_idx << 3) + threadIdx.x];
    }
    __syncthreads();

    uint32_t hash_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_hashes = (k + 7u) >> 3;
    if (hash_idx >= num_hashes) {
        return;
    }

    uint32_t digest[8];
    get_random_hash_words(hash_idx, 0u, s_seed, 1u, digest);

    uint16_t* dst = out_pairs_a + static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(k);
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t c = (hash_idx << 3) + j;
        if (c < k) {
            uint32_t rand_u32 = digest[j];
            uint32_t p = rand_u32 & 127u;
            uint32_t q = p ^ (1u + mul_hi_u32(127u, rand_u32));
            dst[c] = static_cast<uint16_t>(p | (q << 8));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: `prl_compact_schedule_joint`
// Synchronizes P_A with P_B's 8-colored permutation `schedule_b` in one lock-free pass
// and pre-encodes 16-bit swizzled basis byte-offsets `((r << 7) | ((r & 7) << 4))` so
// the hot GEMM loop computes every SMEM basis address in 2 ALU ops (`XOR + ADD`).
// Output entry format (`uint2`, 8 B per k):
//   `.x = swiz_off(p_A) | (swiz_off(q_A) << 16)`
//   `.y = swiz_off(p_B) | (swiz_off(q_B) << 16)`
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t encode_swiz_rank_off16(uint32_t rank) {
    return ((rank & 0x7Fu) << 7) | ((rank & 7u) << 4);
}

extern "C" __global__ __launch_bounds__(128, 4)
void prl_compact_schedule_joint(
    const uint16_t* __restrict__ pairs_a,
    const uint32_t* __restrict__ schedule_b,
    uint32_t                     k,
    uint32_t                     batch_size,
    uint2*          __restrict__ out_joint_schedule
) {
    uint32_t slice = blockIdx.x;
    uint32_t nonce_idx = blockIdx.y;
    uint32_t slice_base = slice << 7;
    if (nonce_idx >= batch_size || slice_base + 128u > k) {
        return;
    }

    __shared__ uint16_t s_pairs_a[128];

    uint32_t tid = threadIdx.x;
    uint64_t batch_off = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(k);
    s_pairs_a[tid] = pairs_a[batch_off + slice_base + tid];
    uint32_t sb = schedule_b[slice_base + tid];
    __syncthreads();

    uint32_t orig_idx = sb >> 16;
    uint32_t pair_b   = sb & 0xFFFFu;
    uint32_t pair_a   = static_cast<uint32_t>(s_pairs_a[orig_idx]);

    uint32_t pa = pair_a & 0x7Fu;
    uint32_t qa = (pair_a >> 8) & 0x7Fu;
    uint32_t pb = pair_b & 0x7Fu;
    uint32_t qb = (pair_b >> 8) & 0x7Fu;

    uint2 packed;
    packed.x = encode_swiz_rank_off16(pa) | (encode_swiz_rank_off16(qa) << 16);
    packed.y = encode_swiz_rank_off16(pb) | (encode_swiz_rank_off16(qb) << 16);
    out_joint_schedule[batch_off + slice_base + tid] = packed;
}

template <uint32_t IMM_OFF>
__device__ __forceinline__ void lds_pair_issue(
    uint32_t smem_base, uint32_t packed_pq, uint32_t r_byte, uint32_t& vp, uint32_t& vq
) {
    vp = lds_u32_imm<IMM_OFF>(smem_base + ((packed_pq & 0xFFFFu) ^ r_byte));
    vq = lds_u32_imm<IMM_OFF>(smem_base + ((packed_pq >> 16) ^ r_byte));
}

template <uint32_t IMM_OFF>
__device__ __forceinline__ uint32_t lds_pair_sub_imm(
    uint32_t smem_base, uint32_t packed_pq, uint32_t r_byte
) {
    uint32_t vp, vq;
    lds_pair_issue<IMM_OFF>(smem_base, packed_pq, r_byte, vp, vq);
    return swar_sub_i8x4_biased(vp, vq);
}

template <uint32_t STAGE_BLK_OFF>
__device__ __forceinline__ void transpose_and_sts4_imm(
    uint32_t dst0,
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t r_sub
) {
    const uint32_t sel_a  = (r_sub & 2u) ? 0x7362u : 0x5140u;
    const uint32_t sel_b  = (r_sub & 2u) ? 0x5140u : 0x7362u;
    const uint32_t sel_lo = (r_sub & 1u) ? 0x7632u : 0x5410u;
    const uint32_t sel_hi = (r_sub & 1u) ? 0x5410u : 0x7632u;
    uint32_t v0, v1, v2, v3;
    transpose_4x4_xor_prmt(d0, d1, d2, d3, sel_a, sel_b, sel_lo, sel_hi, v0, v1, v2, v3);
    sts_u32_imm<STAGE_BLK_OFF>(dst0,        v0);
    sts_u32_imm<STAGE_BLK_OFF>(dst0 ^ 32u,  v1);
    sts_u32_imm<STAGE_BLK_OFF>(dst0 ^ 64u,  v2);
    sts_u32_imm<STAGE_BLK_OFF>(dst0 ^ 96u,  v3);
}

// Prologue helper: populates Stage 0 (`A` + `B0..B2`) for `(slice = 0, ks = 0)`.
__device__ __forceinline__ void compact_regen_full_stage0(
    uint32_t                   smem_base,
    const uint2* __restrict__  sched_k32,
    uint32_t                   tid
) {
    const uint32_t warp_id     = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t k_group     = lane & 7u;
    const uint32_t r_sub       = lane >> 3;
    const uint32_t r_word      = (warp_id << 2) | r_sub;
    const uint32_t r_byte      = r_word << 2;
    const uint32_t k_word_swiz = k_group ^ ((r_sub & 1u) << 2);
    const uint32_t dst0        = smem_base + (r_word << 7) + (r_sub << 5) + (k_word_swiz << 2);

    const uint4* s_u4 = reinterpret_cast<const uint4*>(sched_k32) + (k_group << 1);
    uint4 s_lo = __ldg(s_u4);
    uint4 s_hi = __ldg(s_u4 + 1u);

    uint32_t d0 = lds_pair_sub_imm<SMEM_UA_OFF>(smem_base, s_lo.x, r_byte);
    uint32_t d1 = lds_pair_sub_imm<SMEM_UA_OFF>(smem_base, s_lo.z, r_byte);
    uint32_t d2 = lds_pair_sub_imm<SMEM_UA_OFF>(smem_base, s_hi.x, r_byte);
    uint32_t d3 = lds_pair_sub_imm<SMEM_UA_OFF>(smem_base, s_hi.z, r_byte);
    transpose_and_sts4_imm<0x0000u>(dst0, d0, d1, d2, d3, r_sub);

    d0 = lds_pair_sub_imm<SMEM_UB0_OFF>(smem_base, s_lo.y, r_byte);
    d1 = lds_pair_sub_imm<SMEM_UB0_OFF>(smem_base, s_lo.w, r_byte);
    d2 = lds_pair_sub_imm<SMEM_UB0_OFF>(smem_base, s_hi.y, r_byte);
    d3 = lds_pair_sub_imm<SMEM_UB0_OFF>(smem_base, s_hi.w, r_byte);
    transpose_and_sts4_imm<0x1000u>(dst0, d0, d1, d2, d3, r_sub);

    d0 = lds_pair_sub_imm<SMEM_UB1_OFF>(smem_base, s_lo.y, r_byte);
    d1 = lds_pair_sub_imm<SMEM_UB1_OFF>(smem_base, s_lo.w, r_byte);
    d2 = lds_pair_sub_imm<SMEM_UB1_OFF>(smem_base, s_hi.y, r_byte);
    d3 = lds_pair_sub_imm<SMEM_UB1_OFF>(smem_base, s_hi.w, r_byte);
    transpose_and_sts4_imm<0x2000u>(dst0, d0, d1, d2, d3, r_sub);

    d0 = lds_pair_sub_imm<SMEM_UB2_OFF>(smem_base, s_lo.y, r_byte);
    d1 = lds_pair_sub_imm<SMEM_UB2_OFF>(smem_base, s_lo.w, r_byte);
    d2 = lds_pair_sub_imm<SMEM_UB2_OFF>(smem_base, s_hi.y, r_byte);
    d3 = lds_pair_sub_imm<SMEM_UB2_OFF>(smem_base, s_hi.w, r_byte);
    transpose_and_sts4_imm<0x3000u>(dst0, d0, d1, d2, d3, r_sub);
}

// Single-copy template, branch-free, 10-ldmatrix, zero-stall-pipelined K=32 MMA + SMEM regen.
// Compile-time `CUR_STAGE`/`NXT_STAGE` eliminates runtime stage offset math; non-volatile
// `lds_u32_imm` + `mma_m16n8k32_s8` let ptxas interleave LDS, PRMT, and IMMA across pipes.
template <uint32_t CUR_STAGE, uint32_t NXT_STAGE>
__device__ __forceinline__ void compact_k32_step_overlapped(
    int32_t                    acc[6][8][4],
    uint32_t                   smem_base,
    uint32_t                   a_ldm_off,
    uint32_t                   b_ldm_off,
    uint32_t                   dst_base_off,
    const uint2* __restrict__  next_sched,
    uint32_t                   tid
) {
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t k_group = lane & 7u;
    const uint32_t r_sub   = lane >> 3;
    const uint32_t r_byte  = ((warp_id << 2) | r_sub) << 2;

    const uint32_t cur_a_addr = smem_base + CUR_STAGE + a_ldm_off;
    const uint32_t cur_b_addr = smem_base + CUR_STAGE + SMEM_STAGE0_B_OFF + b_ldm_off;
    const uint32_t dst_nxt_a  = smem_base + NXT_STAGE + dst_base_off;
    const uint4*   s_u4       = reinterpret_cast<const uint4*>(next_sched) + (k_group << 1);

    uint4 s_lo = __ldg(s_u4);
    uint4 s_hi = __ldg(s_u4 + 1u);

    uint32_t af[8][2];
    uint32_t bf[2][4];
    ldmatrix_x4_smem_imm<0x0000u>(af[0][0], af[0][1], af[1][0], af[1][1], cur_a_addr);
    ldmatrix_x4_smem_imm<0x0400u>(af[2][0], af[2][1], af[3][0], af[3][1], cur_a_addr);
    ldmatrix_x4_smem_imm<0x0800u>(af[4][0], af[4][1], af[5][0], af[5][1], cur_a_addr);
    ldmatrix_x4_smem_imm<0x0C00u>(af[6][0], af[6][1], af[7][0], af[7][1], cur_a_addr);
    ldmatrix_x4_smem_imm<0x0000u>(bf[0][0], bf[0][1], bf[0][2], bf[0][3], cur_b_addr);

    uint32_t vp0, vq0, vp1, vq1;
    uint32_t d0, d1;

    #pragma unroll
    for (uint32_t bn = 0u; bn < 6u; ++bn) {
        if (bn == 0u)      ldmatrix_x4_smem_imm<0x0800u>(bf[1][0], bf[1][1], bf[1][2], bf[1][3], cur_b_addr);
        else if (bn == 1u) ldmatrix_x4_smem_imm<0x1000u>(bf[0][0], bf[0][1], bf[0][2], bf[0][3], cur_b_addr);
        else if (bn == 2u) ldmatrix_x4_smem_imm<0x1800u>(bf[1][0], bf[1][1], bf[1][2], bf[1][3], cur_b_addr);
        else if (bn == 3u) ldmatrix_x4_smem_imm<0x2000u>(bf[0][0], bf[0][1], bf[0][2], bf[0][3], cur_b_addr);
        else if (bn == 4u) ldmatrix_x4_smem_imm<0x2800u>(bf[1][0], bf[1][1], bf[1][2], bf[1][3], cur_b_addr);

        const uint32_t cb = bn & 1u;

        #pragma unroll
        for (uint32_t am = 0u; am < 4u; ++am) {
            mma_m16n8k32_s8(
                acc[bn][am][0], acc[bn][am][1], acc[bn][am][2], acc[bn][am][3],
                bf[cb][0], bf[cb][1], bf[cb][2], bf[cb][3],
                af[am][0], af[am][1],
                acc[bn][am][0], acc[bn][am][1], acc[bn][am][2], acc[bn][am][3]
            );
        }

        if (bn == 0u) {
            lds_pair_issue<SMEM_UA_OFF>(smem_base, s_lo.x, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UA_OFF>(smem_base, s_lo.z, r_byte, vp1, vq1);
        } else if (bn == 1u) {
            uint32_t d2 = swar_sub_i8x4_biased(vp0, vq0);
            uint32_t d3 = swar_sub_i8x4_biased(vp1, vq1);
            transpose_and_sts4_imm<0x0000u>(dst_nxt_a, d0, d1, d2, d3, r_sub);
            lds_pair_issue<SMEM_UB0_OFF>(smem_base, s_lo.y, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UB0_OFF>(smem_base, s_lo.w, r_byte, vp1, vq1);
        } else if (bn == 2u) {
            uint32_t d2 = swar_sub_i8x4_biased(vp0, vq0);
            uint32_t d3 = swar_sub_i8x4_biased(vp1, vq1);
            transpose_and_sts4_imm<0x1000u>(dst_nxt_a, d0, d1, d2, d3, r_sub);
        } else if (bn == 3u) {
            d0 = swar_sub_i8x4_biased(vp0, vq0);
            d1 = swar_sub_i8x4_biased(vp1, vq1);
            lds_pair_issue<SMEM_UB1_OFF>(smem_base, s_hi.y, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UB1_OFF>(smem_base, s_hi.w, r_byte, vp1, vq1);
        } else if (bn == 4u) {
            lds_pair_issue<SMEM_UB2_OFF>(smem_base, s_lo.y, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UB2_OFF>(smem_base, s_lo.w, r_byte, vp1, vq1);
        } else {
            uint32_t d2 = swar_sub_i8x4_biased(vp0, vq0);
            uint32_t d3 = swar_sub_i8x4_biased(vp1, vq1);
            transpose_and_sts4_imm<0x3000u>(dst_nxt_a, d0, d1, d2, d3, r_sub);
        }

        #pragma unroll
        for (uint32_t am = 4u; am < 8u; ++am) {
            mma_m16n8k32_s8(
                acc[bn][am][0], acc[bn][am][1], acc[bn][am][2], acc[bn][am][3],
                bf[cb][0], bf[cb][1], bf[cb][2], bf[cb][3],
                af[am][0], af[am][1],
                acc[bn][am][0], acc[bn][am][1], acc[bn][am][2], acc[bn][am][3]
            );
        }

        if (bn == 0u) {
            d0 = swar_sub_i8x4_biased(vp0, vq0);
            d1 = swar_sub_i8x4_biased(vp1, vq1);
            lds_pair_issue<SMEM_UA_OFF>(smem_base, s_hi.x, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UA_OFF>(smem_base, s_hi.z, r_byte, vp1, vq1);
        } else if (bn == 1u) {
            d0 = swar_sub_i8x4_biased(vp0, vq0);
            d1 = swar_sub_i8x4_biased(vp1, vq1);
            lds_pair_issue<SMEM_UB0_OFF>(smem_base, s_hi.y, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UB0_OFF>(smem_base, s_hi.w, r_byte, vp1, vq1);
        } else if (bn == 2u) {
            lds_pair_issue<SMEM_UB1_OFF>(smem_base, s_lo.y, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UB1_OFF>(smem_base, s_lo.w, r_byte, vp1, vq1);
        } else if (bn == 3u) {
            uint32_t d2 = swar_sub_i8x4_biased(vp0, vq0);
            uint32_t d3 = swar_sub_i8x4_biased(vp1, vq1);
            transpose_and_sts4_imm<0x2000u>(dst_nxt_a, d0, d1, d2, d3, r_sub);
        } else if (bn == 4u) {
            d0 = swar_sub_i8x4_biased(vp0, vq0);
            d1 = swar_sub_i8x4_biased(vp1, vq1);
            lds_pair_issue<SMEM_UB2_OFF>(smem_base, s_hi.y, r_byte, vp0, vq0);
            lds_pair_issue<SMEM_UB2_OFF>(smem_base, s_hi.w, r_byte, vp1, vq1);
        }
    }
}

__device__ __forceinline__ void update_jp16(
    uint32_t slice, uint32_t xored,
    uint32_t& jp0,  uint32_t& jp1,  uint32_t& jp2,  uint32_t& jp3,
    uint32_t& jp4,  uint32_t& jp5,  uint32_t& jp6,  uint32_t& jp7,
    uint32_t& jp8,  uint32_t& jp9,  uint32_t& jp10, uint32_t& jp11,
    uint32_t& jp12, uint32_t& jp13, uint32_t& jp14, uint32_t& jp15
) {
    switch (slice & 15u) {
        case  0u: jp0  = rotl32(jp0,  13u) ^ xored; break;
        case  1u: jp1  = rotl32(jp1,  13u) ^ xored; break;
        case  2u: jp2  = rotl32(jp2,  13u) ^ xored; break;
        case  3u: jp3  = rotl32(jp3,  13u) ^ xored; break;
        case  4u: jp4  = rotl32(jp4,  13u) ^ xored; break;
        case  5u: jp5  = rotl32(jp5,  13u) ^ xored; break;
        case  6u: jp6  = rotl32(jp6,  13u) ^ xored; break;
        case  7u: jp7  = rotl32(jp7,  13u) ^ xored; break;
        case  8u: jp8  = rotl32(jp8,  13u) ^ xored; break;
        case  9u: jp9  = rotl32(jp9,  13u) ^ xored; break;
        case 10u: jp10 = rotl32(jp10, 13u) ^ xored; break;
        case 11u: jp11 = rotl32(jp11, 13u) ^ xored; break;
        case 12u: jp12 = rotl32(jp12, 13u) ^ xored; break;
        case 13u: jp13 = rotl32(jp13, 13u) ^ xored; break;
        case 14u: jp14 = rotl32(jp14, 13u) ^ xored; break;
        default:  jp15 = rotl32(jp15, 13u) ^ xored; break;
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: `prl_compact_gemm_jackpot`
// Persistent-CTA 128x384 Tensor Core NoisyGEMM + Jackpot kernel (`__launch_bounds__(256, 1)`).
// Dynamic SMEM: exact 98,432 B (`0x18080`) configured via `cuFuncSetAttribute`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 1)
void prl_compact_gemm_jackpot(
    const int8_t*   __restrict__ u_a,
    const int8_t*   __restrict__ u_b,
    const uint2*    __restrict__ joint_schedule,
    const uint32_t* __restrict__ a_noise_seeds_words,
    const uint32_t* __restrict__ bound_le_words,
    const uint64_t* __restrict__ nonces,
    uint32_t                     search_m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     m_blk_start,
    uint32_t                     m_blk_count,
    uint32_t                     n_blk_start,
    uint32_t                     n_blk_count,
    uint32_t                     batch_size,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    if (k == 0u || (k & 127u) != 0u || m_blk_count == 0u || n_blk_count == 0u || batch_size == 0u) {
        return;
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;   // 0..7
    const uint32_t lane     = tid & 31u;  // 0..31
    const uint32_t warp_r   = warp_id >> 2; // 0..1
    const uint32_t warp_c   = warp_id & 3u; // 0..3
    const uint32_t group_id = lane >> 2;    // 0..7
    const uint32_t tid_in_g = lane & 3u;    // 0..3

    uint32_t* s_seed_a   = reinterpret_cast<uint32_t*>(dyn_smem + SMEM_META_OFF);
    uint32_t* s_bound_le = reinterpret_cast<uint32_t*>(dyn_smem + SMEM_META_OFF + 32u);

    if (tid < 8u) {
        s_bound_le[tid] = bound_le_words[tid];
    }

    const uint32_t per_nonce_work = m_blk_count * n_blk_count;
    const uint32_t total_work     = batch_size * per_nonce_work;
    const uint32_t num_slices     = k >> 7;
    const uint32_t total_m_blks   = search_m >> 7;

    // Precompute 32-bit shared-space base & constant ldmatrix offsets (3 uint32 regs total).
    // Adding multiples of 32/64 rows never alters `((row >> 2) & 1)` in `swizzle_stage_vec`,
    // so `ah/ap` and `bn` steps reduce to free hardware immediates (`+1024`, `+2048`).
    uint32_t smem_base  = smem_ptr_to_u32(dyn_smem);
    const uint32_t a_row_base = (warp_r << 4) + ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t a_vec      = (lane >> 3) & 1u;
    const uint32_t a_ldm_off  = (a_row_base << 5) + (swizzle_stage_vec(a_row_base, a_vec) << 4);
    const uint32_t b_row_base = (warp_c << 4) + (lane & 15u);
    const uint32_t b_vec      = lane >> 4;
    const uint32_t b_ldm_off  = (b_row_base << 5) + (swizzle_stage_vec(b_row_base, b_vec) << 4);
    const uint32_t k_group_0  = lane & 7u;
    const uint32_t r_sub_0    = lane >> 3;
    const uint32_t r_word_0   = (warp_id << 2) | r_sub_0;
    const uint32_t dst_base_off = (r_word_0 << 7) + (r_sub_0 << 5) + ((k_group_0 ^ ((r_sub_0 & 1u) << 2)) << 2);

    for (uint32_t work_idx = blockIdx.x; work_idx < total_work; work_idx += gridDim.x) {
        if (cancel_epoch_ptr != nullptr) {
            uint32_t cancel_local = 0u;
            if (tid == 0u) {
                cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
            }
            if (syncthreads_or_u32(cancel_local) != 0u) {
                return;
            }
        }

        uint32_t nonce_idx = work_idx / per_nonce_work;
        uint32_t rem       = work_idx - nonce_idx * per_nonce_work;
        uint32_t m_local   = rem / n_blk_count;
        uint32_t n_local   = rem - m_local * n_blk_count;
        uint32_t m_blk     = m_blk_start + m_local;
        uint32_t n_blk     = n_blk_start + n_local;

        if (tid < 8u) {
            s_seed_a[tid] = a_noise_seeds_words[(nonce_idx << 3) + tid];
        }

        // Straight coalesced uint4 copy of U_A_T (16 KiB = 1024 uint4 -> 4/thread)
        // and U_B_T (48 KiB = 3072 uint4 -> 12/thread) ONCE per work item.
        {
            uint64_t ua_blk = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(total_m_blks)
                + static_cast<uint64_t>(m_blk);
            const uint4* g_ua = reinterpret_cast<const uint4*>(u_a) + (ua_blk << 10);
            uint4*       d_ua = reinterpret_cast<uint4*>(dyn_smem + SMEM_UA_OFF);
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                uint32_t idx = tid + step * 256u;
                d_ua[idx] = g_ua[idx];
            }

            const uint4* g_ub = reinterpret_cast<const uint4*>(u_b)
                + static_cast<uint64_t>(n_blk) * 3072ull;
            uint4*       d_ub = reinterpret_cast<uint4*>(dyn_smem + SMEM_UB_OFF);
            #pragma unroll
            for (uint32_t step = 0u; step < 12u; ++step) {
                uint32_t idx = tid + step * 256u;
                d_ub[idx] = g_ub[idx];
            }
        }
        __syncthreads();
        // Compiler fence pinning `smem_base` after the one-time U_A/U_B SMEM load so
        // non-volatile `lds_u32_imm` inside the K=32 loop can never hoist above it.
        uint32_t smem_live = smem_base;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(smem_live) :: "memory");
#endif

        int32_t acc[6][8][4];
        #pragma unroll
        for (uint32_t bn = 0u; bn < 6u; ++bn) {
            #pragma unroll
            for (uint32_t am = 0u; am < 8u; ++am) {
                acc[bn][am][0] = 0;
                acc[bn][am][1] = 0;
                acc[bn][am][2] = 0;
                acc[bn][am][3] = 0;
            }
        }

        // Keep `jp[16]` in dynamically-indexed local memory (touched ONLY once per 4 K=32 stages
        // = 1 LDL + 1 STL per ~6,500 cycles), freeing 16 full hardware registers for the hot loop!
        uint32_t jp[16];
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            jp[j] = 0u;
        }

        const uint2* sched_base = joint_schedule
            + static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(k);

        // Prologue: fill Stage 0 with (slice = 0, ks = 0).
        compact_regen_full_stage0(smem_live, sched_base, tid);
        __syncthreads();

        // 2x-unrolled constant-stage branch-free inner loop (0 hot-loop register spills!).
        for (uint32_t slice = 0u; slice < num_slices; ++slice) {
            if ((slice & 15u) == 0u && slice > 0u && cancel_epoch_ptr != nullptr) {
                uint32_t cancel_local = 0u;
                if (tid == 0u) {
                    cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
                }
                if (syncthreads_or_u32(cancel_local) != 0u) {
                    return;
                }
            }

            const uint2* slice_sched = sched_base + (slice << 7);

            #pragma unroll 1
            for (uint32_t pair = 0u; pair < 2u; ++pair) {
                const uint2* pair_sched = slice_sched + (pair << 6);
                const uint2* next_sched_b = (pair == 0u || slice + 1u < num_slices)
                    ? (pair_sched + 64u)
                    : slice_sched;

                compact_k32_step_overlapped<0x0000u, 0x4000u>(
                    acc, smem_live, a_ldm_off, b_ldm_off, dst_base_off, pair_sched + 32u, tid
                );
                __syncthreads();
                compact_k32_step_overlapped<0x4000u, 0x0000u>(
                    acc, smem_live, a_ldm_off, b_ldm_off, dst_base_off, next_sched_b, tid
                );
                __syncthreads();
            }

            uint32_t xored = fold_192_lop3(acc);
            uint32_t jp_idx = slice & 15u;
            jp[jp_idx] = rotl32(jp[jp_idx], 13u) ^ xored;
        }

        // Epilogue: all 256 threads execute keyed BLAKE3 in parallel against bound_le.
        uint32_t tile_row = m_blk * CTA_M + (warp_r << 4) + (tid_in_g << 1);
        uint32_t tile_col = n_blk * CTA_N + (warp_c << 4) + (group_id << 1);
        if (tile_row + 105u < search_m && tile_col + 321u < n) {
            uint32_t hash_words[8];
            blake3_keyed_64b_const_iv(
                s_seed_a,
                jp[0], jp[1], jp[2], jp[3], jp[4], jp[5], jp[6], jp[7],
                jp[8], jp[9], jp[10], jp[11], jp[12], jp[13], jp[14], jp[15],
                hash_words
            );
            if (meets_bound_le(hash_words, s_bound_le)) {
                uint32_t slot = atomicAdd(hit_count_ptr, 1u);
                if (slot < hit_ring_cap) {
                    HitRecord& rec = hit_ring[slot];
                    rec.nonce = nonces[nonce_idx];
                    rec.tile_row = tile_row;
                    rec.tile_col = tile_col;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        store_le32(rec.ticket_digest + (i << 2), hash_words[i]);
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        rec.sample_words[i] = static_cast<int32_t>(jp[i]);
                    }
                    rec.job_gen = job_gen;
                    rec._pad = 0ull;
                }
            }
        }
        __syncthreads();
    }
}
