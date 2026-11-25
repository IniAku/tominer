// Clean-room `compact128` 1x8-Warp Rank-128 Basis-Resident CUDA Suite.
// Targets `sm_80`/`sm_86`/`sm_89` (`compute_80` PTX) and Blackwell `sm_120a` (`compute_120a` PTX 8.7)
// with exact bit-for-bit parity against `crates/tominer-pearl/src/pow_ref.rs` (`base_fill = +63`).
//
// Architecture (`1 x 8` warps = `128 M x 48 N` per warp, `128 x 384` CTA, `90,240 B` SMEM used):
//   - Constant `+63` (`0x3F`) base matrices collapse `(base + U[p] - U[q]) in [0, 126]` across
//     4 packed bytes into ONE `IADD3`: `(vp + 0x3F3F3F3Fu) - vq` (strict `int7` `[-64, +63]` valid!).
//   - Zero-padding private-warp SMEM basis slabs:
//       * `U_B[8 warps][128 rank][48 B]` (`48 KiB`, stride `48 B = 3*16 B`, `gcd(3, 8) = 1`)
//       * `U_A[8 am][128 rank][16 B]`    (`16 KiB`, stride `16 B = 1*16 B`, `gcd(1, 8) = 1`)
//     Loaded 1-to-1 linearly via `16 x cp.async.cg.16`.
//   - Direct-in-register `B` regeneration (`0 x STS` for `B`): 6 `ldmatrix` from `U_B` directly
//     into `bf[0..5]` (8-colored by `prl_compact_schedule_b` + `prl_compact_schedule_joint`).
//   - `A`-only ping-pong staging (`2 x 4 KiB`): each warp regenerates its own `16 x 32` strip
//     (`am = warp_id`) via 2 `ldmatrix`, writes `1 x STS.128`, keeps `my_a`, and reads the other
//     7 strips via `7 x LDS.128` (`warp_id ^ 1..7`, 0-way bank conflict).
//   - Blackwell `sm_120a` uses native `ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8`
//     (0 `PRMT` in inner loop!); `sm_80/86/89` uses `m8n8.x4.trans.b16` + 4 `PRMT` (`0x6420`/`0x7531`).
//   - `jp[16][256]` lives in freed `16 KiB` SMEM (`local_bytes = 0`, zero spills!), updated via
//     50/50 split-overlapped `LOP3` folding (Stage 3 + Stage 0) and deferred Stage 1 SMEM RMW.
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
    s[8]  = 0x6A09E667u;
    s[9]  = 0xBB67AE85u;
    s[10] = 0x3C6EF372u;
    s[11] = 0xA54FF53Au;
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
// Computes biased-+32 U_B in [0, 63] once/job (`grid=(N/384, 1, 1)`, `block=256`).
// Output layout per `n_chunk` (`48 KiB` = `3072 uint4`, zero padding):
//   `U_B[w in 0..7][rank in 0..127][bp in 0..2]` where each 16-byte strip pairs
//   `bn_even = 2*bp` (`col = w*8 + (2*bp)*64 + g`) and `bn_odd = 2*bp + 1`
//   (`col = w*8 + (2*bp + 1)*64 + g`) for `g = 0..7` (exact `strided_12_cols()` bijection!).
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
    alignas(16) __shared__ uint8_t  s_ub[128][132];
    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed[tid] = b_noise_seed_words[tid];
    }
    __syncthreads();

    uint4* out_u4 = reinterpret_cast<uint4*>(out_u_b)
        + static_cast<uint64_t>(n_chunk) * 3072ull;

    // Pair `bp in {0, 1, 2}` covers contiguous cols `[bp*128 .. bp*128 + 127]`:
    //   `c_in_128 in [0..63]`   -> `bn_even = 2*bp`     (`w = c_in_128 >> 3`, `g = c_in_128 & 7`)
    //   `c_in_128 in [64..127]` -> `bn_odd  = 2*bp + 1` (`w = (c_in_128-64) >> 3`, `g = c_in_128 & 7`)
    for (uint32_t bp = 0u; bp < 3u; ++bp) {
        #pragma unroll
        for (uint32_t iter = 0u; iter < 2u; ++iter) {
            uint32_t idx        = tid + iter * 256u;
            uint32_t c_in_128   = idx >> 2;
            uint32_t ks         = idx & 3u;
            uint32_t global_col = col_chunk_base + bp * 128u + c_in_128;
            uint32_t* dst32     = reinterpret_cast<uint32_t*>(&s_ub[c_in_128][ks << 5]);
            if (global_col < n) {
                uint32_t digest[8];
                get_random_hash_words((global_col << 2) + ks, 1u, s_seed, 0u, digest);
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst32[w] = unpack_uniform_u8x4_biased32(digest[w]);
                }
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    dst32[w] = 0x20202020u;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t idx  = tid + step * 256u; // 0..1023
            uint32_t w    = idx >> 7;          // 0..7
            uint32_t rank = idx & 127u;        // 0..127
            uint8_t lo[8];
            uint8_t hi[8];
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                lo[g] = s_ub[(w << 3) + g][rank];
                hi[g] = s_ub[64u + (w << 3) + g][rank];
            }
            out_u4[idx * 3u + bp] = pack_strip16_u4(lo, hi);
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
    if (hash_idx < 4u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            out_pairs_b[k + (hash_idx << 3) + j] = 0u;
        }
    }
}

// Computes exact hardware `LDSM` wavefront replay count (`max_p_bin + max_q_bin`, min 2 = 1.00x)
// packed with smooth quadratic bin-flatness tie-breaker `((mp + mq) << 10) + sum(pc^2 + qc^2)`
// for 8-lane phase `ph in [0..15]` WITH exact-rank hardware SMEM broadcast deduplication.
// Optionally substitutes `s_perm[sub_pos]` with `sub_val` without mutating SMEM so all 128 threads
// evaluate swap candidates in parallel with zero races and zero `.local` memory!
__device__ __forceinline__ uint32_t schedule_phase_obj_sub(
    const uint16_t s_pairs[128],
    const uint8_t  s_perm[128],
    uint32_t       ph,
    uint32_t       sub_pos,
    uint32_t       sub_val
) {
    uint32_t sp0 = 0u, sp1 = 0u, sp2 = 0u, sp3 = 0u;
    uint32_t sq0 = 0u, sq1 = 0u, sq2 = 0u, sq3 = 0u;
    uint32_t pc_pack = 0u;
    uint32_t qc_pack = 0u;
    const uint32_t base = ph << 3;
    #pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t pos  = base + i;
        uint32_t idx  = (pos == sub_pos) ? sub_val : static_cast<uint32_t>(s_perm[pos]);
        uint32_t pair = static_cast<uint32_t>(s_pairs[idx]);
        uint32_t p    = pair & 127u;
        uint32_t q    = (pair >> 8) & 127u;
        uint32_t pbit = 1u << (p & 31u);
        uint32_t qbit = 1u << (q & 31u);
        uint32_t pword = p >> 5;
        uint32_t qword = q >> 5;
        uint32_t spw = (pword == 0u) ? sp0 : ((pword == 1u) ? sp1 : ((pword == 2u) ? sp2 : sp3));
        uint32_t sqw = (qword == 0u) ? sq0 : ((qword == 1u) ? sq1 : ((qword == 2u) ? sq2 : sq3));
        if ((spw & pbit) == 0u) {
            pc_pack += 1u << ((p & 7u) << 2);
        }
        if ((sqw & qbit) == 0u) {
            qc_pack += 1u << ((q & 7u) << 2);
        }
        sp0 |= (pword == 0u) ? pbit : 0u;
        sp1 |= (pword == 1u) ? pbit : 0u;
        sp2 |= (pword == 2u) ? pbit : 0u;
        sp3 |= (pword == 3u) ? pbit : 0u;
        sq0 |= (qword == 0u) ? qbit : 0u;
        sq1 |= (qword == 1u) ? qbit : 0u;
        sq2 |= (qword == 2u) ? qbit : 0u;
        sq3 |= (qword == 3u) ? qbit : 0u;
    }
    uint32_t mp = 0u;
    uint32_t mq = 0u;
    uint32_t sq = 0u;
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        uint32_t vp = (pc_pack >> (c << 2)) & 15u;
        uint32_t vq = (qc_pack >> (c << 2)) & 15u;
        if (vp > mp) mp = vp;
        if (vq > mq) mq = vq;
        sq += vp * vp + vq * vq;
    }
    return ((mp + mq) << 10) + sq;
}

// 128-thread parallel block argmax of `(gain << 8) | (127 - tid)` (returns max key in s_wmax[0]).
__device__ __forceinline__ uint32_t block128_max_u32(
    uint32_t key, uint32_t tid, uint32_t s_wmax[4]
) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        uint32_t other = shfl_xor_u32(0xFFFFFFFFu, key, mask);
        if (other > key) key = other;
    }
    if ((tid & 31u) == 0u) {
        s_wmax[tid >> 5] = key;
    }
    __syncthreads();
    uint32_t best = s_wmax[0];
    if (s_wmax[1] > best) best = s_wmax[1];
    if (s_wmax[2] > best) best = s_wmax[2];
    if (s_wmax[3] > best) best = s_wmax[3];
    return best;
}

// ---------------------------------------------------------------------------
// Kernel 3: `prl_compact_schedule_b`
// Broadcast-aware 8-color bank-conflict minimizer for `U_B` `LDSM` (1 CTA/slice, `block=128`).
// Exploits hardware SMEM broadcast dedup plus 128-thread parallel smooth-objective swap polish,
// pushing `U_B` bank conflicts from 2.47x -> ~1.05x while guaranteeing a strict bijection on `0..127`.
// Writes TWO tables into `out_schedule_b` (`(k + 256) * 8` B buffer):
//   - `[0 .. k)`:   `(orig_t << 16) | (q_B << 8) | p_B` (consumed by `prl_compact_schedule_joint`)
//   - `[k .. 2*k)`: `(p_B * 48) | ((q_B * 48) << 16)`   (pre-encoded 16-bit `U_B` SMEM offsets)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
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
    __shared__ uint8_t  s_perm[128];
    __shared__ uint8_t  s_used[128];
    __shared__ uint8_t  s_rem_pr[128];
    __shared__ uint8_t  s_rem_qr[128];
    __shared__ uint8_t  s_rem_pc[8];
    __shared__ uint8_t  s_rem_qc[8];
    __shared__ uint32_t s_ph_obj[16];
    __shared__ uint32_t s_wmax[4];
    __shared__ uint32_t s_improved;

    uint32_t tid = threadIdx.x;
    s_pairs[tid]  = pairs_b[slice_base + tid];
    s_used[tid]   = 0u;
    s_rem_pr[tid] = 0u;
    s_rem_qr[tid] = 0u;
    if (tid < 8u) {
        s_rem_pc[tid] = 0u;
        s_rem_qc[tid] = 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t t = 0u; t < 128u; ++t) {
            uint32_t pair = static_cast<uint32_t>(s_pairs[t]);
            uint32_t p    = pair & 127u;
            uint32_t q    = (pair >> 8) & 127u;
            s_rem_pr[p]++;
            s_rem_qr[q]++;
            s_rem_pc[p & 7u]++;
            s_rem_qc[q & 7u]++;
        }

        // Pass 1: Broadcast-aware greedy placement across 16 8-lane phases (zero local memory).
        for (uint32_t ph = 0u; ph < 16u; ++ph) {
            uint64_t seen_p_lo = 0ull, seen_p_hi = 0ull;
            uint64_t seen_q_lo = 0ull, seen_q_hi = 0ull;
            uint32_t pc_pack = 0u;
            uint32_t qc_pack = 0u;
            uint32_t cur_mp  = 0u;
            uint32_t cur_mq  = 0u;

            for (uint32_t l8 = 0u; l8 < 8u; ++l8) {
                uint32_t best_t     = 128u;
                uint32_t best_dmax  = 255u;
                uint32_t best_coll  = 255u;
                uint32_t best_prio  = 0u;

                for (uint32_t t = 0u; t < 128u; ++t) {
                    if (s_used[t] != 0u) {
                        continue;
                    }
                    uint32_t pair = static_cast<uint32_t>(s_pairs[t]);
                    uint32_t p    = pair & 127u;
                    uint32_t q    = (pair >> 8) & 127u;
                    uint32_t pc   = p & 7u;
                    uint32_t qc   = q & 7u;
                    uint64_t pbit = 1ull << (p & 63u);
                    uint64_t qbit = 1ull << (q & 63u);
                    bool p_dup = (p < 64u) ? ((seen_p_lo & pbit) != 0ull) : ((seen_p_hi & pbit) != 0ull);
                    bool q_dup = (q < 64u) ? ((seen_q_lo & qbit) != 0ull) : ((seen_q_hi & qbit) != 0ull);

                    uint32_t np_c   = ((pc_pack >> (pc << 2)) & 15u) + (p_dup ? 0u : 1u);
                    uint32_t nq_c   = ((qc_pack >> (qc << 2)) & 15u) + (q_dup ? 0u : 1u);
                    uint32_t new_mp = (np_c > cur_mp) ? np_c : cur_mp;
                    uint32_t new_mq = (nq_c > cur_mq) ? nq_c : cur_mq;
                    uint32_t d_max  = (new_mp - cur_mp) + (new_mq - cur_mq);
                    uint32_t coll   = ((np_c > 1u) ? (np_c - 1u) : 0u)
                                    + ((nq_c > 1u) ? (nq_c - 1u) : 0u);
                    uint32_t prio   = (p_dup ? 40u : 0u) + (q_dup ? 40u : 0u)
                                    + static_cast<uint32_t>(s_rem_pc[pc])
                                    + static_cast<uint32_t>(s_rem_qc[qc])
                                    + ((static_cast<uint32_t>(s_rem_pr[p])
                                      + static_cast<uint32_t>(s_rem_qr[q])) << 1);

                    if (d_max < best_dmax
                        || (d_max == best_dmax && coll < best_coll)
                        || (d_max == best_dmax && coll == best_coll && prio >= best_prio)) {
                        best_dmax = d_max;
                        best_coll = coll;
                        best_prio = prio;
                        best_t    = t;
                    }
                }
                s_used[best_t] = 1u;
                s_perm[(ph << 3) | l8] = static_cast<uint8_t>(best_t);
                uint32_t pair = static_cast<uint32_t>(s_pairs[best_t]);
                uint32_t p    = pair & 127u;
                uint32_t q    = (pair >> 8) & 127u;
                uint32_t pc   = p & 7u;
                uint32_t qc   = q & 7u;
                uint64_t pbit = 1ull << (p & 63u);
                uint64_t qbit = 1ull << (q & 63u);
                bool p_dup = (p < 64u) ? ((seen_p_lo & pbit) != 0ull) : ((seen_p_hi & pbit) != 0ull);
                bool q_dup = (q < 64u) ? ((seen_q_lo & qbit) != 0ull) : ((seen_q_hi & qbit) != 0ull);
                if (p < 64u) seen_p_lo |= pbit; else seen_p_hi |= pbit;
                if (q < 64u) seen_q_lo |= qbit; else seen_q_hi |= qbit;
                if (!p_dup) {
                    pc_pack += 1u << (pc << 2);
                    uint32_t v = (pc_pack >> (pc << 2)) & 15u;
                    if (v > cur_mp) cur_mp = v;
                }
                if (!q_dup) {
                    qc_pack += 1u << (qc << 2);
                    uint32_t v = (qc_pack >> (qc << 2)) & 15u;
                    if (v > cur_mq) cur_mq = v;
                }
                s_rem_pr[p]--;
                s_rem_qr[q]--;
                s_rem_pc[pc]--;
                s_rem_qc[qc]--;
            }
        }
    }
    __syncthreads();

    if (tid < 16u) {
        s_ph_obj[tid] = schedule_phase_obj_sub(s_pairs, s_perm, tid, 128u, 0u);
    }
    __syncthreads();

    // Pass 2: 3-round 128-thread parallel bijection-preserving smooth swap polish on U_B.
    const uint32_t my_ph = tid >> 3;
    #pragma unroll 1
    for (uint32_t round = 0u; round < 3u; ++round) {
        if (tid == 0u) {
            s_improved = 0u;
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t a = 0u; a < 128u; ++a) {
            uint32_t ph1 = a >> 3;
            uint32_t key = 0u;
            uint32_t o1  = 0u;
            uint32_t o2  = 0u;
            if (my_ph != ph1) {
                uint32_t ta = static_cast<uint32_t>(s_perm[a]);
                uint32_t tb = static_cast<uint32_t>(s_perm[tid]);
                o1 = schedule_phase_obj_sub(s_pairs, s_perm, ph1, a, tb);
                o2 = schedule_phase_obj_sub(s_pairs, s_perm, my_ph, tid, ta);
                int32_t gain = static_cast<int32_t>(s_ph_obj[ph1] + s_ph_obj[my_ph])
                             - static_cast<int32_t>(o1 + o2);
                if (gain > 0) {
                    key = (static_cast<uint32_t>(gain) << 8) | (127u - tid);
                }
            }
            uint32_t best = block128_max_u32(key, tid, s_wmax);
            if (best != 0u) {
                uint32_t best_b = 127u - (best & 255u);
                if (tid == best_b) {
                    uint8_t ta     = s_perm[a];
                    s_perm[a]      = s_perm[best_b];
                    s_perm[best_b] = ta;
                    s_ph_obj[ph1]  = o1;
                    s_ph_obj[my_ph] = o2;
                    s_improved     = 1u;
                }
            }
            __syncthreads();
        }
        uint32_t improved = s_improved;
        __syncthreads();
        if (improved == 0u) {
            break;
        }
    }

    uint32_t orig_t = static_cast<uint32_t>(s_perm[tid]);
    uint32_t pair   = static_cast<uint32_t>(s_pairs[orig_t]);
    uint32_t pb     = pair & 127u;
    uint32_t qb     = (pair >> 8) & 127u;
    out_schedule_b[slice_base + tid]     = (orig_t << 16) | pair;
    out_schedule_b[k + slice_base + tid] = (pb * UB_RANK_STRIDE) | ((qb * UB_RANK_STRIDE) << 16);
}

// ---------------------------------------------------------------------------
// Kernel 4: `prl_compact_basis_a`
// Computes biased-+32 U_A in [0, 63] per nonce batch (`grid=(M_search/128, B, 1)`, `block=256`).
// Output layout per `(nonce, m_blk)` (`16 KiB` = `1024 uint4`, 100% coalesced, zero padding):
//   `U_A[am in 0..7][rank in 0..127][16 B]` where strip `am` holds rows
//   `row_lo[g] = rb(g) | am_off`, `row_hi[g] = rb(g) | am_off | 8` for `g = 0..7`
//   (`rb(g) = ((g>>2)<<4)|((g&3)<<1)`, `am_off = ((am>>1)<<5)|(am&1)`),
//   yielding exact `PeriodicPattern::strided_16_rows()` per thread!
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
    alignas(16) __shared__ uint8_t  s_ua[128][132];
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
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_ua[r_local][h << 5]);
        if (global_row < search_m) {
            uint32_t digest[8];
            get_random_hash_words((global_row << 2) + h, 0u, s_seed, 0u, digest);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                dst32[w] = unpack_uniform_u8x4_biased32(digest[w]);
            }
        } else {
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                dst32[w] = 0x20202020u;
            }
        }
    }
    __syncthreads();

    uint32_t m_blks = search_m >> 7;
    uint64_t blk_linear = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(m_blks)
        + static_cast<uint64_t>(m_blk);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_u_a) + (blk_linear << 10);

    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        uint32_t idx    = tid + step * 256u; // 0..1023
        uint32_t am     = idx >> 7;          // 0..7
        uint32_t rank   = idx & 127u;        // 0..127
        uint32_t am_off = ((am >> 1) << 5) | (am & 1u);
        uint8_t lo[8];
        uint8_t hi[8];
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint32_t rb = ((g >> 2) << 4) | ((g & 3u) << 1);
            lo[g] = s_ua[rb | am_off][rank];
            hi[g] = s_ua[rb | am_off | 8u][rank];
        }
        out_u4[idx] = pack_strip16_u4(lo, hi);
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
    if (nonce_idx + 1u == batch_size && hash_idx < 4u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[k + (hash_idx << 3) + j] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: `prl_compact_schedule_joint`
// Synchronizes `pairs_a` with `schedule_b`'s 8-colored permutation `orig_t`, then runs 3-round
// 128-thread parallel smooth joint `(3 * U_B + 1 * U_A)` bank-conflict polish (`block=128`)
// preserving exact `(A(k), B(k))` pairing and bijection on `0..127`. Cuts weighted LDSM replays
// from ~1.46x -> ~1.26x (`U_B` ~1.04x max 1.5x, `U_A` ~1.92x max 2.5x) in ~80 us/nonce on shadow stream.
// Pre-packs all 4 16-bit SMEM basis offsets into a single `uint2` (`LDG.64`) per `k`:
//   - `.x = (p_A * 16) | ((q_A * 16) << 16)`  (relative to `U_A[warp_id]`)
//   - `.y = (p_B * 48) | ((q_B * 48) << 16)`  (relative to `U_B[warp_id]`)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void prl_compact_schedule_joint(
    const uint16_t* __restrict__ pairs_a,
    const uint32_t* __restrict__ schedule_b,
    uint32_t                     k,
    uint32_t                     batch_size,
    uint2*          __restrict__ out_schedule_joint
) {
    const uint32_t slice      = blockIdx.x;
    const uint32_t nonce_idx  = blockIdx.y;
    const uint32_t num_slices = k >> 7;
    if (slice >= num_slices || nonce_idx >= batch_size) {
        return;
    }

    const uint32_t slice_base = slice << 7;
    const uint32_t tid        = threadIdx.x; // 0..127

    __shared__ uint16_t s_pa_raw[128];
    __shared__ uint16_t s_pa[128];
    __shared__ uint16_t s_pb[128];
    __shared__ uint8_t  s_perm[128];
    __shared__ uint32_t s_ph_obj[16];
    __shared__ uint32_t s_wmax[4];
    __shared__ uint32_t s_improved;

    s_pa_raw[tid] = pairs_a[static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(k) + slice_base + tid];
    const uint32_t sb_meta = schedule_b[slice_base + tid];
    __syncthreads();

    // Align `(s_pa[t], s_pb[t])` to the exact same original `k` index `orig_t` from `schedule_b`.
    const uint32_t orig_t = sb_meta >> 16;
    s_pa[tid]   = s_pa_raw[orig_t];
    s_pb[tid]   = static_cast<uint16_t>(sb_meta & 0xFFFFu);
    s_perm[tid] = static_cast<uint8_t>(tid);
    __syncthreads();

    if (tid < 16u) {
        uint32_t ob = schedule_phase_obj_sub(s_pb, s_perm, tid, 128u, 0u);
        uint32_t oa = schedule_phase_obj_sub(s_pa, s_perm, tid, 128u, 0u);
        s_ph_obj[tid] = ob * 3u + oa;
    }
    __syncthreads();

    // Up to 3-round 128-thread parallel joint `(3 * U_B + U_A)` smooth swap polish (bijection on 0..127).
    const uint32_t my_ph = tid >> 3;
    #pragma unroll 1
    for (uint32_t round = 0u; round < 3u; ++round) {
        if (tid == 0u) {
            s_improved = 0u;
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t a = 0u; a < 128u; ++a) {
            uint32_t ph1 = a >> 3;
            uint32_t key = 0u;
            uint32_t o1  = 0u;
            uint32_t o2  = 0u;
            if (my_ph != ph1) {
                uint32_t ta = static_cast<uint32_t>(s_perm[a]);
                uint32_t tb = static_cast<uint32_t>(s_perm[tid]);
                o1 = schedule_phase_obj_sub(s_pb, s_perm, ph1, a, tb) * 3u
                   + schedule_phase_obj_sub(s_pa, s_perm, ph1, a, tb);
                o2 = schedule_phase_obj_sub(s_pb, s_perm, my_ph, tid, ta) * 3u
                   + schedule_phase_obj_sub(s_pa, s_perm, my_ph, tid, ta);
                int32_t gain = static_cast<int32_t>(s_ph_obj[ph1] + s_ph_obj[my_ph])
                             - static_cast<int32_t>(o1 + o2);
                if (gain > 0) {
                    key = (static_cast<uint32_t>(gain) << 8) | (127u - tid);
                }
            }
            uint32_t best = block128_max_u32(key, tid, s_wmax);
            if (best != 0u) {
                uint32_t best_b = 127u - (best & 255u);
                if (tid == best_b) {
                    uint8_t ta      = s_perm[a];
                    s_perm[a]       = s_perm[best_b];
                    s_perm[best_b]  = ta;
                    s_ph_obj[ph1]   = o1;
                    s_ph_obj[my_ph] = o2;
                    s_improved      = 1u;
                }
            }
            __syncthreads();
        }
        uint32_t improved = s_improved;
        __syncthreads();
        if (improved == 0u) {
            break;
        }
    }

    const uint32_t idx     = static_cast<uint32_t>(s_perm[tid]);
    const uint32_t pa_pair = static_cast<uint32_t>(s_pa[idx]);
    const uint32_t pb_pair = static_cast<uint32_t>(s_pb[idx]);
    const uint32_t pa      = pa_pair & 127u;
    const uint32_t qa      = (pa_pair >> 8) & 127u;
    const uint32_t pb      = pb_pair & 127u;
    const uint32_t qb      = (pb_pair >> 8) & 127u;
    const uint32_t sa_off  = (pa * UA_RANK_STRIDE) | ((qa * UA_RANK_STRIDE) << 16);
    const uint32_t sb_off  = (pb * UB_RANK_STRIDE) | ((qb * UB_RANK_STRIDE) << 16);

    const uint64_t dst_base = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(k + SCHED_JOINT_TAIL);
    out_schedule_joint[dst_base + slice_base + tid] = pack_u2(sa_off, sb_off);

    if (slice + 1u == num_slices && tid < SCHED_JOINT_TAIL) {
        out_schedule_joint[dst_base + k + tid] = pack_u2(0u, 0u);
    }
}

// ---------------------------------------------------------------------------
// Hot `k32` step helper (`48 x IMMA`, `8 x LDSM`, `1 x STS.128`, `7 x LDS.128`, `0` spills!):
//   - Deeply pipelined across `bar.sync 0`:
//       * `LDSM<16>(cur_B)` runs in-flight across `mma[3..5][7]` + `bar.sync 0` + `mma[0..1][0]`
//         (`220+` cycles hidden -> ZERO `finish_diff` stall before `bar.sync 0`!).
//       * `slot 0/1` executes `mma[0..3][0]` + `mma[0..3][1]` while `my_a` stays register-resident,
//         hiding `LDSM<32>(cur_B)` behind `6` full IMMAs (`192+` cycles -> ZERO post-barrier stall!).
//       * `LDG.64(nxt_s)` issued in `slot 0` is first consumed in `slot 2` (`12` IMMAs = `384+` cycles!).
//       * `LDSM(nxt_A)` issued in `slot 2` is hidden behind `7` IMMAs (`224+` cycles) -> `STS.128` in `slot 3`.
//       * `fold_24_lop3` is interleaved `2 x LOP3` per `IMMA` (eliminates 12-op `LOP3` bursts!).
//       * Stage 0 `old_jp` is prefetched in `slot 4` (`8+` IMMAs ahead of `slot 5` `STS.32` -> 0 stall!).
//   - `FOLD_MODE`: `0` = pure GEMM (Stages 1 & 2), `1` = Stage 0 (`acc[4..7]` fold + `jp` RMW),
//                  `2` = Stage 3 (`acc[0..3]` fold into `fold0, fold1`).
// ---------------------------------------------------------------------------
#if TOMINER_COMPACT128_USE_LDSM_B8
// Single-LOP3 step helper (`sm_120a`): spreads fold<k> (`12` LOP3s across `12` IMMAs) into unified `fold0`.
template <uint32_t SLOT, bool IS_INIT, uint32_t OP_IDX>
__device__ __forceinline__ void fold_24_lop3_1op(
    const int32_t acc[6][8][4], uint32_t& f0, uint32_t& f1, uint32_t& out
) {
    using tominer::mma::lop3_xor3;
    if constexpr (OP_IDX == 0u) {
        if constexpr (IS_INIT) {
            f0 = static_cast<uint32_t>(acc[0][SLOT][0]) ^ static_cast<uint32_t>(acc[0][SLOT][1]);
        } else {
            f0 = lop3_xor3(out, static_cast<uint32_t>(acc[0][SLOT][0]), static_cast<uint32_t>(acc[0][SLOT][1]));
        }
    } else if constexpr (OP_IDX == 1u) {
        f1 = lop3_xor3(static_cast<uint32_t>(acc[0][SLOT][2]), static_cast<uint32_t>(acc[0][SLOT][3]), static_cast<uint32_t>(acc[1][SLOT][0]));
    } else if constexpr (OP_IDX == 2u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[1][SLOT][1]), static_cast<uint32_t>(acc[1][SLOT][2]));
    } else if constexpr (OP_IDX == 3u) {
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[1][SLOT][3]), static_cast<uint32_t>(acc[2][SLOT][0]));
    } else if constexpr (OP_IDX == 4u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[2][SLOT][1]), static_cast<uint32_t>(acc[2][SLOT][2]));
    } else if constexpr (OP_IDX == 5u) {
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[2][SLOT][3]), static_cast<uint32_t>(acc[3][SLOT][0]));
    } else if constexpr (OP_IDX == 6u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[3][SLOT][1]), static_cast<uint32_t>(acc[3][SLOT][2]));
    } else if constexpr (OP_IDX == 7u) {
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[3][SLOT][3]), static_cast<uint32_t>(acc[4][SLOT][0]));
    } else if constexpr (OP_IDX == 8u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[4][SLOT][1]), static_cast<uint32_t>(acc[4][SLOT][2]));
    } else if constexpr (OP_IDX == 9u) {
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[4][SLOT][3]), static_cast<uint32_t>(acc[5][SLOT][0]));
    } else if constexpr (OP_IDX == 10u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[5][SLOT][1]), static_cast<uint32_t>(acc[5][SLOT][2]));
    } else {
        out = lop3_xor3(f0, f1, static_cast<uint32_t>(acc[5][SLOT][3]));
    }
}
#endif

template <uint32_t CUR_OFF, uint32_t NXT_OFF, uint32_t SCHED_OFF, uint32_t FOLD_MODE>
__device__ __forceinline__ void k32_step_1x8_t(
    int32_t  acc[6][8][4],
    uint32_t my_a[4],
    uint32_t bf01[2][2],
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3,
    uint32_t& addr_pb,
    uint32_t& addr_qb,
    uint32_t& fold0,
    uint32_t& fold1,
    uint32_t a_cur_base,
    uint32_t a_nxt_base,
    uint32_t ua_w_base,
    uint32_t ub_w_base,
    uint32_t jp_tid_base,
    uint64_t sched_gcur,
    uint32_t sl
) {
    uint32_t a_cur = a_cur_base;
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+r"(a_cur) :: "memory");
#endif
    uint32_t bf2[2], bf3[2], bf4[2], bf5[2];
    uint32_t tf0 = 0u, tf1 = 0u;
    uint32_t old_jp = 0u;
#if !TOMINER_COMPACT128_USE_LDSM_B8
    uint32_t jp_addr = 0u;
#endif

    // ── slot = 0: FIRE `IMMA[0..1][0]` IMMEDIATELY on cycle 0 after BAR.SYNC! ──
    mma_m16n8k32_s8_inplace(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], my_a[0], my_a[1], my_a[2], my_a[3], bf01[0][0], bf01[0][1]);
    uint2 nxt_s = ldg_u32x2_pinned_off<SCHED_OFF>(sched_gcur);
    uint4 af_cur = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x200u);
    mma_m16n8k32_s8_inplace(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], my_a[0], my_a[1], my_a[2], my_a[3], bf01[1][0], bf01[1][1]);
    // `p, q` from previous step's `slot 7` `LDSM<16>` have had `2 IMMAs + bar.sync + 2 IMMAs` -> 100% ready!
    finish_diff_half(bf2[0], bf3[0], p0, p1, q0, q1);
    finish_diff_half(bf2[1], bf3[1], p2, p3, q2, q3);
    // Issue `LDSM<32>(cur_B)` into `p, q` (addr_pb, addr_qb die here; hidden behind 6 full IMMAs!).
    ldsm_16x32_imm<32u>(p0, p1, p2, p3, addr_pb);
    ldsm_16x32_imm<32u>(q0, q1, q2, q3, addr_qb);
    mma_m16n8k32_s8_inplace(acc[2][0][0], acc[2][0][1], acc[2][0][2], acc[2][0][3], my_a[0], my_a[1], my_a[2], my_a[3], bf2[0], bf2[1]);
    mma_m16n8k32_s8_inplace(acc[3][0][0], acc[3][0][1], acc[3][0][2], acc[3][0][3], my_a[0], my_a[1], my_a[2], my_a[3], bf3[0], bf3[1]);

    // ── slot = 1: hide `LDSM<32>` behind 6 full IMMAs (`192+` cyc); on `sm_120a`, start unified `fold0` early ──
    mma_m16n8k32_s8_inplace(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 1u) {
        old_jp = lds_u32_imm<0u>(jp_tid_base + (((sl - 1u) & 15u) << 10));
    }
#endif
    mma_m16n8k32_s8_inplace(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    mma_m16n8k32_s8_inplace(acc[2][1][0], acc[2][1][1], acc[2][1][2], acc[2][1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
    mma_m16n8k32_s8_inplace(acc[3][1][0], acc[3][1][1], acc[3][1][2], acc[3][1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
    finish_diff_half(bf4[0], bf5[0], p0, p1, q0, q1);
    finish_diff_half(bf4[1], bf5[1], p2, p3, q2, q3);
    mma_m16n8k32_s8_inplace(acc[4][0][0], acc[4][0][1], acc[4][0][2], acc[4][0][3], my_a[0], my_a[1], my_a[2], my_a[3], bf4[0], bf4[1]);
    mma_m16n8k32_s8_inplace(acc[5][0][0], acc[5][0][1], acc[5][0][2], acc[5][0][3], my_a[0], my_a[1], my_a[2], my_a[3], bf5[0], bf5[1]);
    // `my_a` is NOW DEAD -> load `af_nxt` (slot 2) into freed regs, hidden behind `mma[4..5][1]`!
    uint4 af_nxt = lds_u32x4_pinned_imm<CUR_OFF>(a_cur ^ 0x400u);
    mma_m16n8k32_s8_inplace(acc[4][1][0], acc[4][1][1], acc[4][1][2], acc[4][1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 0u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) {
        fold0 = rotl32(old_jp, 13u) ^ fold0;
        fold_24_lop3_1op<4u, false, 0u>(acc, tf0, tf1, fold0);
    }
#endif
    mma_m16n8k32_s8_inplace(acc[5][1][0], acc[5][1][1], acc[5][1][2], acc[5][1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 1u>(acc, tf0, tf1, fold0); }
#endif

    // ── slot = 2: `nxt_s` had `12` full IMMAs (`384+` cyc -> L2-proof!) -> issue `LDSM(nxt_A)` + fold ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x600u);
    mma_m16n8k32_s8_inplace(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 2u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 2u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<0u, true, 0u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<4u, false, 0u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 3u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 3u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<0u, true, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<4u, false, 1u>(acc, tf0, tf1, fold0); }
#endif
    {
        uint32_t nxt_pa = ua_w_base + (nxt_s.x & 0xFFFFu);
        uint32_t nxt_qa = ua_w_base + (nxt_s.x >> 16);
        ldsm_16x32_imm<0u>(p0, p1, p2, p3, nxt_pa);
        ldsm_16x32_imm<0u>(q0, q1, q2, q3, nxt_qa);
    }
    mma_m16n8k32_s8_inplace(acc[2][2][0], acc[2][2][1], acc[2][2][2], acc[2][2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 4u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 4u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<0u, true, 2u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<4u, false, 2u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[3][2][0], acc[3][2][1], acc[3][2][2], acc[3][2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 5u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 5u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<0u, true, 3u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<4u, false, 3u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[4][2][0], acc[4][2][1], acc[4][2][2], acc[4][2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 6u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 6u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<0u, true, 4u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<4u, false, 4u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[5][2][0], acc[5][2][1], acc[5][2][2], acc[5][2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 7u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 7u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<0u, true, 5u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<4u, false, 5u>(acc, tf0, tf1, fold0); }
#endif

    // ── slot = 3: `LDSM(nxt_A)` hidden behind 7 full IMMAs -> `finish_diff(my_a)` + `STS(nxt_A)` + fold ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x800u);
    mma_m16n8k32_s8_inplace(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 8u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 8u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, true, 0u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 0u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 9u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 9u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, true, 1u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 1u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[2][3][0], acc[2][3][1], acc[2][3][2], acc[2][3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 10u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 10u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, true, 2u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 2u>(acc, tf0, tf1, fold1); }
#endif
    finish_diff_half(my_a[0], my_a[1], p0, p1, q0, q1);
    mma_m16n8k32_s8_inplace(acc[3][3][0], acc[3][3][1], acc[3][3][2], acc[3][3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<0u, true, 11u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<4u, false, 11u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, true, 3u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 3u>(acc, tf0, tf1, fold1); }
#endif
    finish_diff_half(my_a[2], my_a[3], p2, p3, q2, q3);
    mma_m16n8k32_s8_inplace(acc[4][3][0], acc[4][3][1], acc[4][3][2], acc[4][3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
    sts_u32x4_imm<NXT_OFF>(a_nxt_base, my_a[0], my_a[1], my_a[2], my_a[3]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<1u, false, 0u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<5u, false, 0u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, true, 4u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 4u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[5][3][0], acc[5][3][1], acc[5][3][2], acc[5][3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_1op<1u, false, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_1op<5u, false, 1u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, true, 5u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 5u>(acc, tf0, tf1, fold1); }
#endif

    // ── slot = 4: interleaved fold (+ `!LDSM_B8` Stage 0 `old_jp` prefetch) ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xA00u);
    mma_m16n8k32_s8_inplace(acc[0][4][0], acc[0][4][1], acc[0][4][2], acc[0][4][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, false, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 1u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 1u) {
        jp_addr = jp_tid_base + (((sl - 1u) & 15u) << 10);
        old_jp  = lds_u32_imm<0u>(jp_addr);
    }
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 0u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 0u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[1][4][0], acc[1][4][1], acc[1][4][2], acc[1][4][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, false, 2u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 2u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 1u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[2][4][0], acc[2][4][1], acc[2][4][2], acc[2][4][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, false, 3u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 3u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 2u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 2u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[3][4][0], acc[3][4][1], acc[3][4][2], acc[3][4][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, false, 4u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 4u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 3u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 3u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[4][4][0], acc[4][4][1], acc[4][4][2], acc[4][4][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<1u, false, 5u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<5u, false, 5u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 4u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 4u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[5][4][0], acc[5][4][1], acc[5][4][2], acc[5][4][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 0u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 0u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 5u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 5u>(acc, tf0, tf1, fold0); }
#endif

    // ── slot = 5: interleaved fold (+ `!LDSM_B8` Stage 0 zero-stall `jp` STS) ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xC00u);
    mma_m16n8k32_s8_inplace(acc[0][5][0], acc[0][5][1], acc[0][5][2], acc[0][5][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 1u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 0u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 0u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[1][5][0], acc[1][5][1], acc[1][5][2], acc[1][5][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 2u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 2u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 1u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 1u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[2][5][0], acc[2][5][1], acc[2][5][2], acc[2][5][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 3u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 3u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 2u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 2u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[3][5][0], acc[3][5][1], acc[3][5][2], acc[3][5][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 4u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 4u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 3u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 3u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[4][5][0], acc[4][5][1], acc[4][5][2], acc[4][5][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<2u, false, 5u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<6u, false, 5u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 4u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 4u>(acc, tf0, tf1, fold1); }
#endif
    mma_m16n8k32_s8_inplace(acc[5][5][0], acc[5][5][1], acc[5][5][2], acc[5][5][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 0u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 0u>(acc, tf0, tf1, fold0); }
#else
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 5u>(acc, tf0, tf1, fold1); }
    else if constexpr (FOLD_MODE == 1u) {
        fold_24_lop3_step<7u, false, 5u>(acc, tf0, tf1, fold1);
        sts_u32_imm<0u>(jp_addr, lop3_xor3(rotl32(old_jp, 13u), fold0, fold1));
    }
#endif

    // ── slot = 6: finish all 6 IMMAs so `af_6` DIES BEFORE `LDSM(nxt_B, 0)` (-4 peak GPRs!) ──
    af_cur = af_nxt;
#if !TOMINER_COMPACT128_USE_LDSM_B8
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xE00u);
#endif
    mma_m16n8k32_s8_inplace(acc[0][6][0], acc[0][6][1], acc[0][6][2], acc[0][6][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 1u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 1u>(acc, tf0, tf1, fold0); }
    else { af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xE00u); }
#endif
    mma_m16n8k32_s8_inplace(acc[1][6][0], acc[1][6][1], acc[1][6][2], acc[1][6][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 2u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 2u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[2][6][0], acc[2][6][1], acc[2][6][2], acc[2][6][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 3u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 3u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[3][6][0], acc[3][6][1], acc[3][6][2], acc[3][6][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) { fold_24_lop3_step<3u, false, 4u>(acc, tf0, tf1, fold0); }
    else if constexpr (FOLD_MODE == 1u) { fold_24_lop3_step<7u, false, 4u>(acc, tf0, tf1, fold0); }
#endif
    mma_m16n8k32_s8_inplace(acc[4][6][0], acc[4][6][1], acc[4][6][2], acc[4][6][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
#if TOMINER_COMPACT128_USE_LDSM_B8
    if constexpr (FOLD_MODE == 2u) {
        fold_24_lop3_step<3u, false, 5u>(acc, tf0, tf1, fold0);
        af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xE00u);
    } else if constexpr (FOLD_MODE == 1u) {
        fold_24_lop3_step<7u, false, 5u>(acc, tf0, tf1, fold0);
        sts_u32_imm<0u>(jp_tid_base + (((sl - 1u) & 15u) << 10), fold0);
        af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xE00u);
    }
#endif
    mma_m16n8k32_s8_inplace(acc[5][6][0], acc[5][6][1], acc[5][6][2], acc[5][6][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);

    // ── slot = 7: `af_6` dead -> `LDSM(nxt_B, 0)` hidden behind 4 IMMAs (`bf4,5,0,1`), then `LDSM(16)` IN-FLIGHT across `mma[2..3][7]` + `bar.sync 0`! ──
    addr_pb = ub_w_base + (nxt_s.y & 0xFFFFu);
    addr_qb = ub_w_base + (nxt_s.y >> 16);
    ldsm_16x32_imm<0u>(p0, p1, p2, p3, addr_pb);
    ldsm_16x32_imm<0u>(q0, q1, q2, q3, addr_qb);
    af_cur = af_nxt;
    mma_m16n8k32_s8_inplace(acc[4][7][0], acc[4][7][1], acc[4][7][2], acc[4][7][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf4[0], bf4[1]);
    mma_m16n8k32_s8_inplace(acc[5][7][0], acc[5][7][1], acc[5][7][2], acc[5][7][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf5[0], bf5[1]);
    mma_m16n8k32_s8_inplace(acc[0][7][0], acc[0][7][1], acc[0][7][2], acc[0][7][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_m16n8k32_s8_inplace(acc[1][7][0], acc[1][7][1], acc[1][7][2], acc[1][7][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    finish_diff_half(bf01[0][0], bf01[1][0], p0, p1, q0, q1);
    finish_diff_half(bf01[0][1], bf01[1][1], p2, p3, q2, q3);
    ldsm_16x32_imm<16u>(p0, p1, p2, p3, addr_pb);
    ldsm_16x32_imm<16u>(q0, q1, q2, q3, addr_qb);
    mma_m16n8k32_s8_inplace(acc[2][7][0], acc[2][7][1], acc[2][7][2], acc[2][7][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf2[0], bf2[1]);
    mma_m16n8k32_s8_inplace(acc[3][7][0], acc[3][7][1], acc[3][7][2], acc[3][7][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf3[0], bf3[1]);
#if defined(__CUDA_ARCH__)
    asm volatile("" ::: "memory");
#endif
}

// Kernel 7: `prl_compact_gemm_jackpot`
// Persistent-CTA `128 x 384` `1 x 8`-warp Tensor Core NoisyGEMM + Jackpot kernel.
// Launch: `__launch_bounds__(256, 1)`, dynamic SMEM `94,336 B` (`0x17080`: `90,240 B` payload +
// `4,096 B` upward 4 KiB-alignment slack for Blackwell `sm_120`, where `dyn_smem` starts at `0x0400`).
// Arg 2 (`pairs_a_raw`) receives `schedule_joint` (`const uint2*`, stride `(k + 32)` `uint2`/nonce).
// Arg 3 (`pairs_b_raw`) is retained in the 21-arg ABI for compatibility (unused; encoded in arg 2).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 1)
void prl_compact_gemm_jackpot(
    const int8_t*   __restrict__ u_a,
    const int8_t*   __restrict__ u_b,
    const uint32_t* __restrict__ pairs_a_raw,
    const uint32_t* __restrict__ /*pairs_b_raw*/,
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

    // Align logical SMEM base up to a 4 KiB (`0x1000`) boundary so bits `9..11` of `a_my_base`
    // strictly equal `warp_id` on every GPU architecture (on Blackwell `sm_120`, the driver
    // reserves `0x0400` B before `dyn_smem`, so raw `cvta.to.shared(dyn_smem)` is only 1 KiB-aligned).
    // Worst-case upward shift is `4080 B <= SMEM_ALIGN_PAD_BYTES (4096 B)`.
    uint32_t init_tid = read_tid_pinned();
    const uint32_t init_smem = (smem_ptr_to_u32(dyn_smem) + 0xFFFu) & ~0xFFFu;
    const uint32_t nb_stride      = batch_size * m_blk_count;
    const uint32_t total_work     = n_blk_count * nb_stride;
    const uint32_t q              = total_work / gridDim.x;
    const uint32_t r              = total_work - q * gridDim.x;
    const uint32_t w_start        = blockIdx.x * q + ((blockIdx.x < r) ? blockIdx.x : r);
    const uint32_t w_end          = w_start + q + ((blockIdx.x < r) ? 1u : 0u);
    if (init_tid < 8u) {
        sts_u32_imm<SMEM_META_OFF + 32u>(init_smem + (init_tid << 2), bound_le_words[init_tid]);
    }
    if (init_tid == 0u) {
        // Track previously loaded `n_blk` at `+80` (`U_B` reuse) and per-CTA slice end `w_end` at `+84`.
        sts_u32_imm<SMEM_META_OFF + 80u>(init_smem, 0xFFFFFFFFu);
        sts_u32_imm<SMEM_META_OFF + 84u>(init_smem, w_end);
    }
    __syncthreads();
    if (w_start >= w_end) {
        return;
    }

    // Precompute ONLY the 4 inner-loop SMEM bases (zero live-through `tid`/`smem_base` across inner loop!).
    const uint32_t init_warp   = init_tid >> 5;
    const uint32_t init_lane   = init_tid & 31u;
    const uint32_t a_my_base   = init_smem + SMEM_ASTAGE0_OFF + (init_warp << 9) + (init_lane << 4);
    const uint32_t ua_w_base   = init_smem + SMEM_UA_OFF + init_warp * UA_WARP_STRIDE;
    const uint32_t ub_w_base   = init_smem + SMEM_UB_OFF + init_warp * UB_WARP_STRIDE;
    const uint32_t jp_tid_base = init_smem + SMEM_JP_OFF + (init_tid << 2);

    const uint32_t num_slices     = k >> 7;
    const uint32_t total_m_blks   = search_m >> 7;

    const uint64_t sched_joint_gaddr  = gmem_ptr_to_u64(pairs_a_raw);
    const uint64_t nonce_sched_stride = static_cast<uint64_t>(k + SCHED_JOINT_TAIL);

    for (uint32_t work_idx = w_start; ; ) {
        // Recover `cur_tid` and `cur_smem` locally from `a_my_base` so neither stays live across the inner loop!
        uint32_t cur_tid  = read_tid_pinned();
        uint32_t cur_base = a_my_base;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(cur_base));
#endif
        uint32_t cur_smem = (cur_base & ~0xFFFu) - SMEM_ASTAGE0_OFF;

        if (cancel_epoch_ptr != nullptr) {
            uint32_t cancel_local = 0u;
            if (cur_tid == 0u) {
                cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
            }
            if (syncthreads_or_u32(cancel_local) != 0u) {
                return;
            }
        }

        uint32_t n_local   = work_idx / nb_stride;
        uint32_t rem       = work_idx - n_local * nb_stride;
        uint32_t nonce_idx = rem / m_blk_count;
        uint32_t m_local   = rem - nonce_idx * m_blk_count;
        uint32_t m_blk     = m_blk_start + m_local;
        uint32_t n_blk     = n_blk_start + n_local;
        uint32_t prev_n_blk = lds_u32_imm<SMEM_META_OFF + 80u>(cur_smem);

        // Stash `(nonce_idx, m_blk, n_blk, work_idx)` in SMEM metadata (`+0x40..+0x4F`) so
        // epilogue indices stay 0-register-cost across the entire 4-stage inner GEMM loop!
        if (cur_tid < 8u) {
            sts_u32_imm<SMEM_META_OFF>(cur_smem + (cur_tid << 2), a_noise_seeds_words[(nonce_idx << 3) + cur_tid]);
        }
        if (cur_tid == 0u) {
            sts_u32_imm<SMEM_META_OFF + 64u>(cur_smem, nonce_idx);
            sts_u32_imm<SMEM_META_OFF + 68u>(cur_smem, m_blk);
            sts_u32_imm<SMEM_META_OFF + 72u>(cur_smem, n_blk);
            sts_u32_imm<SMEM_META_OFF + 76u>(cur_smem, work_idx);
        }

        // Async 1-to-1 linear load of `U_A` (`16 KiB` = 4 uint4/th) + `U_B` (`48 KiB` = 12 uint4/th when `n_blk` changed).
        {
            uint32_t cp_tid = cur_tid;
            uint32_t cp_dst_base = cur_smem + (cp_tid << 4);
            uint64_t mb_lin = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(total_m_blks)
                + static_cast<uint64_t>(m_blk);
            const uint4* g_ua = reinterpret_cast<const uint4*>(u_a) + (mb_lin << 10) + cp_tid;
            cp_async_cg_16b_u32_imm<SMEM_UA_OFF + 0x0000u>(cp_dst_base, g_ua + 0u);
            cp_async_cg_16b_u32_imm<SMEM_UA_OFF + 0x1000u>(cp_dst_base, g_ua + 256u);
            cp_async_cg_16b_u32_imm<SMEM_UA_OFF + 0x2000u>(cp_dst_base, g_ua + 512u);
            cp_async_cg_16b_u32_imm<SMEM_UA_OFF + 0x3000u>(cp_dst_base, g_ua + 768u);

            if (n_blk != prev_n_blk) {
                const uint4* g_ub = reinterpret_cast<const uint4*>(u_b)
                    + static_cast<uint64_t>(n_blk) * 3072ull + cp_tid;
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x0000u>(cp_dst_base, g_ub + 0u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x1000u>(cp_dst_base, g_ub + 256u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x2000u>(cp_dst_base, g_ub + 512u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x3000u>(cp_dst_base, g_ub + 768u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x4000u>(cp_dst_base, g_ub + 1024u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x5000u>(cp_dst_base, g_ub + 1280u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x6000u>(cp_dst_base, g_ub + 1536u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x7000u>(cp_dst_base, g_ub + 1792u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x8000u>(cp_dst_base, g_ub + 2048u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0x9000u>(cp_dst_base, g_ub + 2304u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0xA000u>(cp_dst_base, g_ub + 2560u);
                cp_async_cg_16b_u32_imm<SMEM_UB_OFF + 0xB000u>(cp_dst_base, g_ub + 2816u);
            }
            cp_async_commit();
        }

        // Zero SMEM `jp[0..15]` and register `acc[6][8][4]` while `cp.async` is in flight!
        sts_u32_imm< 0u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 1u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 2u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 3u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 4u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 5u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 6u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 7u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 8u << 10>(jp_tid_base, 0u);
        sts_u32_imm< 9u << 10>(jp_tid_base, 0u);
        sts_u32_imm<10u << 10>(jp_tid_base, 0u);
        sts_u32_imm<11u << 10>(jp_tid_base, 0u);
        sts_u32_imm<12u << 10>(jp_tid_base, 0u);
        sts_u32_imm<13u << 10>(jp_tid_base, 0u);
        sts_u32_imm<14u << 10>(jp_tid_base, 0u);
        sts_u32_imm<15u << 10>(jp_tid_base, 0u);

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

        cp_async_wait_group<0>();
        __syncthreads();
        if (cur_tid == 0u) {
            // Update `prev_n_blk` only after all 256 threads have finished reading it above.
            sts_u32_imm<SMEM_META_OFF + 80u>(cur_smem, n_blk);
        }

        uint32_t cur_lane = cur_tid & 31u;
        uint64_t sched_gcur = sched_joint_gaddr
            + ((static_cast<uint64_t>(nonce_idx) * nonce_sched_stride + static_cast<uint64_t>(cur_lane)) << 3);
        uint32_t my_a[4];
        uint32_t bf01[2][2];
        uint32_t p0, p1, p2, p3;
        uint32_t q0, q1, q2, q3;
        uint32_t addr_pb, addr_qb;
        {
            uint2 s0 = ldg_u32x2_pinned_off<0u>(sched_gcur);
            uint32_t pa_addr = ua_w_base + (s0.x & 0xFFFFu);
            uint32_t qa_addr = ua_w_base + (s0.x >> 16);
            ldsm_16x32_imm<0u>(p0, p1, p2, p3, pa_addr);
            ldsm_16x32_imm<0u>(q0, q1, q2, q3, qa_addr);
            finish_diff_16x32(my_a[0], my_a[1], my_a[2], my_a[3], p0, p1, p2, p3, q0, q1, q2, q3);
            sts_u32x4_imm<0x0000u>(a_my_base, my_a[0], my_a[1], my_a[2], my_a[3]);

            addr_pb = ub_w_base + (s0.y & 0xFFFFu);
            addr_qb = ub_w_base + (s0.y >> 16);
            ldsm_16x32_imm<0u>(p0, p1, p2, p3, addr_pb);
            ldsm_16x32_imm<0u>(q0, q1, q2, q3, addr_qb);
            finish_diff_16x32(bf01[0][0], bf01[1][0], bf01[0][1], bf01[1][1], p0, p1, p2, p3, q0, q1, q2, q3);
            // Launch `LDSM<16>` IN-FLIGHT across the prologue barrier (matches steady-state loop invariant!).
            ldsm_16x32_imm<16u>(p0, p1, p2, p3, addr_pb);
            ldsm_16x32_imm<16u>(q0, q1, q2, q3, addr_qb);
        }
        sched_gcur += 256ull;
        __syncthreads();

        uint32_t fold0 = 0u;
        uint32_t fold1 = 0u;
        #pragma unroll 1
        for (uint32_t sl = 0u; sl < num_slices; ++sl) {
            // Stage 0: A_stage[0] -> [1], compile-time immediates + interleaved acc[4..7] fold + jp RMW
            k32_step_1x8_t<0x0000u, 0x1000u, 0u, 1u>(
                acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb, fold0, fold1,
                a_my_base, a_my_base, ua_w_base, ub_w_base, jp_tid_base, sched_gcur, sl
            );
            __syncthreads();

            // Stages 1 & 2: pure GEMM (`#pragma unroll 1` 2-iter loop keeps ptxas live ranges compact -> 0 spills!)
#if TOMINER_COMPACT128_USE_LDSM_B8
            uint32_t cur_a = a_my_base + 0x1000u;
            uint32_t nxt_a = a_my_base;
            uint64_t g_mid = sched_gcur + 256ull;
            #pragma unroll 1
            for (uint32_t st = 0u; st < 2u; ++st) {
                k32_step_1x8_t<0x0000u, 0x0000u, 0u, 0u>(
                    acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb, fold0, fold1,
                    cur_a, nxt_a, ua_w_base, ub_w_base, jp_tid_base, g_mid, sl
                );
                uint32_t tmp_a = cur_a; cur_a = nxt_a; nxt_a = tmp_a;
                g_mid += 256ull;
                __syncthreads();
            }
#else
            #pragma unroll 1
            for (uint32_t st = 0u; st < 2u; ++st) {
                uint32_t cur_a = a_my_base + (st ? 0u : 0x1000u);
                uint32_t nxt_a = a_my_base + (st ? 0x1000u : 0u);
                k32_step_1x8_t<0x0000u, 0x0000u, 0u, 0u>(
                    acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb, fold0, fold1,
                    cur_a, nxt_a, ua_w_base, ub_w_base, jp_tid_base, sched_gcur + (st ? 512ull : 256ull), sl
                );
                __syncthreads();
            }
#endif

            // Stage 3: A_stage[1] -> [0], compile-time immediates + interleaved acc[0..3] fold
            k32_step_1x8_t<0x1000u, 0x0000u, 768u, 2u>(
                acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb, fold0, fold1,
                a_my_base, a_my_base, ua_w_base, ub_w_base, jp_tid_base, sched_gcur, sl
            );
            sched_gcur += 1024ull;
            __syncthreads();
        }

        // Flush final slice's acc[4..7] fold + jp[(num_slices - 1) & 15]
        {
            uint32_t jp_ep = jp_tid_base;
            uint32_t sl_ep = num_slices;
#if defined(__CUDA_ARCH__)
            asm volatile("" : "+r"(jp_ep), "+r"(sl_ep));
#endif
            uint32_t last_jp_addr = jp_ep + (((sl_ep - 1u) & 15u) << 10);
            uint32_t old_jp = lds_u32_imm<0u>(last_jp_addr);
#if TOMINER_COMPACT128_USE_LDSM_B8
            fold0 = fold_24_lop3_acc<4u>(acc, rotl32(old_jp, 13u) ^ fold0);
            fold0 = fold_24_lop3_acc<5u>(acc, fold0);
            fold0 = fold_24_lop3_acc<6u>(acc, fold0);
            fold0 = fold_24_lop3_acc<7u>(acc, fold0);
            sts_u32_imm<0u>(last_jp_addr, fold0);
#else
            fold0 = fold_24_lop3_acc<4u>(acc, fold0);
            fold1 = fold_24_lop3_acc<5u>(acc, fold1);
            fold0 = fold_24_lop3_acc<6u>(acc, fold0);
            fold1 = fold_24_lop3_acc<7u>(acc, fold1);
            sts_u32_imm<0u>(last_jp_addr, lop3_xor3(rotl32(old_jp, 13u), fold0, fold1));
#endif
        }

        // Recover epilogue SMEM base from `a_my_base` (0 live-through regs across inner loop!).
        uint32_t ep_a_base = a_my_base;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(ep_a_base));
#endif
        uint32_t ep_smem      = (ep_a_base & ~0xFFFu) - SMEM_ASTAGE0_OFF;
        uint32_t ep_nonce_idx = lds_u32_imm<SMEM_META_OFF + 64u>(ep_smem);
        uint32_t ep_m_blk     = lds_u32_imm<SMEM_META_OFF + 68u>(ep_smem);
        uint32_t ep_n_blk     = lds_u32_imm<SMEM_META_OFF + 72u>(ep_smem);
        uint32_t ep_tid       = read_tid_pinned();
        uint32_t ep_warp      = ep_tid >> 5;
        uint32_t ep_lane      = ep_tid & 31u;
        uint32_t ep_group     = ep_lane >> 2;
        uint32_t ep_tig       = ep_lane & 3u;
        uint32_t tile_row = ep_m_blk * CTA_M + ((ep_group >> 2) << 4) + ((ep_group & 3u) << 1);
        uint32_t tile_col = ep_n_blk * CTA_N + (ep_warp << 3) + (ep_tig << 1);
        if (tile_row + 105u < search_m && tile_col + 321u < n) {
            uint32_t seed_a[8];
            uint32_t bound_le[8];
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                seed_a[i]   = lds_u32_imm<SMEM_META_OFF>(ep_smem + (i << 2));
                bound_le[i] = lds_u32_imm<SMEM_META_OFF + 32u>(ep_smem + (i << 2));
            }
            uint32_t jp0  = lds_u32_imm< 0u << 10>(jp_tid_base);
            uint32_t jp1  = lds_u32_imm< 1u << 10>(jp_tid_base);
            uint32_t jp2  = lds_u32_imm< 2u << 10>(jp_tid_base);
            uint32_t jp3  = lds_u32_imm< 3u << 10>(jp_tid_base);
            uint32_t jp4  = lds_u32_imm< 4u << 10>(jp_tid_base);
            uint32_t jp5  = lds_u32_imm< 5u << 10>(jp_tid_base);
            uint32_t jp6  = lds_u32_imm< 6u << 10>(jp_tid_base);
            uint32_t jp7  = lds_u32_imm< 7u << 10>(jp_tid_base);
            uint32_t jp8  = lds_u32_imm< 8u << 10>(jp_tid_base);
            uint32_t jp9  = lds_u32_imm< 9u << 10>(jp_tid_base);
            uint32_t jp10 = lds_u32_imm<10u << 10>(jp_tid_base);
            uint32_t jp11 = lds_u32_imm<11u << 10>(jp_tid_base);
            uint32_t jp12 = lds_u32_imm<12u << 10>(jp_tid_base);
            uint32_t jp13 = lds_u32_imm<13u << 10>(jp_tid_base);
            uint32_t jp14 = lds_u32_imm<14u << 10>(jp_tid_base);
            uint32_t jp15 = lds_u32_imm<15u << 10>(jp_tid_base);

            uint32_t hash_words[8];
            blake3_keyed_64b_const_iv(
                seed_a,
                jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7,
                jp8, jp9, jp10, jp11, jp12, jp13, jp14, jp15,
                hash_words
            );
            if (meets_bound_le(hash_words, bound_le)) {
                const uint64_t* ep_nonces = nonces;
                HitRecord* ep_ring = hit_ring;
                uint32_t* ep_hcnt = hit_count_ptr;
#if defined(__CUDA_ARCH__)
                asm volatile("" : "+l"(ep_nonces), "+l"(ep_ring), "+l"(ep_hcnt));
#endif
                uint32_t slot = atomicAdd(ep_hcnt, 1u);
                if (slot < hit_ring_cap) {
                    HitRecord& rec = ep_ring[slot];
                    rec.nonce    = ep_nonces[ep_nonce_idx];
                    rec.tile_row = tile_row;
                    rec.tile_col = tile_col;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        store_le32(rec.ticket_digest + (i << 2), hash_words[i]);
                    }
                    rec.sample_words[0] = static_cast<int32_t>(jp0);
                    rec.sample_words[1] = static_cast<int32_t>(jp1);
                    rec.sample_words[2] = static_cast<int32_t>(jp2);
                    rec.sample_words[3] = static_cast<int32_t>(jp3);
                    rec.sample_words[4] = static_cast<int32_t>(jp4);
                    rec.sample_words[5] = static_cast<int32_t>(jp5);
                    rec.sample_words[6] = static_cast<int32_t>(jp6);
                    rec.sample_words[7] = static_cast<int32_t>(jp7);
                    rec.job_gen = job_gen;
                    rec._pad    = 0ull;
                }
            }
        }
        uint32_t next_work = lds_u32_imm<SMEM_META_OFF + 76u>(ep_smem) + 1u;
        uint32_t ep_w_end  = lds_u32_imm<SMEM_META_OFF + 84u>(ep_smem);
        __syncthreads();
        if (next_work >= ep_w_end) {
            break;
        }
        work_idx = next_work;
    }
}
