// Turing (`sm_75`) `compact128` 1x8-Warp Rank-128 Basis-Resident CUDA Suite.
// Targets NVIDIA Turing Tensor Core GPUs (`sm_75`, `compute_75` PTX) with exact bit-for-bit
// parity against `crates/tominer-pearl/src/pow_ref.rs` (`base_fill = +63`, strided `16x8` tile).
//
// Architecture (`1 x 8` warps = `128 M x 32 N` per warp, `128 x 256` CTA, `57,472 B` SMEM used,
// `61,440 B` = `60 KiB` dynamic SMEM launch within Turing's `64 KiB` opt-in cap):
//   - Constant `+63` (`0x3F`) base matrices collapse `(63 + U[p] - U[q]) in [0, 126]` across
//     4 packed bytes into ONE `IADD3`: `(vp + 0x3F3F3F3Fu) - vq`.
//   - Zero-conflict planar private-warp SMEM basis slabs (`stride = 16 B`, `gcd(1, 8) = 1`):
//       * `U_B_plane0[8 warps][128 rank][16 B]` (`16 KiB`, `bn = 0..1`)
//       * `U_B_plane1[8 warps][128 rank][16 B]` (`16 KiB`, `bn = 2..3`, free `+0x4000` LDSM offset)
//       * `U_A[8 am][128 rank][16 B]`           (`16 KiB`, exact `strided_16_rows()`)
//   - Direct-in-register `B` regeneration (`0 x STS` for `B`): 4 `ldmatrix.m8n8.x4.trans.b16`
//     into `bf01[2][2]` + `bf23[2][2]` (`k=0..15` and `k=16..31`), 8-colored by `schedule_b`/`joint`.
//   - `A`-only ping-pong staging (`2 x 4 KiB = 8 KiB`): each warp regenerates its `16 x 32` strip
//     (`am = warp_id`) via 2 `ldmatrix`, writes `1 x STS.128`, keeps `my_a`, and reads the other
//     7 strips via `7 x LDS.128` (`warp_id ^ 1..7`, 0-way bank conflict).
//   - `128` `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` instructions per `k = 32` step;
//     `jp0..jp15` stays 100% register-resident via circular 16-reg shift per slice (`0` spills!).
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

namespace {

static constexpr uint32_t SM75_CTA_M           = 128u;
static constexpr uint32_t SM75_CTA_N           = 256u;
static constexpr uint32_t SM75_UB_RANK_STRIDE  = 16u;
static constexpr uint32_t SM75_UB_WARP_STRIDE  = 2048u;  // 128 * 16
static constexpr uint32_t SM75_UB_PLANE_STRIDE = 0x4000u; // 16 KiB

// Dynamic SMEM map (`57,472 B` = `0xE080` payload; host launches with `61,440 B` = `60 KiB` cap):
//   [0x0000 .. 0x4000)  16 KiB  U_B plane 0 (`bn = 0..1`)
//   [0x4000 .. 0x8000)  16 KiB  U_B plane 1 (`bn = 2..3`)
//   [0x8000 .. 0xC000)  16 KiB  U_A (`am = 0..7`)
//   [0xC000 .. 0xD000)   4 KiB  A_stage[0]
//   [0xD000 .. 0xE000)   4 KiB  A_stage[1]
//   [0xE000 .. 0xE080) 128 B    META (`seed_a[8]`, `bound_le[8]`, indices, `prev_n_blk`, `w_end`)
static constexpr uint32_t SM75_UB0_OFF     = 0x0000u;
static constexpr uint32_t SM75_UA_OFF      = 0x8000u;
static constexpr uint32_t SM75_ASTAGE0_OFF = 0xC000u;
static constexpr uint32_t SM75_META_OFF    = 0xE000u;

__device__ __forceinline__ void blake3_keyed_64b_const_iv_sm75(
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

__device__ __forceinline__ uint32_t sm75_schedule_phase_obj_sub(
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
    uint32_t mp = 0u, mq = 0u, sq = 0u;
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

__device__ __forceinline__ uint32_t sm75_block128_max_u32(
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

// Emits 4 `m8n8k16` MMAs (k=0..15 + k=16..31, lo + hi 8-row halves) for one `(bn, slot)`.
__device__ __forceinline__ void mma_16x8x32_via_m8n8k16(
    int32_t  acc4[4],
    uint32_t a_lo_k0, uint32_t a_hi_k0, uint32_t a_lo_k1, uint32_t a_hi_k1,
    uint32_t b_k0, uint32_t b_k1
) {
    mma_m8n8k16_s8_inplace(acc4[0], acc4[1], a_lo_k0, b_k0);
    mma_m8n8k16_s8_inplace(acc4[2], acc4[3], a_hi_k0, b_k0);
    mma_m8n8k16_s8_inplace(acc4[0], acc4[1], a_lo_k1, b_k1);
    mma_m8n8k16_s8_inplace(acc4[2], acc4[3], a_hi_k1, b_k1);
}

// Folds all 16 words of one `am` slot (`acc[0..3][SLOT][0..3]`) into `running` via `lop3_xor3`.
template <uint32_t SLOT>
__device__ __forceinline__ uint32_t fold_16_lop3(const int32_t acc[4][8][4], uint32_t running) {
    uint32_t f0 = lop3_xor3(running, static_cast<uint32_t>(acc[0][SLOT][0]), static_cast<uint32_t>(acc[0][SLOT][1]));
    uint32_t f1 = lop3_xor3(static_cast<uint32_t>(acc[0][SLOT][2]), static_cast<uint32_t>(acc[0][SLOT][3]), static_cast<uint32_t>(acc[1][SLOT][0]));
    f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[1][SLOT][1]), static_cast<uint32_t>(acc[1][SLOT][2]));
    f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[1][SLOT][3]), static_cast<uint32_t>(acc[2][SLOT][0]));
    f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[2][SLOT][1]), static_cast<uint32_t>(acc[2][SLOT][2]));
    f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[2][SLOT][3]), static_cast<uint32_t>(acc[3][SLOT][0]));
    f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[3][SLOT][1]), static_cast<uint32_t>(acc[3][SLOT][2]));
    return lop3_xor3(f0, f1, static_cast<uint32_t>(acc[3][SLOT][3]));
}

template <uint32_t CUR_OFF, uint32_t NXT_OFF, uint32_t SCHED_OFF>
__device__ __forceinline__ void k32_step_sm75_t(
    int32_t  acc[4][8][4],
    uint32_t my_a[4],
    uint32_t bf01[2][2],
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3,
    uint32_t& addr_pb,
    uint32_t& addr_qb,
    uint32_t a_my_base,
    uint32_t ua_w_base,
    uint32_t ub_w_base,
    uint64_t sched_gcur
) {
    uint32_t a_cur = a_my_base;
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+r"(a_cur) :: "memory");
#endif
    uint32_t bf23[2][2];

    // ── slot = 0: fire `bf01` IMMAs immediately while finishing `bf23` and loading `nxt_s` ──
    mma_16x8x32_via_m8n8k16(acc[0][0], my_a[0], my_a[1], my_a[2], my_a[3], bf01[0][0], bf01[0][1]);
    uint2 nxt_s  = ldg_u32x2_pinned_off<SCHED_OFF>(sched_gcur);
    uint4 af_cur = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x200u);
    mma_16x8x32_via_m8n8k16(acc[1][0], my_a[0], my_a[1], my_a[2], my_a[3], bf01[1][0], bf01[1][1]);
    finish_diff_half(bf23[0][0], bf23[1][0], p0, p1, q0, q1);
    finish_diff_half(bf23[0][1], bf23[1][1], p2, p3, q2, q3);
    mma_16x8x32_via_m8n8k16(acc[2][0], my_a[0], my_a[1], my_a[2], my_a[3], bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][0], my_a[0], my_a[1], my_a[2], my_a[3], bf23[1][0], bf23[1][1]);

    // ── slot = 1: issue `LDSM(nxt_A)` hidden behind 16 IMMAs ──
    uint4 af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x400u);
    {
        uint32_t nxt_pa = ua_w_base + (nxt_s.x & 0xFFFFu);
        uint32_t nxt_qa = ua_w_base + (nxt_s.x >> 16);
        ldmatrix_x4_trans_smem_imm<0u>(p0, p1, p2, p3, nxt_pa);
        ldmatrix_x4_trans_smem_imm<0u>(q0, q1, q2, q3, nxt_qa);
    }
    mma_16x8x32_via_m8n8k16(acc[0][1], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_16x8x32_via_m8n8k16(acc[1][1], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    mma_16x8x32_via_m8n8k16(acc[2][1], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][1], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);

    // ── slot = 2: finish next step's `my_a` + `STS.128` into `A_stage[NXT]` (hidden behind 80 IMMAs!) ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x600u);
    mma_16x8x32_via_m8n8k16(acc[0][2], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    finish_diff_half(my_a[0], my_a[1], p0, p1, q0, q1);
    mma_16x8x32_via_m8n8k16(acc[1][2], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    finish_diff_half(my_a[2], my_a[3], p2, p3, q2, q3);
    mma_16x8x32_via_m8n8k16(acc[2][2], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    sts_u32x4_imm<NXT_OFF>(a_cur, my_a[0], my_a[1], my_a[2], my_a[3]);
    mma_16x8x32_via_m8n8k16(acc[3][2], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);

    // ── slot = 3 ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0x800u);
    mma_16x8x32_via_m8n8k16(acc[0][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_16x8x32_via_m8n8k16(acc[1][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    mma_16x8x32_via_m8n8k16(acc[2][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][3], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);

    // ── slot = 4 ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xA00u);
    mma_16x8x32_via_m8n8k16(acc[0][4], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_16x8x32_via_m8n8k16(acc[1][4], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    mma_16x8x32_via_m8n8k16(acc[2][4], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][4], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);

    // ── slot = 5 ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xC00u);
    mma_16x8x32_via_m8n8k16(acc[0][5], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_16x8x32_via_m8n8k16(acc[1][5], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    mma_16x8x32_via_m8n8k16(acc[2][5], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][5], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);

    // ── slot = 6: launch `LDSM(nxt_B, plane 0)` hidden behind 16 + 8 IMMAs ──
    af_cur = af_nxt;
    af_nxt = lds_u32x4_imm<CUR_OFF>(a_cur ^ 0xE00u);
    addr_pb = ub_w_base + (nxt_s.y & 0xFFFFu);
    addr_qb = ub_w_base + (nxt_s.y >> 16);
    ldmatrix_x4_trans_smem_imm<0u>(p0, p1, p2, p3, addr_pb);
    ldmatrix_x4_trans_smem_imm<0u>(q0, q1, q2, q3, addr_qb);
    mma_16x8x32_via_m8n8k16(acc[0][6], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_16x8x32_via_m8n8k16(acc[1][6], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    mma_16x8x32_via_m8n8k16(acc[2][6], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][6], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);

    // ── slot = 7: finish old `bf01`, overwrite with new `bf01`, launch `LDSM(plane 1)` behind `bf23` ──
    af_cur = af_nxt;
    mma_16x8x32_via_m8n8k16(acc[0][7], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[0][0], bf01[0][1]);
    mma_16x8x32_via_m8n8k16(acc[1][7], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf01[1][0], bf01[1][1]);
    finish_diff_half(bf01[0][0], bf01[1][0], p0, p1, q0, q1);
    finish_diff_half(bf01[0][1], bf01[1][1], p2, p3, q2, q3);
    ldmatrix_x4_trans_smem_imm<SM75_UB_PLANE_STRIDE>(p0, p1, p2, p3, addr_pb);
    ldmatrix_x4_trans_smem_imm<SM75_UB_PLANE_STRIDE>(q0, q1, q2, q3, addr_qb);
    mma_16x8x32_via_m8n8k16(acc[2][7], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[0][0], bf23[0][1]);
    mma_16x8x32_via_m8n8k16(acc[3][7], af_cur.x, af_cur.y, af_cur.z, af_cur.w, bf23[1][0], bf23[1][1]);
#if defined(__CUDA_ARCH__)
    asm volatile("" ::: "memory");
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: `prl_compact_basis_b` (`sm_75`, `CTA_N = 256`, `32 KiB` per `n_chunk`)
// Planar zero-conflict layout: `U_B[bp in 0..1][w in 0..7][rank in 0..127][16 B]`
// matching `PeriodicPatternSpec::strided_turing_8_cols()` (`[(1, 2), (64, 4)]`).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void prl_compact_basis_b(
    const uint32_t* __restrict__ b_noise_seed_words,
    uint32_t                     n,
    int8_t*         __restrict__ out_u_b
) {
    uint32_t n_chunk = blockIdx.x;
    uint32_t col_chunk_base = n_chunk * SM75_CTA_N;
    if (col_chunk_base >= n) {
        return;
    }

    __shared__ uint32_t s_seed[8];
    alignas(16) __shared__ uint8_t s_ub[128][132];
    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_seed[tid] = b_noise_seed_words[tid];
    }
    __syncthreads();

    uint4* out_u4 = reinterpret_cast<uint4*>(out_u_b)
        + static_cast<uint64_t>(n_chunk) * 2048ull;

    for (uint32_t bp = 0u; bp < 2u; ++bp) {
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
            out_u4[(bp << 10) + idx] = pack_strip16_u4(lo, hi);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: `prl_compact_pairs_b`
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

// ---------------------------------------------------------------------------
// Kernel 3: `prl_compact_schedule_b` (`SM75_UB_RANK_STRIDE = 16 B`)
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

        for (uint32_t ph = 0u; ph < 16u; ++ph) {
            uint64_t seen_p_lo = 0ull, seen_p_hi = 0ull;
            uint64_t seen_q_lo = 0ull, seen_q_hi = 0ull;
            uint32_t pc_pack = 0u, qc_pack = 0u;
            uint32_t cur_mp = 0u, cur_mq = 0u;

            for (uint32_t l8 = 0u; l8 < 8u; ++l8) {
                uint32_t best_t = 128u, best_dmax = 255u, best_coll = 255u, best_prio = 0u;
                for (uint32_t t = 0u; t < 128u; ++t) {
                    if (s_used[t] != 0u) continue;
                    uint32_t pair = static_cast<uint32_t>(s_pairs[t]);
                    uint32_t p = pair & 127u, q = (pair >> 8) & 127u;
                    uint32_t pc = p & 7u, qc = q & 7u;
                    uint64_t pbit = 1ull << (p & 63u), qbit = 1ull << (q & 63u);
                    bool p_dup = (p < 64u) ? ((seen_p_lo & pbit) != 0ull) : ((seen_p_hi & pbit) != 0ull);
                    bool q_dup = (q < 64u) ? ((seen_q_lo & qbit) != 0ull) : ((seen_q_hi & qbit) != 0ull);
                    uint32_t np_c = ((pc_pack >> (pc << 2)) & 15u) + (p_dup ? 0u : 1u);
                    uint32_t nq_c = ((qc_pack >> (qc << 2)) & 15u) + (q_dup ? 0u : 1u);
                    uint32_t new_mp = (np_c > cur_mp) ? np_c : cur_mp;
                    uint32_t new_mq = (nq_c > cur_mq) ? nq_c : cur_mq;
                    uint32_t d_max = (new_mp - cur_mp) + (new_mq - cur_mq);
                    uint32_t coll  = ((np_c > 1u) ? (np_c - 1u) : 0u) + ((nq_c > 1u) ? (nq_c - 1u) : 0u);
                    uint32_t prio  = (p_dup ? 40u : 0u) + (q_dup ? 40u : 0u)
                                   + static_cast<uint32_t>(s_rem_pc[pc]) + static_cast<uint32_t>(s_rem_qc[qc])
                                   + ((static_cast<uint32_t>(s_rem_pr[p]) + static_cast<uint32_t>(s_rem_qr[q])) << 1);
                    if (d_max < best_dmax
                        || (d_max == best_dmax && coll < best_coll)
                        || (d_max == best_dmax && coll == best_coll && prio >= best_prio)) {
                        best_dmax = d_max; best_coll = coll; best_prio = prio; best_t = t;
                    }
                }
                s_used[best_t] = 1u;
                s_perm[(ph << 3) | l8] = static_cast<uint8_t>(best_t);
                uint32_t pair = static_cast<uint32_t>(s_pairs[best_t]);
                uint32_t p = pair & 127u, q = (pair >> 8) & 127u;
                uint32_t pc = p & 7u, qc = q & 7u;
                uint64_t pbit = 1ull << (p & 63u), qbit = 1ull << (q & 63u);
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
                s_rem_pr[p]--; s_rem_qr[q]--;
                s_rem_pc[pc]--; s_rem_qc[qc]--;
            }
        }
    }
    __syncthreads();

    if (tid < 16u) {
        s_ph_obj[tid] = sm75_schedule_phase_obj_sub(s_pairs, s_perm, tid, 128u, 0u);
    }
    __syncthreads();

    const uint32_t my_ph = tid >> 3;
    #pragma unroll 1
    for (uint32_t round = 0u; round < 3u; ++round) {
        if (tid == 0u) s_improved = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t a = 0u; a < 128u; ++a) {
            uint32_t ph1 = a >> 3;
            uint32_t key = 0u, o1 = 0u, o2 = 0u;
            if (my_ph != ph1) {
                uint32_t ta = static_cast<uint32_t>(s_perm[a]);
                uint32_t tb = static_cast<uint32_t>(s_perm[tid]);
                o1 = sm75_schedule_phase_obj_sub(s_pairs, s_perm, ph1, a, tb);
                o2 = sm75_schedule_phase_obj_sub(s_pairs, s_perm, my_ph, tid, ta);
                int32_t gain = static_cast<int32_t>(s_ph_obj[ph1] + s_ph_obj[my_ph])
                             - static_cast<int32_t>(o1 + o2);
                if (gain > 0) {
                    key = (static_cast<uint32_t>(gain) << 8) | (127u - tid);
                }
            }
            uint32_t best = sm75_block128_max_u32(key, tid, s_wmax);
            if (best != 0u) {
                uint32_t best_b = 127u - (best & 255u);
                if (tid == best_b) {
                    uint8_t ta = s_perm[a];
                    s_perm[a] = s_perm[best_b];
                    s_perm[best_b] = ta;
                    s_ph_obj[ph1] = o1;
                    s_ph_obj[my_ph] = o2;
                    s_improved = 1u;
                }
            }
            __syncthreads();
        }
        uint32_t improved = s_improved;
        __syncthreads();
        if (improved == 0u) break;
    }

    uint32_t orig_t = static_cast<uint32_t>(s_perm[tid]);
    uint32_t pair   = static_cast<uint32_t>(s_pairs[orig_t]);
    uint32_t pb     = pair & 127u;
    uint32_t qb     = (pair >> 8) & 127u;
    out_schedule_b[slice_base + tid]     = (orig_t << 16) | pair;
    out_schedule_b[k + slice_base + tid] = (pb * SM75_UB_RANK_STRIDE) | ((qb * SM75_UB_RANK_STRIDE) << 16);
}

// ---------------------------------------------------------------------------
// Kernel 4: `prl_compact_basis_a` (`strided_16_rows()`)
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
    uint32_t row_base = m_blk * SM75_CTA_M;
    if (nonce_idx >= batch_size || row_base >= search_m) {
        return;
    }

    __shared__ uint32_t s_seed[8];
    alignas(16) __shared__ uint8_t s_ua[128][132];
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
// Kernel 6: `prl_compact_schedule_joint` (non-lookahead `uint2(sa_off, sb_off)` + 32-entry zero tail)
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
    const uint32_t tid        = threadIdx.x;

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

    const uint32_t orig_t = sb_meta >> 16;
    s_pa[tid]   = s_pa_raw[orig_t];
    s_pb[tid]   = static_cast<uint16_t>(sb_meta & 0xFFFFu);
    s_perm[tid] = static_cast<uint8_t>(tid);
    __syncthreads();

    if (tid < 16u) {
        uint32_t ob = sm75_schedule_phase_obj_sub(s_pb, s_perm, tid, 128u, 0u);
        uint32_t oa = sm75_schedule_phase_obj_sub(s_pa, s_perm, tid, 128u, 0u);
        s_ph_obj[tid] = ob * 2u + oa;
    }
    __syncthreads();

    const uint32_t my_ph = tid >> 3;
    #pragma unroll 1
    for (uint32_t round = 0u; round < 1u; ++round) {
        if (tid == 0u) s_improved = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t a = 0u; a < 128u; ++a) {
            uint32_t ph1 = a >> 3;
            uint32_t key = 0u, o1 = 0u, o2 = 0u;
            if (my_ph != ph1) {
                uint32_t ta = static_cast<uint32_t>(s_perm[a]);
                uint32_t tb = static_cast<uint32_t>(s_perm[tid]);
                o1 = sm75_schedule_phase_obj_sub(s_pb, s_perm, ph1, a, tb) * 2u
                   + sm75_schedule_phase_obj_sub(s_pa, s_perm, ph1, a, tb);
                o2 = sm75_schedule_phase_obj_sub(s_pb, s_perm, my_ph, tid, ta) * 2u
                   + sm75_schedule_phase_obj_sub(s_pa, s_perm, my_ph, tid, ta);
                int32_t gain = static_cast<int32_t>(s_ph_obj[ph1] + s_ph_obj[my_ph])
                             - static_cast<int32_t>(o1 + o2);
                if (gain > 0) {
                    key = (static_cast<uint32_t>(gain) << 8) | (127u - tid);
                }
            }
            uint32_t best = sm75_block128_max_u32(key, tid, s_wmax);
            if (best != 0u) {
                uint32_t best_b = 127u - (best & 255u);
                if (tid == best_b) {
                    uint8_t ta = s_perm[a];
                    s_perm[a] = s_perm[best_b];
                    s_perm[best_b] = ta;
                    s_ph_obj[ph1] = o1;
                    s_ph_obj[my_ph] = o2;
                    s_improved = 1u;
                }
            }
            __syncthreads();
        }
        uint32_t improved = s_improved;
        __syncthreads();
        if (improved == 0u) break;
    }

    const uint32_t idx     = static_cast<uint32_t>(s_perm[tid]);
    const uint32_t pa_pair = static_cast<uint32_t>(s_pa[idx]);
    const uint32_t pb_pair = static_cast<uint32_t>(s_pb[idx]);
    const uint32_t pa      = pa_pair & 127u;
    const uint32_t qa      = (pa_pair >> 8) & 127u;
    const uint32_t pb      = pb_pair & 127u;
    const uint32_t qb      = (pb_pair >> 8) & 127u;
    const uint32_t sa_off  = (pa * UA_RANK_STRIDE) | ((qa * UA_RANK_STRIDE) << 16);
    const uint32_t sb_off  = (pb * SM75_UB_RANK_STRIDE) | ((qb * SM75_UB_RANK_STRIDE) << 16);

    const uint64_t dst_base = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(k + SCHED_JOINT_TAIL);
    const uint32_t gpos = slice_base + tid;
    out_schedule_joint[dst_base + gpos] = pack_u2(sa_off, sb_off);
    if (gpos < 32u) {
        out_schedule_joint[dst_base + k + gpos] = pack_u2(0u, 0u);
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: `prl_compact_gemm_jackpot` (`sm_75`, `128 x 256` CTA, `60 KiB` dynamic SMEM)
// Exact 21-parameter ABI matching `Compact128JobState` (`cta_n = 256`, strided `16x8`).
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

    uint32_t init_tid        = read_tid_pinned();
    const uint32_t raw_smem  = smem_ptr_to_u32(dyn_smem);
    const uint32_t init_smem = (raw_smem + 0xFFFu) & ~0xFFFu;
    const uint32_t init_meta = ((init_smem - raw_smem) >= 128u) ? raw_smem : (init_smem + SM75_META_OFF);
    const uint32_t nb_stride  = batch_size * m_blk_count;
    const uint32_t total_work = n_blk_count * nb_stride;
    const uint32_t q          = total_work / gridDim.x;
    const uint32_t r          = total_work - q * gridDim.x;
    const uint32_t w_start    = blockIdx.x * q + ((blockIdx.x < r) ? blockIdx.x : r);
    const uint32_t w_end      = w_start + q + ((blockIdx.x < r) ? 1u : 0u);

    if (init_tid < 8u) {
        sts_u32_imm<32u>(init_meta + (init_tid << 2), bound_le_words[init_tid]);
    }
    if (init_tid == 0u) {
        sts_u32_imm<80u>(init_meta, 0xFFFFFFFFu);
        sts_u32_imm<84u>(init_meta, w_end);
    }
    __syncthreads();
    if (w_start >= w_end) {
        return;
    }

    const uint32_t init_warp = init_tid >> 5;
    const uint32_t init_lane = init_tid & 31u;
    const uint32_t a_my_base = init_smem + SM75_ASTAGE0_OFF + (init_warp << 9) + (init_lane << 4);
    const uint32_t ua_w_base = init_smem + SM75_UA_OFF + init_warp * UA_WARP_STRIDE;
    const uint32_t ub_w_base = init_smem + SM75_UB0_OFF + init_warp * SM75_UB_WARP_STRIDE;

    const uint32_t num_slices         = k >> 7;
    const uint32_t total_m_blks       = search_m >> 7;
    const uint64_t sched_joint_gaddr  = gmem_ptr_to_u64(pairs_a_raw);
    const uint64_t nonce_sched_stride = static_cast<uint64_t>(k + SCHED_JOINT_TAIL);

    for (uint32_t work_idx = w_start; ; ) {
        uint32_t cur_tid  = read_tid_pinned();
        uint32_t cur_base = a_my_base;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(cur_base));
#endif
        uint32_t cur_smem = (cur_base & ~0xFFFu) - SM75_ASTAGE0_OFF;
        uint32_t cur_raw  = smem_ptr_to_u32(dyn_smem);
        uint32_t cur_meta = ((cur_smem - cur_raw) >= 128u) ? cur_raw : (cur_smem + SM75_META_OFF);

        if (cancel_epoch_ptr != nullptr) {
            uint32_t cancel_local = 0u;
            if (cur_tid == 0u) {
                cancel_local = (ld_global_cv_u32(cancel_epoch_ptr) != expected_epoch) ? 1u : 0u;
            }
            if (syncthreads_or_u32(cancel_local) != 0u) {
                return;
            }
        }

        uint32_t n_local    = work_idx / nb_stride;
        uint32_t rem        = work_idx - n_local * nb_stride;
        uint32_t nonce_idx  = rem / m_blk_count;
        uint32_t m_local    = rem - nonce_idx * m_blk_count;
        uint32_t m_blk      = m_blk_start + m_local;
        uint32_t n_blk      = n_blk_start + n_local;
        uint32_t prev_n_blk = lds_u32_imm<80u>(cur_meta);

        if (cur_tid < 8u) {
            sts_u32_imm<0u>(cur_meta + (cur_tid << 2), a_noise_seeds_words[(nonce_idx << 3) + cur_tid]);
        }
        if (cur_tid == 0u) {
            sts_u32_imm<64u>(cur_meta, nonce_idx);
            sts_u32_imm<68u>(cur_meta, m_blk);
            sts_u32_imm<72u>(cur_meta, n_blk);
            sts_u32_imm<76u>(cur_meta, work_idx);
        }

        // Coalesced global-to-SMEM load of `U_A` (`16 KiB` = 4 uint4/th) + `U_B` (`32 KiB` = 8 uint4/th).
        {
            uint32_t dst_base = cur_smem + (cur_tid << 4);
            uint64_t mb_lin = static_cast<uint64_t>(nonce_idx) * static_cast<uint64_t>(total_m_blks)
                + static_cast<uint64_t>(m_blk);
            const uint4* g_ua = reinterpret_cast<const uint4*>(u_a) + (mb_lin << 10) + cur_tid;
            uint4 ua0 = g_ua[0u];
            uint4 ua1 = g_ua[256u];
            uint4 ua2 = g_ua[512u];
            uint4 ua3 = g_ua[768u];
            sts_u32x4_imm<SM75_UA_OFF + 0x0000u>(dst_base, ua0.x, ua0.y, ua0.z, ua0.w);
            sts_u32x4_imm<SM75_UA_OFF + 0x1000u>(dst_base, ua1.x, ua1.y, ua1.z, ua1.w);
            sts_u32x4_imm<SM75_UA_OFF + 0x2000u>(dst_base, ua2.x, ua2.y, ua2.z, ua2.w);
            sts_u32x4_imm<SM75_UA_OFF + 0x3000u>(dst_base, ua3.x, ua3.y, ua3.z, ua3.w);

            if (n_blk != prev_n_blk) {
                const uint4* g_ub = reinterpret_cast<const uint4*>(u_b)
                    + (static_cast<uint64_t>(n_blk) << 11) + cur_tid;
                uint4 ub0 = g_ub[0u];
                uint4 ub1 = g_ub[256u];
                uint4 ub2 = g_ub[512u];
                uint4 ub3 = g_ub[768u];
                uint4 ub4 = g_ub[1024u];
                uint4 ub5 = g_ub[1280u];
                uint4 ub6 = g_ub[1536u];
                uint4 ub7 = g_ub[1792u];
                sts_u32x4_imm<SM75_UB0_OFF + 0x0000u>(dst_base, ub0.x, ub0.y, ub0.z, ub0.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x1000u>(dst_base, ub1.x, ub1.y, ub1.z, ub1.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x2000u>(dst_base, ub2.x, ub2.y, ub2.z, ub2.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x3000u>(dst_base, ub3.x, ub3.y, ub3.z, ub3.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x4000u>(dst_base, ub4.x, ub4.y, ub4.z, ub4.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x5000u>(dst_base, ub5.x, ub5.y, ub5.z, ub5.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x6000u>(dst_base, ub6.x, ub6.y, ub6.z, ub6.w);
                sts_u32x4_imm<SM75_UB0_OFF + 0x7000u>(dst_base, ub7.x, ub7.y, ub7.z, ub7.w);
            }
        }
        __syncthreads();
        if (cur_tid == 0u) {
            sts_u32_imm<80u>(cur_meta, n_blk);
        }

        int32_t acc[4][8][4];
        #pragma unroll
        for (uint32_t bn = 0u; bn < 4u; ++bn) {
            #pragma unroll
            for (uint32_t am = 0u; am < 8u; ++am) {
                acc[bn][am][0] = 0;
                acc[bn][am][1] = 0;
                acc[bn][am][2] = 0;
                acc[bn][am][3] = 0;
            }
        }
        uint32_t jp0 = 0u, jp1 = 0u, jp2 = 0u, jp3 = 0u;
        uint32_t jp4 = 0u, jp5 = 0u, jp6 = 0u, jp7 = 0u;
        uint32_t jp8 = 0u, jp9 = 0u, jp10 = 0u, jp11 = 0u;
        uint32_t jp12 = 0u, jp13 = 0u, jp14 = 0u, jp15 = 0u;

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
            ldmatrix_x4_trans_smem_imm<0u>(p0, p1, p2, p3, ua_w_base + (s0.x & 0xFFFFu));
            ldmatrix_x4_trans_smem_imm<0u>(q0, q1, q2, q3, ua_w_base + (s0.x >> 16));
            finish_diff_16x32(my_a[0], my_a[1], my_a[2], my_a[3], p0, p1, p2, p3, q0, q1, q2, q3);
            sts_u32x4_imm<0x0000u>(a_my_base, my_a[0], my_a[1], my_a[2], my_a[3]);

            addr_pb = ub_w_base + (s0.y & 0xFFFFu);
            addr_qb = ub_w_base + (s0.y >> 16);
            ldmatrix_x4_trans_smem_imm<0u>(p0, p1, p2, p3, addr_pb);
            ldmatrix_x4_trans_smem_imm<0u>(q0, q1, q2, q3, addr_qb);
            finish_diff_16x32(bf01[0][0], bf01[1][0], bf01[0][1], bf01[1][1], p0, p1, p2, p3, q0, q1, q2, q3);
            ldmatrix_x4_trans_smem_imm<SM75_UB_PLANE_STRIDE>(p0, p1, p2, p3, addr_pb);
            ldmatrix_x4_trans_smem_imm<SM75_UB_PLANE_STRIDE>(q0, q1, q2, q3, addr_qb);
        }
        sched_gcur += 256ull;
        __syncthreads();

        #pragma unroll 1
        for (uint32_t sl = 0u; sl < num_slices; ++sl) {
            k32_step_sm75_t<0x0000u, 0x1000u, 0u>(
                acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb,
                a_my_base, ua_w_base, ub_w_base, sched_gcur
            );
            __syncthreads();
            k32_step_sm75_t<0x1000u, 0x0000u, 256u>(
                acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb,
                a_my_base, ua_w_base, ub_w_base, sched_gcur
            );
            __syncthreads();
            k32_step_sm75_t<0x0000u, 0x1000u, 512u>(
                acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb,
                a_my_base, ua_w_base, ub_w_base, sched_gcur
            );
            __syncthreads();
            k32_step_sm75_t<0x1000u, 0x0000u, 768u>(
                acc, my_a, bf01, p0, p1, p2, p3, q0, q1, q2, q3, addr_pb, addr_qb,
                a_my_base, ua_w_base, ub_w_base, sched_gcur
            );
            sched_gcur += 1024ull;

            uint32_t f = fold_16_lop3<0u>(acc, rotl32(jp0, 13u));
            f = fold_16_lop3<1u>(acc, f);
            f = fold_16_lop3<2u>(acc, f);
            f = fold_16_lop3<3u>(acc, f);
            f = fold_16_lop3<4u>(acc, f);
            f = fold_16_lop3<5u>(acc, f);
            f = fold_16_lop3<6u>(acc, f);
            f = fold_16_lop3<7u>(acc, f);
            jp0 = jp1; jp1 = jp2; jp2 = jp3; jp3 = jp4;
            jp4 = jp5; jp5 = jp6; jp6 = jp7; jp7 = jp8;
            jp8 = jp9; jp9 = jp10; jp10 = jp11; jp11 = jp12;
            jp12 = jp13; jp13 = jp14; jp14 = jp15; jp15 = f;
            __syncthreads();
        }

        // Canonicalize `jp0..jp15` if `num_slices` is not a multiple of 16.
        uint32_t rem_rot = (16u - (num_slices & 15u)) & 15u;
        #pragma unroll 1
        for (uint32_t r_it = 0u; r_it < rem_rot; ++r_it) {
            uint32_t t = jp0;
            jp0 = jp1; jp1 = jp2; jp2 = jp3; jp3 = jp4;
            jp4 = jp5; jp5 = jp6; jp6 = jp7; jp7 = jp8;
            jp8 = jp9; jp9 = jp10; jp10 = jp11; jp11 = jp12;
            jp12 = jp13; jp13 = jp14; jp14 = jp15; jp15 = t;
        }

        uint32_t ep_a_base = a_my_base;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(ep_a_base));
#endif
        uint32_t ep_smem      = (ep_a_base & ~0xFFFu) - SM75_ASTAGE0_OFF;
        uint32_t ep_raw       = smem_ptr_to_u32(dyn_smem);
        uint32_t ep_meta      = ((ep_smem - ep_raw) >= 128u) ? ep_raw : (ep_smem + SM75_META_OFF);
        uint32_t ep_nonce_idx = lds_u32_imm<64u>(ep_meta);
        uint32_t ep_m_blk     = lds_u32_imm<68u>(ep_meta);
        uint32_t ep_n_blk     = lds_u32_imm<72u>(ep_meta);
        uint32_t ep_tid       = read_tid_pinned();
        uint32_t ep_warp      = ep_tid >> 5;
        uint32_t ep_lane      = ep_tid & 31u;
        uint32_t ep_group     = ep_lane >> 2;
        uint32_t ep_tig       = ep_lane & 3u;
        uint32_t tile_row = ep_m_blk * SM75_CTA_M + ((ep_group >> 2) << 4) + ((ep_group & 3u) << 1);
        uint32_t tile_col = ep_n_blk * SM75_CTA_N + (ep_warp << 3) + (ep_tig << 1);
        if (tile_row + 105u < search_m && tile_col + 193u < n) {
            uint32_t seed_a[8];
            uint32_t bound_le[8];
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                seed_a[i]   = lds_u32_imm<0u>(ep_meta + (i << 2));
                bound_le[i] = lds_u32_imm<32u>(ep_meta + (i << 2));
            }
            uint32_t hash_words[8];
            blake3_keyed_64b_const_iv_sm75(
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

        uint32_t next_work = lds_u32_imm<76u>(ep_meta) + 1u;
        uint32_t end_work  = lds_u32_imm<84u>(ep_meta);
        __syncthreads();
        if (next_work >= end_work) {
            break;
        }
        work_idx = next_work;
    }
}
