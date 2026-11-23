// Clean-room shared constants, bank-swizzle helpers, and SWAR arithmetic
// for the `compact128` rank-128 basis-resident NoisyGEMM CUDA kernel suite (`P0-1`).
// Exact bit-for-bit parity with `crates/tominer-pearl/src/pow_ref.rs`.
#ifndef TOMINER_CUDA_COMPACT128_COMMON_CUH
#define TOMINER_CUDA_COMPACT128_COMMON_CUH

#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/mma_helpers.cuh"
#include "common/pearl_math.cuh"

namespace tominer {
namespace compact128 {

// Dynamic shared memory byte map (`98,432 B` = `0x18080`):
//   [0x00000 .. 0x04000)  16 KiB  Stage 0: A_stage0[128][32B] (4 KiB) + B_stage0[384][32B] (12 KiB)
//   [0x04000 .. 0x08000)  16 KiB  Stage 1: A_stage1[128][32B] (4 KiB) + B_stage1[384][32B] (12 KiB)
//   [0x08000 .. 0x08080) 128 B    Per-CTA metadata (seed_a[8], bound_le[8], cancel/scratch)
//   [0x08080 .. 0x0C080)  16 KiB  Persistent U_A_T[128 rank][32 u32] (biased +32 in [0, 63])
//   [0x0C080 .. 0x18080)  48 KiB  Persistent U_B_T[128 rank][96 u32] (biased +32 in [0, 63])
static constexpr uint32_t SMEM_STAGE0_A_OFF   = 0x00000u;
static constexpr uint32_t SMEM_STAGE0_B_OFF   = 0x01000u;
static constexpr uint32_t SMEM_STAGE1_A_OFF   = 0x04000u;
static constexpr uint32_t SMEM_STAGE1_B_OFF   = 0x05000u;
static constexpr uint32_t SMEM_META_OFF       = 0x08000u;
static constexpr uint32_t SMEM_UA_OFF         = 0x08080u;
static constexpr uint32_t SMEM_UB_OFF         = 0x0C080u;
static constexpr uint32_t SMEM_UB0_OFF        = 0x0C080u;
static constexpr uint32_t SMEM_UB1_OFF        = 0x10080u;
static constexpr uint32_t SMEM_UB2_OFF        = 0x14080u;
static constexpr uint32_t SMEM_TOTAL_BYTES    = 0x18080u; // 98,432 B

// Converts a generic shared-memory pointer to its 32-bit shared-space byte address ONCE.
__device__ __forceinline__ uint32_t smem_ptr_to_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t addr64;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr64) : "l"(ptr));
    return static_cast<uint32_t>(addr64);
#else
    (void)ptr;
    return 0u;
#endif
}

// 32-bit shared-space `ld.shared.u32` with free hardware immediate offset (non-volatile for
// read-only U_A_T / U_B_T basis tables so ptxas freely interleaves LDS with IMMA & PRMT).
template <uint32_t IMM_OFF>
__device__ __forceinline__ uint32_t lds_u32_imm(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    asm("ld.shared.u32 %0, [%1 + %2];" : "=r"(val) : "r"(smem_addr), "n"(IMM_OFF));
    return val;
#else
    (void)smem_addr;
    return 0u;
#endif
}

// 32-bit shared-space `ld.shared.u32` (eliminates 64-bit pointer arithmetic & register pressure).
__device__ __forceinline__ uint32_t lds_u32(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "r"(smem_addr));
    return val;
#else
    (void)smem_addr;
    return 0u;
#endif
}

// 32-bit shared-space `st.shared.u32` with free hardware immediate offset.
template <uint32_t IMM_OFF>
__device__ __forceinline__ void sts_u32_imm(uint32_t smem_addr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.u32 [%0 + %1], %2;" :: "r"(smem_addr), "n"(IMM_OFF), "r"(val) : "memory");
#else
    (void)smem_addr;
    (void)val;
#endif
}

// 32-bit shared-space `st.shared.u32` (eliminates 64-bit pointer arithmetic & register pressure).
__device__ __forceinline__ void sts_u32(uint32_t smem_addr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_addr), "r"(val) : "memory");
#else
    (void)smem_addr;
    (void)val;
#endif
}

// 32-bit shared-space `ldmatrix.sync.aligned.m8n8.x4.shared.b16` with free immediate offset.
template <uint32_t IMM_OFF>
__device__ __forceinline__ void ldmatrix_x4_smem_imm(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4 + %5];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr), "n"(IMM_OFF)
    );
#else
    (void)smem_addr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

// 32-bit shared-space `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (zero cvta/cvt overhead).
__device__ __forceinline__ void ldmatrix_x4_smem_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#else
    (void)smem_addr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

static constexpr uint32_t CTA_M = 128u;
static constexpr uint32_t CTA_N = 384u;
static constexpr uint32_t RANK  = 128u;

// Permutes a logical B-column index `c_local in [0..383]` within each 16-col block so
// even cols {0,2,...,14} occupy slots 0..7 and odd cols {1,3,...,15} occupy slots 8..15.
// This aligns swapped `m16n8k32` (`C^T = B * A^T`) accumulators directly onto the canonical
// `16 x 12` `PeriodicPattern` lattice with zero cross-lane movement.
__device__ __forceinline__ uint32_t permute_b_col_16(uint32_t c_local) {
    return (c_local & ~15u) | ((c_local & 1u) << 3) | ((c_local >> 1) & 7u);
}

// XOR-swizzles a 16-byte vector index `v in {0, 1}` within a 32-byte staging row
// so all 8 rows of every `ldmatrix.sync.aligned.m8n8.x4.shared.b16` phase and every
// `st.shared.v4.b32` write hit 32 distinct banks with zero conflicts.
__device__ __forceinline__ uint32_t swizzle_stage_vec(uint32_t row, uint32_t vec_idx) {
    return vec_idx ^ ((row >> 2) & 1u);
}

// XOR-swizzles a 32-bit word index `w in [0..31]` within a 128-byte transposed basis strip
// (`[128 ranks][32 u32]`) by `(rank & 7) << 2` so 8 concurrent k-groups with distinct `(rank & 7)`
// hit all 8 disjoint 4-bank strips (`0..3`, `4..7`, ..., `28..31`) with zero conflicts while
// preserving 16-byte (`uint4`) alignment for coalesced GMEM -> SMEM loads.
__device__ __forceinline__ uint32_t swizzle_t_word(uint32_t rank, uint32_t w_in_32) {
    return w_in_32 ^ ((rank & 7u) << 2);
}

// Converts a raw 32-bit BLAKE3 output word into 4 packed biased-unsigned basis entries in [0, 63]
// representing `u + 32` where `u = (byte & 63) - 32 in [-32, 31]`.
__device__ __forceinline__ uint32_t unpack_uniform_u8x4_biased32(uint32_t raw) {
    return raw & 0x3F3F3F3Fu;
}

// Computes 4 exact two's-complement signed `int8` differences `(vp - vq)` in parallel for 4 packed
// biased-unsigned bytes `vp, vq in [0, 63]` in 3 SASS ops (`LOP3`, `IADD3`, `LOP3`), with
// mathematically zero cross-byte borrow/carry (`128 + vp_i - vq_i in [65, 191]`).
__device__ __forceinline__ uint32_t swar_sub_i8x4_biased(uint32_t vp, uint32_t vq) {
    return ((vp | 0x80808080u) - vq) ^ 0x80808080u;
}

// Packs byte `q in [0..3]` of each of 4 `uint32_t` words `(d0, d1, d2, d3)` into one `uint32_t`
// `[d0[q], d1[q], d2[q], d3[q]]` in 3 `prmt.b32` instructions with zero bit-shifts.
__device__ __forceinline__ uint32_t pack_byte_q_x4_prmt(
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t sel01
) {
    uint32_t lo = tominer::mma::byte_perm_u32(d0, d1, sel01);
    uint32_t hi = tominer::mma::byte_perm_u32(d2, d3, sel01);
    return tominer::mma::byte_perm_u32(lo, hi, 0x5410u);
}

// In-register 4x4 byte transpose (0 `shfl.sync`, 8 `prmt.b32`) with baked-in XOR row permutation
// by `r_sub in [0..3]` so consecutive `STS.32` stores across `r_sub = 0..3` hit all 32 SMEM banks
// with 0-way bank conflicts:
//   v[step] = transposed row `(step ^ r_sub)` = `[d0[c], d1[c], d2[c], d3[c]]` where `c = step ^ r_sub`.
__device__ __forceinline__ void transpose_4x4_xor_prmt(
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t sel_a, uint32_t sel_b, uint32_t sel_lo, uint32_t sel_hi,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3
) {
    using tominer::mma::byte_perm_u32;
    uint32_t t0 = byte_perm_u32(d0, d1, sel_a);
    uint32_t t1 = byte_perm_u32(d2, d3, sel_a);
    v0 = byte_perm_u32(t0, t1, sel_lo);
    v1 = byte_perm_u32(t0, t1, sel_hi);
    uint32_t t2 = byte_perm_u32(d0, d1, sel_b);
    uint32_t t3 = byte_perm_u32(d2, d3, sel_b);
    v2 = byte_perm_u32(t2, t3, sel_lo);
    v3 = byte_perm_u32(t2, t3, sel_hi);
}

// Balanced 96-op `lop3.b32` (A ^ B ^ C) register-private XOR fold of 192 `int32_t` accumulators.
// Zero warp shuffles, zero shared memory traffic.
__device__ __forceinline__ uint32_t fold_192_lop3(const int32_t acc[6][8][4]) {
    using tominer::mma::lop3_xor3;

    uint32_t g[6];
    uint32_t rem[6];
    #pragma unroll
    for (uint32_t bn = 0u; bn < 6u; ++bn) {
        uint32_t a0 = lop3_xor3(static_cast<uint32_t>(acc[bn][0][0]), static_cast<uint32_t>(acc[bn][0][1]), static_cast<uint32_t>(acc[bn][0][2]));
        uint32_t a1 = lop3_xor3(static_cast<uint32_t>(acc[bn][0][3]), static_cast<uint32_t>(acc[bn][1][0]), static_cast<uint32_t>(acc[bn][1][1]));
        uint32_t a2 = lop3_xor3(static_cast<uint32_t>(acc[bn][1][2]), static_cast<uint32_t>(acc[bn][1][3]), static_cast<uint32_t>(acc[bn][2][0]));
        uint32_t a3 = lop3_xor3(static_cast<uint32_t>(acc[bn][2][1]), static_cast<uint32_t>(acc[bn][2][2]), static_cast<uint32_t>(acc[bn][2][3]));
        uint32_t a4 = lop3_xor3(static_cast<uint32_t>(acc[bn][3][0]), static_cast<uint32_t>(acc[bn][3][1]), static_cast<uint32_t>(acc[bn][3][2]));
        uint32_t a5 = lop3_xor3(static_cast<uint32_t>(acc[bn][3][3]), static_cast<uint32_t>(acc[bn][4][0]), static_cast<uint32_t>(acc[bn][4][1]));
        uint32_t a6 = lop3_xor3(static_cast<uint32_t>(acc[bn][4][2]), static_cast<uint32_t>(acc[bn][4][3]), static_cast<uint32_t>(acc[bn][5][0]));
        uint32_t a7 = lop3_xor3(static_cast<uint32_t>(acc[bn][5][1]), static_cast<uint32_t>(acc[bn][5][2]), static_cast<uint32_t>(acc[bn][5][3]));
        uint32_t a8 = lop3_xor3(static_cast<uint32_t>(acc[bn][6][0]), static_cast<uint32_t>(acc[bn][6][1]), static_cast<uint32_t>(acc[bn][6][2]));
        uint32_t a9 = lop3_xor3(static_cast<uint32_t>(acc[bn][6][3]), static_cast<uint32_t>(acc[bn][7][0]), static_cast<uint32_t>(acc[bn][7][1]));

        uint32_t b0 = lop3_xor3(a0, a1, a2);
        uint32_t b1 = lop3_xor3(a3, a4, a5);
        uint32_t b2 = lop3_xor3(a6, a7, a8);
        uint32_t b3 = lop3_xor3(a9, static_cast<uint32_t>(acc[bn][7][2]), static_cast<uint32_t>(acc[bn][7][3]));
        g[bn]   = lop3_xor3(b0, b1, b2);
        rem[bn] = b3;
    }

    uint32_t t0 = lop3_xor3(g[0], g[1], g[2]);
    uint32_t t1 = lop3_xor3(g[3], g[4], g[5]);
    uint32_t t2 = lop3_xor3(rem[0], rem[1], rem[2]);
    uint32_t t3 = lop3_xor3(rem[3], rem[4], rem[5]);
    uint32_t t4 = lop3_xor3(t0, t1, t2);
    return t4 ^ t3;
}

}  // namespace compact128
}  // namespace tominer

#endif  // TOMINER_CUDA_COMPACT128_COMMON_CUH
