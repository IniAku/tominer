// Clean-room shared constants, SMEM layout, `+63`-base SWAR diff, and `ldmatrix` helpers
// for the `compact128` 1x8-warp rank-128 basis-resident NoisyGEMM CUDA kernel suite.
// Exact bit-for-bit parity with `crates/tominer-pearl/src/pow_ref.rs` (base_fill = +63).
#ifndef TOMINER_CUDA_COMPACT128_COMMON_CUH
#define TOMINER_CUDA_COMPACT128_COMMON_CUH

#include <stdint.h>
#include "common/blake3_device.cuh"
#include "common/mma_helpers.cuh"
#include "common/pearl_math.cuh"

// Enable Blackwell `sm_120a` native 8-bit transpose `ldmatrix.m16n16.x2.trans.shared::cta.b8`
// (PTX 8.6+, zero `prmt.b32`) only when explicitly built for `sm_120a` (`-DPRL_COMPACT128_SM120=1`).
#if defined(PRL_COMPACT128_SM120) && (PRL_COMPACT128_SM120 != 0) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define TOMINER_COMPACT128_USE_LDSM_B8 1
#else
#define TOMINER_COMPACT128_USE_LDSM_B8 0
#endif

namespace tominer {
namespace compact128 {

static constexpr uint32_t CTA_M = 128u;
static constexpr uint32_t CTA_N = 384u;
static constexpr uint32_t RANK  = 128u;

// Zero-padding private-warp basis strides (`gcd(stride/16, 8) == 1` -> bijective mod-8 banks!):
//   - U_B: `[8 warps][128 rank][48 B]` (`stride = 48 B = 3*16 B`, `gcd(3, 8) = 1`, exact `48 KiB`)
//   - U_A: `[8 am][128 rank][16 B]`    (`stride = 16 B = 1*16 B`, `gcd(1, 8) = 1`, exact `16 KiB`)
static constexpr uint32_t UB_RANK_STRIDE = 48u;
static constexpr uint32_t UB_WARP_STRIDE = 6144u; // 128 * 48
static constexpr uint32_t UA_RANK_STRIDE = 16u;
static constexpr uint32_t UA_WARP_STRIDE = 2048u; // 128 * 16

// Per-nonce zeroed tail entries (`32 x uint2 = 256 B`) in `schedule_joint` for branchless lookahead.
static constexpr uint32_t SCHED_JOINT_TAIL = 32u;

// Dynamic shared memory byte map (`98,304 B = 0x18000` 4 KiB-aligned payload + `3,072 B`
// upward alignment slack on Blackwell `sm_120`, where `dyn_smem` starts at `0x0400` -> exact
// `101,376 B = 99 KiB` opt-in cap across `sm_86`/`sm_89`/`sm_120`!):
//   [0x00000 .. 0x0C000)  48.0 KiB  Resident U_B[8 warps][128 rank][48 B] (biased +32 in [0, 63])
//   [0x0C000 .. 0x10000)  16.0 KiB  Resident U_A[8 am][128 rank][16 B]    (biased +32 in [0, 63])
//   [0x10000 .. 0x12000)   8.0 KiB  A_stage[0]: 2x `k32` buffers `[2][8 am][32 lane][16 B]`
//   [0x12000 .. 0x14000)   8.0 KiB  A_stage[1]: 2x `k32` buffers `[2][8 am][32 lane][16 B]`
//   [0x14000 .. 0x18000)  16.0 KiB  jp[16][256]: [jp_idx][tid] u32        (0-way LDS/STS.32, 0 spills!)
//   META (`128 B`): placed in the alignment slack `[raw_smem .. raw_smem+128)` when `raw_smem` is
//   not 4 KiB-aligned (`sm_120`: `0x0400..0x0480`), or at `init_smem + 0x18000` (`98,432 B` total)
//   when `raw_smem` is 4 KiB-aligned (`sm_80`/`sm_86`/`sm_89`).
static constexpr uint32_t SMEM_UB_OFF          = 0x00000u;
static constexpr uint32_t SMEM_UA_OFF          = 0x0C000u;
static constexpr uint32_t SMEM_ASTAGE0_OFF     = 0x10000u;
static constexpr uint32_t SMEM_ASTAGE1_OFF     = 0x12000u;
static constexpr uint32_t SMEM_JP_OFF          = 0x14000u;
static constexpr uint32_t SMEM_META_OFF        = 0x18000u;
static constexpr uint32_t SMEM_USED_BYTES      = 0x18080u; // 98,432 B (when raw_smem is 4 KiB-aligned)
static constexpr uint32_t SMEM_ALIGN_PAD_BYTES = 0x00C00u; // 3,072 B upward align slack from 0x0400 -> 0x1000
static constexpr uint32_t SMEM_LAUNCH_BYTES    = 0x18C00u; // 101,376 B = exact 99 KiB (host COMPACT128_CTA_SMEM_BYTES)
static constexpr uint32_t SMEM_TOTAL_BYTES     = 0x18C00u; // 101,376 B (99 KiB) ceiling

__device__ __forceinline__ uint2 pack_u2(uint32_t x, uint32_t y) {
    uint2 r; r.x = x; r.y = y; return r;
}

__device__ __forceinline__ uint4 pack_u4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    uint4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r;
}

// Converts a generic shared-memory pointer to its 32-bit shared-space byte address ONCE.
__device__ __forceinline__ uint32_t smem_ptr_to_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t addr64;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(addr64) : "l"(ptr));
    return static_cast<uint32_t>(addr64);
#else
    (void)ptr;
    return 0u;
#endif
}

// Converts a 32-bit shared-space byte address back to a generic pointer (epilogue only).
__device__ __forceinline__ void* smem_u32_to_ptr(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint64_t addr64;
    asm("cvta.shared.u64 %0, %1;" : "=l"(addr64) : "l"(static_cast<uint64_t>(smem_addr)));
    return reinterpret_cast<void*>(addr64);
#else
    (void)smem_addr;
    return nullptr;
#endif
}

// 16-byte async global-to-shared copy taking a precomputed 32-bit shared-space address
// plus a compile-time immediate byte offset (keeps only 1 SMEM base reg live across outer loops).
template <uint32_t IMM_OFF>
__device__ __forceinline__ void cp_async_cg_16b_u32_imm(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (IMM_OFF == 0u) {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(smem_addr), "l"(gmem_ptr)
            : "memory"
        );
    } else {
        asm volatile(
            "cp.async.cg.shared.global [%0 + %1], [%2], 16;\n"
            :: "r"(smem_addr), "n"(IMM_OFF), "l"(gmem_ptr)
            : "memory"
        );
    }
#else
    (void)smem_addr; (void)gmem_ptr;
#endif
}

// Converts a generic global pointer to a 64-bit global-space address ONCE (avoids per-loop cvta).
__device__ __forceinline__ uint64_t gmem_ptr_to_u64(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t addr64;
    asm("cvta.to.global.u64 %0, %1;" : "=l"(addr64) : "l"(ptr));
    return addr64;
#else
    return reinterpret_cast<uint64_t>(ptr);
#endif
}

// Volatile 64-bit read-only global load (`LDG.E.CONSTANT.64 [gaddr + imm]`) from global-space u64.
// Volatile prevents LLVM from hoisting future stages' `schedule_joint` loads across
// `__syncthreads()` in the 4-stage unrolled slice loop, guaranteeing zero register spills.
template <uint32_t BYTE_OFF>
__device__ __forceinline__ uint2 ldg_u32x2_pinned_off(uint64_t gaddr) {
#if defined(__CUDA_ARCH__)
    uint32_t x, y;
    if constexpr (BYTE_OFF == 0u) {
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(x), "=r"(y) : "l"(gaddr));
    } else {
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2 + %3];\n"
                     : "=r"(x), "=r"(y) : "l"(gaddr), "n"(BYTE_OFF));
    }
    return pack_u2(x, y);
#else
    return *reinterpret_cast<const uint2*>(gaddr + BYTE_OFF);
#endif
}

// 32-bit shared-space `ld.shared.u32` with free hardware immediate offset.
template <uint32_t IMM_OFF>
__device__ __forceinline__ uint32_t lds_u32_imm(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    if constexpr (IMM_OFF == 0u) {
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "r"(smem_addr));
    } else {
        asm volatile("ld.shared.u32 %0, [%1 + %2];" : "=r"(val) : "r"(smem_addr), "n"(IMM_OFF));
    }
    return val;
#else
    (void)smem_addr;
    return 0u;
#endif
}

// 32-bit shared-space `st.shared.u32` with free hardware immediate offset (no memory clobber;
// stage boundaries are fenced explicitly before `__syncthreads()`).
template <uint32_t IMM_OFF>
__device__ __forceinline__ void sts_u32_imm(uint32_t smem_addr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    if constexpr (IMM_OFF == 0u) {
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_addr), "r"(val));
    } else {
        asm volatile("st.shared.u32 [%0 + %1], %2;" :: "r"(smem_addr), "n"(IMM_OFF), "r"(val));
    }
#else
    (void)smem_addr; (void)val;
#endif
}

// 128-bit shared-space `ld.shared.v4.u32` (`LDS.128`) with free hardware immediate offset.
// Uses `asm volatile` so NVVM/LLVM LICM never hoists loads of mutated SMEM across barriers or
// loop boundaries (ptxas still pipelines the emitted `ld.shared.v4.u32` freely with IMMA/LDSM).
template <uint32_t IMM_OFF>
__device__ __forceinline__ uint4 lds_u32x4_imm(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint32_t x, y, z, w;
    if constexpr (IMM_OFF == 0u) {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(smem_addr));
    } else {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4 + %5];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(smem_addr), "n"(IMM_OFF));
    }
    return pack_u4(x, y, z, w);
#else
    (void)smem_addr;
    return pack_u4(0u, 0u, 0u, 0u);
#endif
}

// Pinned 128-bit shared-space `ld.shared.v4.u32` (`asm volatile`) preventing LLVM from hoisting
// the load above a preceding `sts_u32x4_imm` or dead-reg boundary (preserves exact live-range peak).
template <uint32_t IMM_OFF>
__device__ __forceinline__ uint4 lds_u32x4_pinned_imm(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint32_t x, y, z, w;
    if constexpr (IMM_OFF == 0u) {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(smem_addr));
    } else {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4 + %5];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(smem_addr), "n"(IMM_OFF));
    }
    return pack_u4(x, y, z, w);
#else
    (void)smem_addr;
    return pack_u4(0u, 0u, 0u, 0u);
#endif
}

// 128-bit shared-space `st.shared.v4.u32` (`STS.128`) with free hardware immediate offset.
template <uint32_t IMM_OFF>
__device__ __forceinline__ void sts_u32x4_imm(
    uint32_t smem_addr, uint32_t x, uint32_t y, uint32_t z, uint32_t w
) {
#if defined(__CUDA_ARCH__)
    if constexpr (IMM_OFF == 0u) {
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "r"(smem_addr), "r"(x), "r"(y), "r"(z), "r"(w));
    } else {
        asm volatile("st.shared.v4.u32 [%0 + %1], {%2, %3, %4, %5};"
                     :: "r"(smem_addr), "n"(IMM_OFF), "r"(x), "r"(y), "r"(z), "r"(w));
    }
#else
    (void)smem_addr; (void)x; (void)y; (void)z; (void)w;
#endif
}

// 32-bit shared-space `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (`sm_75+`).
template <uint32_t IMM_OFF>
__device__ __forceinline__ void ldmatrix_x4_trans_smem_imm(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (IMM_OFF == 0u) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4 + %5];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr), "n"(IMM_OFF));
    }
#else
    (void)smem_addr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

// Converts a raw 32-bit BLAKE3 output word into 4 packed biased-unsigned basis entries in [0, 63]
// representing `u + 32` where `u = (byte & 63) - 32 in [-32, 31]`.
__device__ __forceinline__ uint32_t unpack_uniform_u8x4_biased32(uint32_t raw) {
    return raw & 0x3F3F3F3Fu;
}

// Computes 4 exact `+63`-biased signed `int8` entries `(63 + u[p] - u[q]) in [0, 126]` in parallel
// for 4 packed biased-unsigned bytes `vp, vq in [0, 63]` in ONE SASS `IADD3` (`vp - vq + 0x3F3F3F3F`).
// Because `63 + vp_i - vq_i in [0, 126]` strictly for every byte lane (and `63` fits signed `int7`
// `[-64, +63]`), there is mathematically zero cross-byte borrow or carry contamination.
__device__ __forceinline__ uint32_t swar_add63_sub_i8x4(uint32_t vp, uint32_t vq) {
    return (vp + 0x3F3F3F3Fu) - vq;
}

// Architecture-dispatched 16x32 transposed basis load (`32 lanes x 16 B = 512 B`):
//   - `sm_120a`: `ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8` (direct MMA byte order!)
//   - `sm_80/86/89`: `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (deinterleaved in finish_diff)
template <uint32_t IMM_OFF>
__device__ __forceinline__ void ldsm_16x32_imm(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if TOMINER_COMPACT128_USE_LDSM_B8
    tominer::mma::ldmatrix_m16n16_x2_trans_b8_smem_imm<IMM_OFF>(r0, r1, r2, r3, smem_addr);
#else
    ldmatrix_x4_trans_smem_imm<IMM_OFF>(r0, r1, r2, r3, smem_addr);
#endif
}

// Reads `%tid.x` via a pinned inline asm so LLVM never keeps `tid` in a GPR across the inner GEMM loop.
__device__ __forceinline__ uint32_t read_tid_pinned() {
#if defined(__CUDA_ARCH__)
    uint32_t t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
#else
    return threadIdx.x;
#endif
}

// Completes one 2-register half of `(63 + U[p] - U[q])` in exact `mma.m16n8k32.row.col.s8` layout:
//   - On `sm_120a`: 2x `IADD3` + 0 `PRMT`
//   - On `sm_80/86/89`: 2x `IADD3` + 2x `PRMT` (`0x6420` / `0x7531`)
// Splitting `finish_diff_16x32` into two halves cuts peak temp regs by 2 on `compute_80` and allows
// interleaving IMMAs right between the two halves.
__device__ __forceinline__ void finish_diff_half(
    uint32_t& r_even, uint32_t& r_odd,
    uint32_t p_lo, uint32_t p_hi,
    uint32_t q_lo, uint32_t q_hi
) {
    uint32_t d0 = swar_add63_sub_i8x4(p_lo, q_lo);
    uint32_t d1 = swar_add63_sub_i8x4(p_hi, q_hi);
#if TOMINER_COMPACT128_USE_LDSM_B8
    r_even = d0;
    r_odd  = d1;
#else
    r_even = tominer::mma::byte_perm_imm<0x6420u>(d0, d1);
    r_odd  = tominer::mma::byte_perm_imm<0x7531u>(d0, d1);
#endif
}

// Completes `(63 + U[p] - U[q])` in exact `mma.m16n8k32.row.col.s8` fragment layout:
//   - For `A` (16x32):        `{a0, a1, a2, a3} = {r0, r1, r2, r3}`
//   - For `B` (two 8x32):     `bn_even = {r0, r2}`, `bn_odd = {r1, r3}`
__device__ __forceinline__ void finish_diff_16x32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3
) {
    finish_diff_half(r0, r1, p0, p1, q0, q1);
    finish_diff_half(r2, r3, p2, p3, q2, q3);
}

// Packs 16 basis bytes (`lo[0..7]` for `elem g`, `hi[0..7]` for `elem g+8`) into one `uint4`
// matching the target architecture's `ldmatrix` byte layout:
//   - `sm_120a`:     split-half  `[lo0..lo7, hi0..hi7]`
//   - `sm_80/86/89`: interleaved `[lo0, hi0, lo1, hi1, ..., lo7, hi7]`
__device__ __forceinline__ uint4 pack_strip16_u4(const uint8_t lo[8], const uint8_t hi[8]) {
#if TOMINER_COMPACT128_USE_LDSM_B8
    uint32_t w0 = static_cast<uint32_t>(lo[0])
                | (static_cast<uint32_t>(lo[1]) << 8)
                | (static_cast<uint32_t>(lo[2]) << 16)
                | (static_cast<uint32_t>(lo[3]) << 24);
    uint32_t w1 = static_cast<uint32_t>(lo[4])
                | (static_cast<uint32_t>(lo[5]) << 8)
                | (static_cast<uint32_t>(lo[6]) << 16)
                | (static_cast<uint32_t>(lo[7]) << 24);
    uint32_t w2 = static_cast<uint32_t>(hi[0])
                | (static_cast<uint32_t>(hi[1]) << 8)
                | (static_cast<uint32_t>(hi[2]) << 16)
                | (static_cast<uint32_t>(hi[3]) << 24);
    uint32_t w3 = static_cast<uint32_t>(hi[4])
                | (static_cast<uint32_t>(hi[5]) << 8)
                | (static_cast<uint32_t>(hi[6]) << 16)
                | (static_cast<uint32_t>(hi[7]) << 24);
    return pack_u4(w0, w1, w2, w3);
#else
    uint32_t w0 = static_cast<uint32_t>(lo[0])
                | (static_cast<uint32_t>(hi[0]) << 8)
                | (static_cast<uint32_t>(lo[1]) << 16)
                | (static_cast<uint32_t>(hi[1]) << 24);
    uint32_t w1 = static_cast<uint32_t>(lo[2])
                | (static_cast<uint32_t>(hi[2]) << 8)
                | (static_cast<uint32_t>(lo[3]) << 16)
                | (static_cast<uint32_t>(hi[3]) << 24);
    uint32_t w2 = static_cast<uint32_t>(lo[4])
                | (static_cast<uint32_t>(hi[4]) << 8)
                | (static_cast<uint32_t>(lo[5]) << 16)
                | (static_cast<uint32_t>(hi[5]) << 24);
    uint32_t w3 = static_cast<uint32_t>(lo[6])
                | (static_cast<uint32_t>(hi[6]) << 8)
                | (static_cast<uint32_t>(lo[7]) << 16)
                | (static_cast<uint32_t>(hi[7]) << 24);
    return pack_u4(w0, w1, w2, w3);
#endif
}

// Interleaved 6-step `lop3.b32` (2 ops per step, 12 ops total) fold of ONE `am` slot
// (`acc[0..5][SLOT][0..3]` = 24 words) so at most 2 INT32 ALU instructions execute between
// consecutive IMMAs (eliminating 12-op `LOP3` issue stalls on half-rate INT32 `sm_86`/`sm_89`).
template <uint32_t SLOT, bool IS_INIT, uint32_t STEP>
__device__ __forceinline__ void fold_24_lop3_step(
    const int32_t acc[6][8][4], uint32_t& f0, uint32_t& f1, uint32_t& out
) {
    using tominer::mma::lop3_xor3;
    if constexpr (STEP == 0u) {
        if constexpr (IS_INIT) {
            f0 = static_cast<uint32_t>(acc[0][SLOT][0]) ^ static_cast<uint32_t>(acc[0][SLOT][1]);
        } else {
            f0 = lop3_xor3(out, static_cast<uint32_t>(acc[0][SLOT][0]), static_cast<uint32_t>(acc[0][SLOT][1]));
        }
        f1 = lop3_xor3(static_cast<uint32_t>(acc[0][SLOT][2]), static_cast<uint32_t>(acc[0][SLOT][3]), static_cast<uint32_t>(acc[1][SLOT][0]));
    } else if constexpr (STEP == 1u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[1][SLOT][1]), static_cast<uint32_t>(acc[1][SLOT][2]));
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[1][SLOT][3]), static_cast<uint32_t>(acc[2][SLOT][0]));
    } else if constexpr (STEP == 2u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[2][SLOT][1]), static_cast<uint32_t>(acc[2][SLOT][2]));
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[2][SLOT][3]), static_cast<uint32_t>(acc[3][SLOT][0]));
    } else if constexpr (STEP == 3u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[3][SLOT][1]), static_cast<uint32_t>(acc[3][SLOT][2]));
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[3][SLOT][3]), static_cast<uint32_t>(acc[4][SLOT][0]));
    } else if constexpr (STEP == 4u) {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[4][SLOT][1]), static_cast<uint32_t>(acc[4][SLOT][2]));
        f1 = lop3_xor3(f1, static_cast<uint32_t>(acc[4][SLOT][3]), static_cast<uint32_t>(acc[5][SLOT][0]));
    } else {
        f0 = lop3_xor3(f0, static_cast<uint32_t>(acc[5][SLOT][1]), static_cast<uint32_t>(acc[5][SLOT][2]));
        out = lop3_xor3(f0, f1, static_cast<uint32_t>(acc[5][SLOT][3]));
    }
}

// Slim 2-temp 12-op `lop3.b32` (A ^ B ^ C) fold of ONE `am` slot (`acc[0..5][s][0..3]` = 24 words)
// into a running `init` word (25 -> 1 in exactly 12 `lop3.b32` instructions, zero register pressure).
template <uint32_t SLOT>
__device__ __forceinline__ uint32_t fold_24_lop3_acc(const int32_t acc[6][8][4], uint32_t init) {
    uint32_t f0 = 0u, f1 = 0u, out = init;
    fold_24_lop3_step<SLOT, false, 0u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, false, 1u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, false, 2u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, false, 3u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, false, 4u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, false, 5u>(acc, f0, f1, out);
    return out;
}

// Slim 2-temp 12-op `lop3.b32` initial fold of ONE `am` slot (`acc[0..5][s][0..3]` = 24 words).
template <uint32_t SLOT>
__device__ __forceinline__ uint32_t fold_24_lop3_init(const int32_t acc[6][8][4]) {
    uint32_t f0 = 0u, f1 = 0u, out = 0u;
    fold_24_lop3_step<SLOT, true, 0u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, true, 1u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, true, 2u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, true, 3u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, true, 4u>(acc, f0, f1, out);
    fold_24_lop3_step<SLOT, true, 5u>(acc, f0, f1, out);
    return out;
}

}  // namespace compact128
}  // namespace tominer

#endif  // TOMINER_CUDA_COMPACT128_COMMON_CUH
