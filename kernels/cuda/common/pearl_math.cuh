// Clean-room PearlHash / NoisyGEMM mathematical constants, noise mixer,
// target comparison, PTX cache-bypass helpers, and host/device HitRecord ABI.
// Exact bit-for-bit mirror of `kernels/hip/common/pearl_math.h` and `pow_ref.rs`.
#ifndef TOMINER_CUDA_PEARL_MATH_CUH
#define TOMINER_CUDA_PEARL_MATH_CUH

#include <stdint.h>
#include "common/blake3_device.cuh"

namespace tominer {
namespace pearl {

// "TOMINER-PEARL-JOB-DOMAIN-V1\0\0\0\0\0" as 8 little-endian u32 words.
static constexpr uint32_t KEY_PEARL_JOB_DOMAIN_WORDS[8] = {
    0x494D4F54u, 0x2D52454Eu, 0x52414550u, 0x4F4A2D4Cu,
    0x4F442D42u, 0x4E49414Du, 0x0031562Du, 0x00000000u
};

// "TOMINER-PEARL-TICKET-DIGEST-V1\0\0" as 8 little-endian u32 words.
static constexpr uint32_t KEY_PEARL_TICKET_DOMAIN_WORDS[8] = {
    0x494D4F54u, 0x2D52454Eu, 0x52414550u, 0x49542D4Cu,
    0x54454B43u, 0x4749442Du, 0x2D545345u, 0x00003156u
};

// Quantize raw byte to signed int7 in [-64, 63].
__device__ __forceinline__ int8_t quantize_int7(uint8_t b) {
    return static_cast<int8_t>(static_cast<int32_t>(b & 0x7Fu) - 64);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, uint32_t s) {
    s &= 31u;
    return s ? ((v << s) | (v >> (32u - s))) : v;
}

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ int32_t pearl_noise32(
    const uint32_t s[8],
    uint32_t row,
    uint32_t col
) {
    uint32_t x = s[0]
               ^ (row * 0x9E3779B1u)
               ^ (col * 0x85EBCA77u)
               ^ rotl32(s[1], row)
               ^ rotl32(s[2], col);
    return static_cast<int32_t>(mix32(x));
}

// Compute per-nonce seed S_nu (8 LE u32 words) from K_job, nonce, and geometry.
__device__ __forceinline__ void compute_nonce_seed(
    const uint32_t k_job_words[8],
    uint64_t nonce,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t rank,
    uint32_t out_s_nu[8]
) {
    uint8_t msg[24];
    blake3::store_le64(msg + 0,  nonce);
    blake3::store_le32(msg + 8,  m);
    blake3::store_le32(msg + 12, n);
    blake3::store_le32(msg + 16, k);
    blake3::store_le32(msg + 20, rank);

    uint8_t digest[32];
    blake3::blake3_keyed_hash_short(k_job_words, msg, 24u, digest);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_s_nu[i] = blake3::load_le32(digest + (i << 2));
    }
}

// Big-endian lexicographic comparison: returns true iff digest <= target_be.
__device__ __forceinline__ bool meets_target_be(
    const uint8_t digest[32],
    const uint8_t target_be[32]
) {
    for (uint32_t i = 0; i < 32u; ++i) {
        if (digest[i] < target_be[i]) {
            return true;
        }
        if (digest[i] > target_be[i]) {
            return false;
        }
    }
    return true;
}

// Cache-volatile global load bypassing L1 for host-pinned cancel_epoch / DRAM verify.
__device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    asm volatile("ld.global.cv.u32 %0, [%1];\n" : "=r"(val) : "l"(ptr));
    return val;
#else
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

// Write-through global store bypassing L1 for physical DRAM stress verification.
__device__ __forceinline__ void st_global_wt_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

// Host/device shared hit record appended atomically to the pinned hit ring.
struct alignas(8) HitRecord {
    uint64_t nonce;
    uint32_t tile_row;
    uint32_t tile_col;
    uint8_t  ticket_digest[32];
    int32_t  sample_words[8];
    uint64_t job_gen;
    uint64_t _pad;
};

static_assert(sizeof(HitRecord) == 96, "HitRecord must be exactly 96 bytes");
static_assert(alignof(HitRecord) == 8, "HitRecord must be 8-byte aligned");

// Shared epilogue: evaluates `nonce_count` nonces over the already-computed `cell_acc`
// (for `tid < tile_cells`), computes C_tile + D_ticket, and appends hits to `hit_ring`.
__device__ __forceinline__ void evaluate_nonces_and_emit_hits(
    uint32_t                     tid,
    uint32_t                     tile_cells,
    uint32_t                     row_base,
    uint32_t                     col_base,
    uint32_t                     tr,
    uint32_t                     tc,
    int32_t                      cell_acc,
    const uint32_t               s_k_job[8],
    const uint8_t                s_root_a[32],
    const uint8_t                s_root_b[32],
    const uint8_t                s_target_be[32],
    uint32_t                     m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint64_t                     blk_nonce_base,
    uint32_t                     nonce_count,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap,
    uint32_t                     s_nu[8],
    int32_t                      s_c_tile[256],
    uint32_t&                    s_cancelled
) {
    for (uint32_t ni = 0u; ni < nonce_count; ++ni) {
        if ((ni & 15u) == 0u && cancel_epoch_ptr != nullptr) {
            if (tid == 0u) {
                uint32_t cur_epoch = ld_global_cv_u32(cancel_epoch_ptr);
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
            blake3::blake3_keyed_hash_multi(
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
            blake3::store_le64(ticket_msg + 64u, nonce);
            blake3::store_le32(ticket_msg + 72u, row_base);
            blake3::store_le32(ticket_msg + 76u, col_base);

            uint8_t ticket_digest[32];
            blake3::blake3_keyed_hash_multi(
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

}  // namespace pearl
}  // namespace tominer

#endif  // TOMINER_CUDA_PEARL_MATH_CUH
