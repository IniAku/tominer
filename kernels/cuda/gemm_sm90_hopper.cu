// Clean-room NVIDIA Hopper (`sm_90a`, H100 / H200) NoisyGEMM + Jackpot Kernels (`P1-3`).
// Supports `16x16`, `8x16`, `8x32`, `16x12`, and `2x64` native Tensor Core macro-tiled paths
// (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with exact 32-bit wrapping),
// `100%` SMEM carveout hints, and TMA / `CUtensorMap` descriptor-ready entry point
// (`prl_gemm_sm90_tma_tile`) compiling cleanly under both `nvcc` (`sm_90a`) and `--clang-ptx`.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/mma_helpers.cuh"

using tominer::mma::gemm_m16n8k32_slice_impl;
using tominer::pearl::HitRecord;

// Host-side `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)` hint.
static constexpr uint32_t PRL_SM90_PREFERRED_SMEM_CARVEOUT_PCT = 100u;

extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_sm90_tile(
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
    gemm_m16n8k32_slice_impl<true, false>(
        noise_a, noise_b_t, a_noise_seed_words, bound_le_words,
        search_m, n, k, rank, tile_h, tile_w, row_start, row_count,
        nonce, job_gen, cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap
    );
}

// Hopper (`sm_90a`) TMA / `CUtensorMap` descriptor-ready entry point with `100%` SMEM carveout
// and native `2x64` (`M=4096, N=262144..393216, K=4096`) macro-tiled Tensor Core dispatch.
// Accepts optional device-mapped `CUtensorMap` descriptors (`tma_desc_a`, `tma_desc_b`) encoded
// via `cuTensorMapEncodeTiled` alongside backing device pointers for portable `--clang-ptx` parity.
extern "C" __global__ __launch_bounds__(256, 1)
void prl_gemm_sm90_tma_tile(
    const void*     __restrict__ tma_desc_a,
    const void*     __restrict__ tma_desc_b,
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
    // Prefetch TMA descriptors into L2 constant cache on `sm_90a+` when provided.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (tma_desc_a != nullptr && threadIdx.x == 0u) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"(tma_desc_a));
    }
    if (tma_desc_b != nullptr && threadIdx.x == 1u) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"(tma_desc_b));
    }
#else
    (void)tma_desc_a;
    (void)tma_desc_b;
#endif
    (void)PRL_SM90_PREFERRED_SMEM_CARVEOUT_PCT;

    gemm_m16n8k32_slice_impl<true, false>(
        noise_a, noise_b_t, a_noise_seed_words, bound_le_words,
        search_m, n, k, rank, tile_h, tile_w, row_start, row_count,
        nonce, job_gen, cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap
    );
}
