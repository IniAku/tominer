// Clean-room portable forward-compatibility NVIDIA PTX NoisyGEMM Kernel (`compute_80`/`89`/`90`).
// Driver-JITted for future `sm_12x`/`sm_130+` GPUs and strictly gated on extended
// multi-geometry `pow_ref` startup qualification before mining real shares.
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/mma_helpers.cuh"

using tominer::mma::gemm_m16n8k32_slice_impl;
using tominer::pearl::HitRecord;

extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_ptx_tile(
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
