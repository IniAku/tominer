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
    const int8_t*   __restrict__ a_mat,
    const int8_t*   __restrict__ b_t_mat,
    const uint32_t* __restrict__ k_job_words,
    const uint8_t*  __restrict__ root_a,
    const uint8_t*  __restrict__ root_b,
    const uint8_t*  __restrict__ target_be,
    uint32_t                     m,
    uint32_t                     n,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t                     tile_h,
    uint32_t                     tile_w,
    uint32_t                     row_start,
    uint32_t                     row_count,
    uint64_t                     nonce_base,
    uint32_t                     nonce_count,
    uint64_t                     job_gen,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    HitRecord*      __restrict__ hit_ring,
    uint32_t*       __restrict__ hit_count_ptr,
    uint32_t                     hit_ring_cap
) {
    gemm_m16n8k32_slice_impl<true, false>(
        a_mat, b_t_mat, k_job_words, root_a, root_b, target_be,
        m, n, k, rank, tile_h, tile_w, row_start, row_count,
        nonce_base, nonce_count, job_gen,
        cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap
    );
}
