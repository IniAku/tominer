// Clean-room NVIDIA Ada Lovelace (`sm_89`, Flagship RTX 4080 AD103 / RTX 4090) NoisyGEMM Kernel.
// Compiled for both stock and `-DPRL_MEM405=1 -DPRL_L2_PERSIST=1` (64 MB L2 A-band persistence).
// Exports both `prl_gemm_sm89_tile` and `prl_gemm_cond_control` (CUDA 12.4 device-side WHILE cancel node).
#include <cuda_runtime.h>
#include <stdint.h>
#include "common/mma_helpers.cuh"
#include "common/pearl_math.cuh"

using tominer::mma::gemm_m16n8k32_slice_impl;
using tominer::pearl::HitRecord;
using tominer::pearl::ld_global_cv_u32;

#if defined(PRL_MEM405)
static constexpr bool PRL_SM89_LOW_MEMCLK = true;
#else
static constexpr bool PRL_SM89_LOW_MEMCLK = false;
#endif

extern "C" __global__ __launch_bounds__(256, 2)
void prl_gemm_sm89_tile(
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
    gemm_m16n8k32_slice_impl<true, PRL_SM89_LOW_MEMCLK>(
        a_mat, b_t_mat, k_job_words, root_a, root_b, target_be,
        m, n, k, rank, tile_h, tile_w, row_start, row_count,
        nonce_base, nonce_count, job_gen,
        cancel_epoch_ptr, expected_epoch,
        hit_ring, hit_count_ptr, hit_ring_cap
    );
}

// CUDA 12.4 device-side Graph WHILE conditional control node.
// Polls host-pinned `cancel_epoch_ptr` via `ld.global.cv.u32` (PCIe-coherent) and sets the
// graph conditional handle to 1 while `*cancel_epoch_ptr == expected_epoch` and `*remaining_slices > 0`,
// or 0 to terminate the graph WHILE loop cleanly on `clean_jobs` / `pearl.challenge`.
extern "C" __global__ void prl_gemm_cond_control(
    unsigned long long           cond_handle,
    const uint32_t* __restrict__ cancel_epoch_ptr,
    uint32_t                     expected_epoch,
    uint32_t*       __restrict__ remaining_slices
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }

    uint32_t cont = 0u;
    uint32_t rem = (remaining_slices != nullptr) ? *remaining_slices : 0u;
    if (rem > 0u) {
        uint32_t cur_epoch = (cancel_epoch_ptr != nullptr)
            ? ld_global_cv_u32(cancel_epoch_ptr)
            : expected_epoch;
        if (cur_epoch == expected_epoch) {
            cont = 1u;
            *remaining_slices = rem - 1u;
        }
    }

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle), cont);
#else
    (void)cond_handle;
    (void)cont;
#endif
}
