// Clean-room Tier-1 AMDGPU HIP Jobprep, Merkle Commitment & Pearl Noise Expansion Kernels.
// Exact bit-for-bit parity with `pow_ref.rs` / `pearl-blake3` / `zk-pow::circuit::pearl_noise`.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "common/blake3_device.h"
#include "common/pearl_math.h"

using namespace tominer::blake3;
using namespace tominer::pearl;

// Computes the 8 leaf CVs of the 8,192 B zero-seed prefix and its 3-level subtree root.
// Expected launch: grid=(1,1,1), block=(>=8,1,1).
extern "C" __global__ void prl_jobprep_zero_cv(
    const uint32_t* __restrict__ k_job_words,
    uint32_t*       __restrict__ out_zero_cvs,
    uint32_t*       __restrict__ out_subtree_root
) {
    if (blockIdx.x != 0u) {
        return;
    }

    __shared__ uint32_t s_k_job[8];
    __shared__ uint32_t s_lvl0[8][8];
    __shared__ uint32_t s_lvl1[4][8];
    __shared__ uint32_t s_lvl2[2][8];

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_k_job[tid] = k_job_words[tid];
    }
    __syncthreads();

    if (tid < 8u) {
        uint32_t cv[8];
        blake3_keyed_zero_chunk_cv(s_k_job, static_cast<uint64_t>(tid), cv);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s_lvl0[tid][w] = cv[w];
            out_zero_cvs[tid * 8u + w] = cv[w];
        }
    }
    __syncthreads();

    if (tid < 4u) {
        uint32_t parent[8];
        blake3_keyed_parent_cv(s_k_job, s_lvl0[tid * 2u], s_lvl0[tid * 2u + 1u], false, parent);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s_lvl1[tid][w] = parent[w];
        }
    }
    __syncthreads();

    if (tid < 2u) {
        uint32_t parent[8];
        blake3_keyed_parent_cv(s_k_job, s_lvl1[tid * 2u], s_lvl1[tid * 2u + 1u], false, parent);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s_lvl2[tid][w] = parent[w];
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t root[8];
        blake3_keyed_parent_cv(s_k_job, s_lvl2[0], s_lvl2[1], true, root);
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            out_subtree_root[w] = root[w];
        }
    }
}

// Computes keyed BLAKE3 chunk chaining values for `total_leaves` all-zero 1024-byte leaves.
extern "C" __global__ void prl_jobprep_zero_leaf_cvs(
    const uint32_t* __restrict__ k_job_words,
    uint32_t*       __restrict__ out_leaf_cvs,
    uint64_t                     total_leaves
) {
    __shared__ uint32_t s_k_job[8];
    if (threadIdx.x < 8u) {
        s_k_job[threadIdx.x] = k_job_words[threadIdx.x];
    }
    __syncthreads();

    uint64_t leaf_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (leaf_idx >= total_leaves) {
        return;
    }

    uint32_t cv[8];
    blake3_keyed_zero_chunk_cv(s_k_job, leaf_idx, cv);

    uint32_t* dst_cv = out_leaf_cvs + leaf_idx * 8ull;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        dst_cv[w] = cv[w];
    }
}

// Folds one level of the binary keyed BLAKE3 Merkle tree.
// Matches `pearl-blake3::MerkleTree`: odd trailing nodes are promoted unchanged (`out[last] = in[last]`).
// Set `is_root != 0` on the final 2->1 reduction level.
extern "C" __global__ void prl_jobprep_merkle_level(
    const uint32_t* __restrict__ k_job_words,
    const uint32_t* __restrict__ in_nodes,
    uint32_t*       __restrict__ out_nodes,
    uint64_t                     in_count,
    uint32_t                     is_root
) {
    __shared__ uint32_t s_k_job[8];
    if (threadIdx.x < 8u) {
        s_k_job[threadIdx.x] = k_job_words[threadIdx.x];
    }
    __syncthreads();

    uint64_t out_count = (in_count + 1ull) >> 1;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= out_count) {
        return;
    }

    uint64_t left_idx = idx << 1;
    uint64_t right_idx = left_idx + 1ull;
    const uint32_t* left_ptr = in_nodes + left_idx * 8ull;

    uint32_t left_cv[8];
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        left_cv[w] = left_ptr[w];
    }

    uint32_t parent_cv[8];
    if (right_idx < in_count) {
        uint32_t right_cv[8];
        const uint32_t* right_ptr = in_nodes + right_idx * 8ull;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            right_cv[w] = right_ptr[w];
        }
        blake3_keyed_parent_cv(s_k_job, left_cv, right_cv, is_root != 0u, parent_cv);
    } else {
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            parent_cv[w] = left_cv[w];
        }
    }

    uint32_t* dst = out_nodes + idx * 8ull;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        dst[w] = parent_cv[w];
    }
}

// Generates `k` sparse difference permutation pairs `[pos_idx, neg_idx]` in `0..rank`,
// stored as interleaved `u32` pairs `out_perm_pairs[2*c + 0..1]` (`prepend_index = 1`).
extern "C" __global__ void prl_jobprep_gen_perm(
    const uint32_t* __restrict__ key_words,
    uint32_t                     is_b,
    uint32_t                     k,
    uint32_t                     rank,
    uint32_t*       __restrict__ out_perm_pairs
) {
    __shared__ uint32_t s_key[8];
    if (threadIdx.x < 8u) {
        s_key[threadIdx.x] = key_words[threadIdx.x];
    }
    __syncthreads();

    uint32_t num_hashes = (k + 7u) >> 3;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_hashes) {
        return;
    }

    uint32_t digest[8];
    get_random_hash_words(idx, is_b, s_key, 1u, digest);

    uint32_t rank_mask = rank - 1u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t c = (idx << 3) + j;
        if (c < k) {
            uint32_t rand_u32 = digest[j];
            uint32_t first_idx = rand_u32 & rank_mask;
            uint32_t second_idx = first_idx ^ (1u + mul_hi_u32(rank_mask, rand_u32));
            out_perm_pairs[(c << 1) + 0u] = first_idx;
            out_perm_pairs[(c << 1) + 1u] = second_idx;
        }
    }
}

// Expands `num_rows x rank` uniform noise (`prepend_index = 0`) into `num_rows x k` signed
// `int8_t` matrix via sparse permutation differences (`v[pos] - v[neg]`).
// Launch: grid=(num_rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ void prl_jobprep_expand_noise(
    const uint32_t* __restrict__ key_words,
    uint32_t                     is_b,
    const uint32_t* __restrict__ perm_pairs,
    uint32_t                     num_rows,
    uint32_t                     k,
    uint32_t                     rank,
    int8_t*         __restrict__ out_matrix
) {
    uint32_t row_idx = blockIdx.x;
    if (row_idx >= num_rows || rank > 2048u || (rank & 31u) != 0u) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ int8_t   s_uniform[2048];

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_key[tid] = key_words[tid];
    }
    __syncthreads();

    uint32_t hashes_per_row = rank >> 5;
    uint32_t start_blk = row_idx * hashes_per_row;
    for (uint32_t h = tid; h < hashes_per_row; h += blockDim.x) {
        uint32_t digest[8];
        get_random_hash_words(start_blk + h, is_b, s_key, 0u, digest);
        uint32_t base = h << 5;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t raw = digest[w];
            s_uniform[base + (w << 2) + 0u] = static_cast<int8_t>(static_cast<int32_t>(raw & 0x3Fu) - 32);
            s_uniform[base + (w << 2) + 1u] = static_cast<int8_t>(static_cast<int32_t>((raw >> 8) & 0x3Fu) - 32);
            s_uniform[base + (w << 2) + 2u] = static_cast<int8_t>(static_cast<int32_t>((raw >> 16) & 0x3Fu) - 32);
            s_uniform[base + (w << 2) + 3u] = static_cast<int8_t>(static_cast<int32_t>((raw >> 24) & 0x3Fu) - 32);
        }
    }
    __syncthreads();

    int8_t* dst = out_matrix + static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(k);
    uint32_t k_words = k >> 2;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t w = tid; w < k_words; w += blockDim.x) {
        uint32_t c_base = w << 2;
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t c = c_base + b;
            uint32_t pos_idx = perm_pairs[(c << 1) + 0u];
            uint32_t neg_idx = perm_pairs[(c << 1) + 1u];
            int8_t diff = static_cast<int8_t>(
                static_cast<int32_t>(s_uniform[pos_idx]) - static_cast<int32_t>(s_uniform[neg_idx])
            );
            packed |= static_cast<uint32_t>(static_cast<uint8_t>(diff)) << (b << 3);
        }
        dst_u32[w] = packed;
    }

    uint32_t tail_start = k_words << 2;
    for (uint32_t c = tail_start + tid; c < k; c += blockDim.x) {
        uint32_t pos_idx = perm_pairs[(c << 1) + 0u];
        uint32_t neg_idx = perm_pairs[(c << 1) + 1u];
        dst[c] = static_cast<int8_t>(
            static_cast<int32_t>(s_uniform[pos_idx]) - static_cast<int32_t>(s_uniform[neg_idx])
        );
    }
}

// -----------------------------------------------------------------------------
// Rank-128 Basis-Gather & Fused Packing Kernels (P1-1 / P1-2)
// -----------------------------------------------------------------------------

// Generates rank-128 (or any multiple-of-32 rank) column basis `U_B` (`num_cols x rank` `int8_t`
// in `[-32, 31]`), fitting `N = 262,144` into `32 MiB` inside RDNA2's `96 MiB` Infinity Cache.
// Launch: grid=(ceil(num_cols * (rank / 32) / 256), 1, 1), block=(256, 1, 1).
extern "C" __global__ void prl_hip_gen_basis_b(
    const uint32_t* __restrict__ b_key_words,
    uint32_t                     num_cols,
    uint32_t                     rank,
    int8_t*         __restrict__ out_basis_b
) {
    if (rank == 0u || (rank & 31u) != 0u) {
        return;
    }
    __shared__ uint32_t s_key[8];
    if (threadIdx.x < 8u) {
        s_key[threadIdx.x] = b_key_words[threadIdx.x];
    }
    __syncthreads();

    uint64_t hashes_per_col = static_cast<uint64_t>(rank >> 5);
    uint64_t total_blocks   = static_cast<uint64_t>(num_cols) * hashes_per_col;
    uint64_t blk            = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blocks) {
        return;
    }

    uint32_t digest[8];
    get_random_hash_words(static_cast<uint32_t>(blk), 1u, s_key, 0u, digest);

    uint4 v0 = {
        pack_uniform_i8x4(digest[0]),
        pack_uniform_i8x4(digest[1]),
        pack_uniform_i8x4(digest[2]),
        pack_uniform_i8x4(digest[3])
    };
    uint4 v1 = {
        pack_uniform_i8x4(digest[4]),
        pack_uniform_i8x4(digest[5]),
        pack_uniform_i8x4(digest[6]),
        pack_uniform_i8x4(digest[7])
    };

    uint4* dst = reinterpret_cast<uint4*>(out_basis_b + (blk << 5));
    dst[0] = v0;
    dst[1] = v1;
}

// Generates compact `K x 2` `uint8_t` sparse difference pairs packed as `uint16_t`
// (`low byte = pos_idx`, `high byte = neg_idx`) for `rank <= 256` (typically `rank == 128`).
// Launch: grid=(ceil(ceil(k / 8) / 256), 1, 1), block=(256, 1, 1).
extern "C" __global__ void prl_hip_gen_pairs(
    const uint32_t* __restrict__ key_words,
    uint32_t                     is_b,
    uint32_t                     k,
    uint32_t                     rank,
    uint16_t*       __restrict__ out_pairs_u8
) {
    if (rank == 0u || rank > 256u) {
        return;
    }
    __shared__ uint32_t s_key[8];
    if (threadIdx.x < 8u) {
        s_key[threadIdx.x] = key_words[threadIdx.x];
    }
    __syncthreads();

    uint32_t num_hashes = (k + 7u) >> 3;
    uint32_t idx        = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_hashes) {
        return;
    }

    uint32_t digest[8];
    get_random_hash_words(idx, is_b, s_key, 1u, digest);

    uint32_t rank_mask = rank - 1u;
    uint32_t c_base    = idx << 3;
    if (c_base + 8u <= k) {
        uint32_t packed[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t r0 = digest[p * 2u + 0u];
            uint32_t f0 = r0 & rank_mask;
            uint32_t s0 = f0 ^ (1u + mul_hi_u32(rank_mask, r0));
            uint32_t pair0 = (f0 & 0xFFu) | ((s0 & 0xFFu) << 8);

            uint32_t r1 = digest[p * 2u + 1u];
            uint32_t f1 = r1 & rank_mask;
            uint32_t s1 = f1 ^ (1u + mul_hi_u32(rank_mask, r1));
            uint32_t pair1 = (f1 & 0xFFu) | ((s1 & 0xFFu) << 8);

            packed[p] = pair0 | (pair1 << 16);
        }
        *reinterpret_cast<uint4*>(out_pairs_u8 + c_base) =
            uint4{packed[0], packed[1], packed[2], packed[3]};
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t c = c_base + j;
            if (c < k) {
                uint32_t r = digest[j];
                uint32_t f = r & rank_mask;
                uint32_t s = f ^ (1u + mul_hi_u32(rank_mask, r));
                out_pairs_u8[c] = static_cast<uint16_t>((f & 0xFFu) | ((s & 0xFFu) << 8));
            }
        }
    }
}

// Fused per-nonce `A` basis (`U_A`, `search_m x rank` `int8_t`) and compact pair table (`pairs_a`,
// `k` packed `uint16_t`) generator in a single kernel launch.
// Either `out_basis_a` or `out_pairs_a` may be null to skip that output.
// Launch: total_work = (out_basis_a ? search_m*(rank/32) : 0) + (out_pairs_a ? ceil(k/8) : 0),
//         grid=(ceil(total_work / 256), 1, 1), block=(256, 1, 1).
extern "C" __global__ void prl_hip_seeds_pack_a(
    const uint32_t* __restrict__ a_key_words,
    uint32_t                     search_m,
    uint32_t                     k,
    uint32_t                     rank,
    int8_t*         __restrict__ out_basis_a,
    uint16_t*       __restrict__ out_pairs_a
) {
    if (rank == 0u || rank > 256u || (rank & 31u) != 0u) {
        return;
    }
    __shared__ uint32_t s_key[8];
    if (threadIdx.x < 8u) {
        s_key[threadIdx.x] = a_key_words[threadIdx.x];
    }
    __syncthreads();

    uint64_t a_blocks = (out_basis_a != nullptr)
        ? (static_cast<uint64_t>(search_m) * static_cast<uint64_t>(rank >> 5))
        : 0ull;
    uint64_t p_blocks = (out_pairs_a != nullptr)
        ? static_cast<uint64_t>((k + 7u) >> 3)
        : 0ull;
    uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (gid < a_blocks) {
        uint32_t digest[8];
        get_random_hash_words(static_cast<uint32_t>(gid), 0u, s_key, 0u, digest);
        uint4 v0 = {
            pack_uniform_i8x4(digest[0]),
            pack_uniform_i8x4(digest[1]),
            pack_uniform_i8x4(digest[2]),
            pack_uniform_i8x4(digest[3])
        };
        uint4 v1 = {
            pack_uniform_i8x4(digest[4]),
            pack_uniform_i8x4(digest[5]),
            pack_uniform_i8x4(digest[6]),
            pack_uniform_i8x4(digest[7])
        };
        uint4* dst = reinterpret_cast<uint4*>(out_basis_a + (gid << 5));
        dst[0] = v0;
        dst[1] = v1;
        return;
    }

    uint64_t p_idx = gid - a_blocks;
    if (p_idx < p_blocks) {
        uint32_t digest[8];
        get_random_hash_words(static_cast<uint32_t>(p_idx), 0u, s_key, 1u, digest);
        uint32_t rank_mask = rank - 1u;
        uint32_t c_base    = static_cast<uint32_t>(p_idx) << 3;
        if (c_base + 8u <= k) {
            uint32_t packed[4];
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint32_t r0 = digest[p * 2u + 0u];
                uint32_t f0 = r0 & rank_mask;
                uint32_t s0 = f0 ^ (1u + mul_hi_u32(rank_mask, r0));
                uint32_t pair0 = (f0 & 0xFFu) | ((s0 & 0xFFu) << 8);

                uint32_t r1 = digest[p * 2u + 1u];
                uint32_t f1 = r1 & rank_mask;
                uint32_t s1 = f1 ^ (1u + mul_hi_u32(rank_mask, r1));
                uint32_t pair1 = (f1 & 0xFFu) | ((s1 & 0xFFu) << 8);

                packed[p] = pair0 | (pair1 << 16);
            }
            *reinterpret_cast<uint4*>(out_pairs_a + c_base) =
                uint4{packed[0], packed[1], packed[2], packed[3]};
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t c = c_base + j;
                if (c < k) {
                    uint32_t r = digest[j];
                    uint32_t f = r & rank_mask;
                    uint32_t s = f ^ (1u + mul_hi_u32(rank_mask, r));
                    out_pairs_a[c] = static_cast<uint16_t>((f & 0xFFu) | ((s & 0xFFu) << 8));
                }
            }
        }
    }
}

// Pre-packs dense `noise_b_t` (`n x k`) once per job into K-major GFX12 Wave32 WMMA panels:
//   panel[(k16 * (n / 16) + n16) * 32 + (half * 16 + col16)] = 8 contiguous K-bytes (`int32x2_t`)
// allowing RDNA4 Variant A (`prl_gemm_rdna4_wmma_lean_slice`) to issue coalesced `global_load_b64`
// directly into WMMA operands with zero B-LDS footprint.
// Launch: grid=(n / 16, k / 16, 1), block=(32, 1, 1).
extern "C" __global__ void prl_hip_pack_b_kmajor(
    const int8_t* __restrict__ noise_b_t,
    uint32_t                   n,
    uint32_t                   k,
    int8_t*       __restrict__ out_b_packed
) {
    uint32_t n16    = blockIdx.x;
    uint32_t k16    = blockIdx.y;
    uint32_t num_n  = n >> 4;
    uint32_t num_k  = k >> 4;
    if (n16 >= num_n || k16 >= num_k) {
        return;
    }
    uint32_t lane   = threadIdx.x & 31u;
    uint32_t col16  = lane & 15u;
    uint32_t half   = lane >> 4;
    uint32_t col    = (n16 << 4) + col16;
    uint32_t k_off  = (k16 << 4) + (half << 3);

    uint64_t src_off = static_cast<uint64_t>(col) * static_cast<uint64_t>(k) + k_off;
    uint2 val = *reinterpret_cast<const uint2*>(noise_b_t + src_off);

    uint64_t panel_idx = static_cast<uint64_t>(k16) * static_cast<uint64_t>(num_n) + n16;
    uint64_t dst_off   = ((panel_idx << 5) + lane) << 3;
    *reinterpret_cast<uint2*>(out_b_packed + dst_off) = val;
}
