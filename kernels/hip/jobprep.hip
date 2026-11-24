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

// Hashes a 1024-byte constant-fill chunk (`fill_byte` across valid bytes up to `total_bytes`,
// zero-padded beyond `total_bytes` on a partial final leaf) with KEYED_HASH (no ROOT flag).
static __device__ __forceinline__ void blake3_keyed_const_chunk_cv_local(
    const uint32_t key_words[8],
    uint8_t fill_byte,
    uint64_t total_bytes,
    uint64_t chunk_counter,
    uint32_t out_cv[8]
) {
    uint32_t cv[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        cv[i] = key_words[i];
    }

    uint64_t leaf_start = chunk_counter << 10;
    uint64_t rem_bytes = (total_bytes > leaf_start) ? (total_bytes - leaf_start) : 0ull;
    uint32_t valid = (rem_bytes >= 1024ull) ? 1024u : static_cast<uint32_t>(rem_bytes);
    uint32_t fill_word = 0x01010101u * static_cast<uint32_t>(fill_byte);

    if (valid == 1024u) {
        uint32_t block[16];
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            block[w] = fill_word;
        }
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            uint32_t flags = FLAG_KEYED_HASH
                           | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                           | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
            uint32_t out16[16];
            blake3_compress(cv, block, chunk_counter, 64u, flags, out16);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                cv[i] = out16[i];
            }
        }
    } else {
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            uint32_t block[16];
            uint32_t blk_start = blk << 6;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                uint32_t w_start = blk_start + (w << 2);
                if (w_start + 4u <= valid) {
                    block[w] = fill_word;
                } else if (w_start >= valid) {
                    block[w] = 0u;
                } else {
                    uint32_t rem = valid - w_start;
                    uint32_t mask = (1u << (rem << 3)) - 1u;
                    block[w] = fill_word & mask;
                }
            }
            uint32_t flags = FLAG_KEYED_HASH
                           | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                           | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
            uint32_t out16[16];
            blake3_compress(cv, block, chunk_counter, 64u, flags, out16);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                cv[i] = out16[i];
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_cv[i] = cv[i];
    }
}

// Computes keyed BLAKE3 chunk chaining values for `total_leaves` constant-fill 1024-byte leaves
// (`base_fill_u32 & 0xFF` across valid bytes up to `total_bytes`, zero-padded past `total_bytes`
// on a partial final leaf). Matches `kernels/cuda/jobprep.cu::prl_jobprep_const_leaf_cvs`.
extern "C" __global__ void prl_jobprep_const_leaf_cvs(
    const uint32_t* __restrict__ k_job_words,
    uint32_t*       __restrict__ out_leaf_cvs,
    uint64_t                     total_leaves,
    uint64_t                     total_bytes,
    uint32_t                     base_fill_u32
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
    blake3_keyed_const_chunk_cv_local(
        s_k_job,
        static_cast<uint8_t>(base_fill_u32 & 0xFFu),
        total_bytes,
        leaf_idx,
        cv
    );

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

// -----------------------------------------------------------------------------
// Rank-Major Unsigned `[0..63]` Basis Generators for RDNA2 SWAR `base_fill = +63`
// -----------------------------------------------------------------------------
// Mathematical equivalence (per byte `p, q` from BLAKE3 digest):
//   `((p & 63) + 63) - (q & 63) == 63 + (((p & 63) - 32) - ((q & 63) - 32))` in `[0, 126]`.
// Across 4 packed bytes in a `uint32_t`, `(u_pos + 0x3F3F3F3Fu) - u_neg` has ZERO cross-byte
// carry (each sum byte in `[63, 126]`) and ZERO cross-byte borrow (each diff byte in `[0, 126]`),
// directly producing valid signed `int8_t` inputs for `v_dot4c_i32_i8` with `base_fill = +63`.

// Generates tile-blocked rank-major unsigned `[0..63]` column basis `U_B`:
//   layout: `out_basis_b_rm[n_tile_256][rank][256 B]` (`32 KiB`/tile at `rank = 128`,
//           `32 MiB` total at `N = 262,144` — 100% resident in RX 6700 XT's 96 MiB Infinity Cache).
// Within each 256-byte rank row, Wave32 lane `L in [0..31]`'s 8-byte `uint2` holds:
//   - bytes `0..3` (`.x`): columns `4*L + {0, 1, 2, 3}`       (cols `0..127`)
//   - bytes `4..7` (`.y`): columns `128 + 4*L + {0, 1, 2, 3}` (cols `128..255`)
// so `prl_gemm_rdna2_dot4_basis_strided_8x16` streams 256 B/wave via coalesced `global_load_dwordx2`
// and writes `B_stage` slots `L` and `L + 32` via bank-conflict-free `ds_write_b128`.
// Out-of-bounds columns (`col >= num_cols`) are zero-padded.
// Launch: grid=(ceil(num_cols / 256), 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_gen_basis_b_rm(
    const uint32_t* __restrict__ b_key_words,
    uint32_t                     num_cols,
    uint32_t                     rank,
    uint8_t*        __restrict__ out_basis_b_rm
) {
    if (rank == 0u || (rank & 31u) != 0u) {
        return;
    }
    uint32_t n_tile = blockIdx.x;
    uint32_t col_tile_base = n_tile << 8;
    if (col_tile_base >= num_cols) {
        return;
    }

    __shared__ uint32_t s_key[8];
    __shared__ alignas(16) uint8_t s_buf[128][132]; // 64 lo cols + 64 hi cols (+128) x 128 ranks

    uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        s_key[tid] = b_key_words[tid];
    }
    __syncthreads();

    uint32_t hashes_per_col = rank >> 5;
    uint64_t tile_byte_base = static_cast<uint64_t>(n_tile) * static_cast<uint64_t>(rank) * 256ull;
    uint8_t* tile_dst = out_basis_b_rm + tile_byte_base;

    uint32_t c_in_q = tid >> 2; // 0..63
    uint32_t h_loc  = tid & 3u; // 0..3

    for (uint32_t r_base = 0u; r_base < rank; r_base += 128u) {
        uint32_t h_base = r_base >> 5;
        uint32_t h_rem  = hashes_per_col - h_base;
        uint32_t h_cnt  = (h_rem < 4u) ? h_rem : 4u;
        uint32_t r_cnt  = h_cnt << 5; // up to 128

        // Two paired passes:
        //   pass 0: lo = cols [0..63]   paired with hi = cols [128..191] -> lanes 0..15  (bytes 0..127)
        //   pass 1: lo = cols [64..127] paired with hi = cols [192..255] -> lanes 16..31 (bytes 128..255)
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            if (h_loc < h_cnt) {
                #pragma unroll
                for (uint32_t half = 0u; half < 2u; ++half) {
                    uint32_t col = col_tile_base + (half << 7) + (pass << 6) + c_in_q;
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_buf[(half << 6) + c_in_q][h_loc << 5]);
                    if (col < num_cols) {
                        uint32_t digest[8];
                        get_random_hash_words(
                            col * hashes_per_col + h_base + h_loc,
                            1u,
                            s_key,
                            0u,
                            digest
                        );
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst32[w] = digest[w] & 0x3F3F3F3Fu;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst32[w] = 0u;
                        }
                    }
                }
            }
            __syncthreads();

            // Each uint4 packs 2 lanes (16 bytes): {lo[0..3], hi[0..3], lo[4..7], hi[4..7]}.
            uint32_t total_u4 = r_cnt << 3; // r_cnt ranks x 8 strips of 16 B (= 128 B/rank)
            for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
                uint32_t r_loc = idx >> 3;
                uint32_t g     = idx & 7u;   // 0..7 -> 8-col group within 64-col half
                uint32_t c0    = g << 3;
                uint32_t w0 = static_cast<uint32_t>(s_buf[c0 + 0u][r_loc])
                            | (static_cast<uint32_t>(s_buf[c0 + 1u][r_loc]) << 8)
                            | (static_cast<uint32_t>(s_buf[c0 + 2u][r_loc]) << 16)
                            | (static_cast<uint32_t>(s_buf[c0 + 3u][r_loc]) << 24);
                uint32_t w1 = static_cast<uint32_t>(s_buf[64u + c0 + 0u][r_loc])
                            | (static_cast<uint32_t>(s_buf[64u + c0 + 1u][r_loc]) << 8)
                            | (static_cast<uint32_t>(s_buf[64u + c0 + 2u][r_loc]) << 16)
                            | (static_cast<uint32_t>(s_buf[64u + c0 + 3u][r_loc]) << 24);
                uint32_t w2 = static_cast<uint32_t>(s_buf[c0 + 4u][r_loc])
                            | (static_cast<uint32_t>(s_buf[c0 + 5u][r_loc]) << 8)
                            | (static_cast<uint32_t>(s_buf[c0 + 6u][r_loc]) << 16)
                            | (static_cast<uint32_t>(s_buf[c0 + 7u][r_loc]) << 24);
                uint32_t w3 = static_cast<uint32_t>(s_buf[64u + c0 + 4u][r_loc])
                            | (static_cast<uint32_t>(s_buf[64u + c0 + 5u][r_loc]) << 8)
                            | (static_cast<uint32_t>(s_buf[64u + c0 + 6u][r_loc]) << 16)
                            | (static_cast<uint32_t>(s_buf[64u + c0 + 7u][r_loc]) << 24);
                uint64_t out_off = static_cast<uint64_t>(r_base + r_loc) * 256ull
                                 + static_cast<uint64_t>((pass << 7) + (g << 4));
                *reinterpret_cast<uint4*>(tile_dst + out_off) = uint4{w0, w1, w2, w3};
            }
            __syncthreads();
        }
    }
}

// Fused per-nonce generator producing tile-blocked rank-major unsigned `[0..63]` `U_A` AND
// compact `pairs_a` (`k` packed `uint16_t`: low byte = pos_idx, high byte = neg_idx).
// Supports multi-nonce batching via `blockIdx.z` (`0 .. batch_size - 1`):
//   - `a_key_words`:    `[batch_size][8]`
//   - `out_basis_a_rm`: `[batch_size][ceil(search_m / 128)][rank][128 rows]` (`16 KiB`/tile at `rank = 128`)
//   - `out_pairs_a`:    `[batch_size][k]`
// Either `out_basis_a_rm` or `out_pairs_a` may be nullptr to skip that output.
// Launch:
//   num_m_tiles  = out_basis_a_rm ? ceil(search_m / 128) : 0
//   num_pair_wgs = out_pairs_a    ? ceil(ceil(k / 8) / 256) : 0
//   grid  = (num_m_tiles + num_pair_wgs, 1, batch_size)
//   block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2)
void prl_hip_seeds_pack_a_rm(
    const uint32_t* __restrict__ a_key_words,
    uint32_t                     search_m,
    uint32_t                     k,
    uint32_t                     rank,
    uint8_t*        __restrict__ out_basis_a_rm,
    uint16_t*       __restrict__ out_pairs_a
) {
    if (rank == 0u || rank > 256u || (rank & 31u) != 0u) {
        return;
    }

    uint32_t batch_idx = blockIdx.z;
    uint32_t tid       = threadIdx.x;

    __shared__ uint32_t s_key[8];
    if (tid < 8u) {
        s_key[tid] = a_key_words[static_cast<uint64_t>(batch_idx) * 8ull + tid];
    }
    __syncthreads();

    uint32_t num_m_tiles = (out_basis_a_rm != nullptr) ? ((search_m + 127u) >> 7) : 0u;

    if (blockIdx.x < num_m_tiles) {
        __shared__ alignas(16) uint8_t s_buf[64][132]; // 64 rows x 128 ranks (+4B pad)

        uint32_t m_tile         = blockIdx.x;
        uint32_t row_tile_base  = m_tile << 7;
        uint32_t hashes_per_row = rank >> 5;
        uint64_t nonce_stride   = static_cast<uint64_t>(num_m_tiles)
                                * static_cast<uint64_t>(rank) * 128ull;
        uint64_t tile_off       = static_cast<uint64_t>(m_tile)
                                * static_cast<uint64_t>(rank) * 128ull;
        uint8_t* tile_dst       = out_basis_a_rm
                                + static_cast<uint64_t>(batch_idx) * nonce_stride
                                + tile_off;

        uint32_t r_in_64 = tid >> 2; // 0..63
        uint32_t h_loc   = tid & 3u; // 0..3

        for (uint32_t r_base = 0u; r_base < rank; r_base += 128u) {
            uint32_t h_base = r_base >> 5;
            uint32_t h_rem  = hashes_per_row - h_base;
            uint32_t h_cnt  = (h_rem < 4u) ? h_rem : 4u;
            uint32_t r_cnt  = h_cnt << 5;

            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                uint32_t row = row_tile_base + (half << 6) + r_in_64;
                if (h_loc < h_cnt) {
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_buf[r_in_64][h_loc << 5]);
                    if (row < search_m) {
                        uint32_t digest[8];
                        get_random_hash_words(
                            row * hashes_per_row + h_base + h_loc,
                            0u,
                            s_key,
                            0u,
                            digest
                        );
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst32[w] = digest[w] & 0x3F3F3F3Fu;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dst32[w] = 0u;
                        }
                    }
                }
                __syncthreads();

                uint32_t total_u4 = r_cnt << 2; // r_cnt ranks x 4 strips of 16 rows
                for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
                    uint32_t r_loc = idx >> 2;
                    uint32_t m16   = (idx & 3u) << 4;
                    uint32_t w0 = static_cast<uint32_t>(s_buf[m16 + 0u][r_loc])
                                | (static_cast<uint32_t>(s_buf[m16 + 1u][r_loc]) << 8)
                                | (static_cast<uint32_t>(s_buf[m16 + 2u][r_loc]) << 16)
                                | (static_cast<uint32_t>(s_buf[m16 + 3u][r_loc]) << 24);
                    uint32_t w1 = static_cast<uint32_t>(s_buf[m16 + 4u][r_loc])
                                | (static_cast<uint32_t>(s_buf[m16 + 5u][r_loc]) << 8)
                                | (static_cast<uint32_t>(s_buf[m16 + 6u][r_loc]) << 16)
                                | (static_cast<uint32_t>(s_buf[m16 + 7u][r_loc]) << 24);
                    uint32_t w2 = static_cast<uint32_t>(s_buf[m16 + 8u][r_loc])
                                | (static_cast<uint32_t>(s_buf[m16 + 9u][r_loc]) << 8)
                                | (static_cast<uint32_t>(s_buf[m16 + 10u][r_loc]) << 16)
                                | (static_cast<uint32_t>(s_buf[m16 + 11u][r_loc]) << 24);
                    uint32_t w3 = static_cast<uint32_t>(s_buf[m16 + 12u][r_loc])
                                | (static_cast<uint32_t>(s_buf[m16 + 13u][r_loc]) << 8)
                                | (static_cast<uint32_t>(s_buf[m16 + 14u][r_loc]) << 16)
                                | (static_cast<uint32_t>(s_buf[m16 + 15u][r_loc]) << 24);
                    uint64_t out_off = static_cast<uint64_t>(r_base + r_loc) * 128ull
                                     + static_cast<uint64_t>((half << 6) + m16);
                    *reinterpret_cast<uint4*>(tile_dst + out_off) = uint4{w0, w1, w2, w3};
                }
                __syncthreads();
            }
        }
        return;
    }

    if (out_pairs_a == nullptr) {
        return;
    }

    uint32_t num_hashes = (k + 7u) >> 3;
    uint32_t p_wg       = blockIdx.x - num_m_tiles;
    uint32_t p_idx      = (p_wg << 8) + tid;
    if (p_idx >= num_hashes) {
        return;
    }

    uint16_t* dst_pairs = out_pairs_a + static_cast<uint64_t>(batch_idx) * static_cast<uint64_t>(k);

    uint32_t digest[8];
    get_random_hash_words(p_idx, 0u, s_key, 1u, digest);
    uint32_t rank_mask = rank - 1u;
    uint32_t c_base    = p_idx << 3;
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
        *reinterpret_cast<uint4*>(dst_pairs + c_base) =
            uint4{packed[0], packed[1], packed[2], packed[3]};
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t c = c_base + j;
            if (c < k) {
                uint32_t r = digest[j];
                uint32_t f = r & rank_mask;
                uint32_t s = f ^ (1u + mul_hi_u32(rank_mask, r));
                dst_pairs[c] = static_cast<uint16_t>((f & 0xFFu) | ((s & 0xFFu) << 8));
            }
        }
    }
}

#include "jobprep_wmma_pack.h"
#include "jobprep_wmma_basis.h"

