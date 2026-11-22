// Clean-room Tier-1 GPU Jobprep & Merkle commitment kernels for PearlHash.
// Offloads zero-seed CV cache, A leaf generation + CV, U_B/V_B generation,
// rank-128 B_T expansion + leaf CV, and binary Merkle tree level folding.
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
        for (uint32_t w = 0; w < 8u; ++w) {
            s_lvl0[tid][w] = cv[w];
            out_zero_cvs[tid * 8u + w] = cv[w];
        }
    }
    __syncthreads();

    if (tid < 4u) {
        uint32_t parent[8];
        blake3_keyed_parent_cv(s_k_job, s_lvl0[tid * 2u], s_lvl0[tid * 2u + 1u], false, parent);
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            s_lvl1[tid][w] = parent[w];
        }
    }
    __syncthreads();

    if (tid < 2u) {
        uint32_t parent[8];
        blake3_keyed_parent_cv(s_k_job, s_lvl1[tid * 2u], s_lvl1[tid * 2u + 1u], false, parent);
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            s_lvl2[tid][w] = parent[w];
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t root[8];
        blake3_keyed_parent_cv(s_k_job, s_lvl2[0], s_lvl2[1], true, root);
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            out_subtree_root[w] = root[w];
        }
    }
}

// Generates matrix A (1024-byte leaves, quantized to signed int7) and its leaf CVs.
// Streams 64-byte XOF blocks directly into out_a and the chunk CV to avoid 1 KiB scratch spills.
extern "C" __global__ void prl_jobprep_gen_a_leaves(
    const uint32_t* __restrict__ k_job_words,
    int8_t*         __restrict__ out_a,
    uint32_t*       __restrict__ out_leaf_cvs,
    uint64_t                     total_leaves
) {
    uint64_t leaf_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (leaf_idx >= total_leaves) {
        return;
    }

    uint32_t k_job[8];
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        k_job[w] = k_job_words[w];
    }

    uint8_t xof_msg[9];
    xof_msg[0] = 0x01u;
    store_le64(xof_msg + 1, leaf_idx);
    uint32_t xof_block[16];
    load_block_le(xof_msg, 9u, xof_block);

    uint32_t cv[8];
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        cv[w] = k_job[w];
    }

    int8_t* dst_leaf = out_a + leaf_idx * 1024ull;
    constexpr uint32_t XOF_FLAGS = FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT;

    for (uint32_t blk = 0; blk < 16u; ++blk) {
        uint32_t xof_out[16];
        blake3_compress(k_job, xof_block, static_cast<uint64_t>(blk), 9u, XOF_FLAGS, xof_out);

        uint32_t q_words[16];
        int8_t* dst_blk = dst_leaf + (blk << 6);
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) {
            uint32_t raw = xof_out[w];
            int8_t q0 = quantize_int7(static_cast<uint8_t>(raw & 0xFFu));
            int8_t q1 = quantize_int7(static_cast<uint8_t>((raw >> 8) & 0xFFu));
            int8_t q2 = quantize_int7(static_cast<uint8_t>((raw >> 16) & 0xFFu));
            int8_t q3 = quantize_int7(static_cast<uint8_t>((raw >> 24) & 0xFFu));
            dst_blk[(w << 2) + 0u] = q0;
            dst_blk[(w << 2) + 1u] = q1;
            dst_blk[(w << 2) + 2u] = q2;
            dst_blk[(w << 2) + 3u] = q3;
            q_words[w] = static_cast<uint32_t>(static_cast<uint8_t>(q0))
                       | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
                       | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
                       | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }

        uint32_t cv_flags = FLAG_KEYED_HASH
                          | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                          | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
        uint32_t cv_out[16];
        blake3_compress(cv, q_words, leaf_idx, 64u, cv_flags, cv_out);
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            cv[w] = cv_out[w];
        }
    }

    uint32_t* dst_cv = out_leaf_cvs + leaf_idx * 8ull;
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        dst_cv[w] = cv[w];
    }
}

// Generates rank-128 factor U_B (domain_byte=0x02) or V_B (domain_byte=0x03) quantized to int7.
extern "C" __global__ void prl_jobprep_gen_uv(
    const uint32_t* __restrict__ k_job_words,
    uint32_t                     domain_byte,
    int8_t*         __restrict__ out_buf,
    uint64_t                     total_leaves
) {
    uint64_t leaf_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (leaf_idx >= total_leaves) {
        return;
    }

    uint32_t k_job[8];
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        k_job[w] = k_job_words[w];
    }

    uint8_t xof_msg[9];
    xof_msg[0] = static_cast<uint8_t>(domain_byte & 0xFFu);
    store_le64(xof_msg + 1, leaf_idx);
    uint32_t xof_block[16];
    load_block_le(xof_msg, 9u, xof_block);

    int8_t* dst_leaf = out_buf + leaf_idx * 1024ull;
    constexpr uint32_t XOF_FLAGS = FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT;

    for (uint32_t blk = 0; blk < 16u; ++blk) {
        uint32_t xof_out[16];
        blake3_compress(k_job, xof_block, static_cast<uint64_t>(blk), 9u, XOF_FLAGS, xof_out);
        int8_t* dst_blk = dst_leaf + (blk << 6);
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) {
            uint32_t raw = xof_out[w];
            dst_blk[(w << 2) + 0u] = quantize_int7(static_cast<uint8_t>(raw & 0xFFu));
            dst_blk[(w << 2) + 1u] = quantize_int7(static_cast<uint8_t>((raw >> 8) & 0xFFu));
            dst_blk[(w << 2) + 2u] = quantize_int7(static_cast<uint8_t>((raw >> 16) & 0xFFu));
            dst_blk[(w << 2) + 3u] = quantize_int7(static_cast<uint8_t>((raw >> 24) & 0xFFu));
        }
    }
}

// Expands rank-128 factors U_B [k x 128] and V_B [128 x n] into B_T [n x k] (K contiguous)
// and computes each 1024-byte leaf CV of B_T directly.
extern "C" __global__ void prl_jobprep_expand_b_and_leaves(
    const uint32_t* __restrict__ k_job_words,
    const int8_t*   __restrict__ u_b,
    const int8_t*   __restrict__ v_b,
    int8_t*         __restrict__ out_b_t,
    uint32_t*       __restrict__ out_leaf_cvs,
    uint32_t                     k,
    uint32_t                     n
) {
    uint64_t total_leaves = (static_cast<uint64_t>(n) * static_cast<uint64_t>(k)) >> 10;
    uint64_t leaf_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (leaf_idx >= total_leaves) {
        return;
    }

    uint32_t k_job[8];
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        k_job[w] = k_job_words[w];
    }

    uint32_t cv[8];
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        cv[w] = k_job[w];
    }

    uint64_t base_elem = leaf_idx << 10;
    uint32_t j = static_cast<uint32_t>(base_elem / static_cast<uint64_t>(k));
    uint32_t t = static_cast<uint32_t>(base_elem - static_cast<uint64_t>(j) * static_cast<uint64_t>(k));
    int8_t* dst_leaf = out_b_t + base_elem;

    for (uint32_t blk = 0; blk < 16u; ++blk) {
        uint32_t q_words[16];
        int8_t* dst_blk = dst_leaf + (blk << 6);

        for (uint32_t w = 0; w < 16u; ++w) {
            uint32_t packed = 0u;
            #pragma unroll
            for (uint32_t b = 0; b < 4u; ++b) {
                const int8_t* u_row = u_b + static_cast<uint64_t>(t) * 128ull;
                uint32_t dot_u = 0u;
                for (uint32_t r = 0; r < 128u; ++r) {
                    int32_t prod = static_cast<int32_t>(u_row[r])
                                 * static_cast<int32_t>(v_b[static_cast<uint64_t>(r) * n + j]);
                    dot_u += static_cast<uint32_t>(prod);
                }
                uint32_t mixed = (dot_u * 0x9E3779B9u)
                               ^ (t * 0x85EBCA6Bu)
                               ^ (j * 0xC2B2AE35u)
                               ^ k_job[0];
                int8_t q = quantize_int7(static_cast<uint8_t>((mixed ^ (mixed >> 16)) & 0x7Fu));
                dst_blk[(w << 2) + b] = q;
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (b << 3);

                ++t;
                if (t == k) {
                    t = 0u;
                    ++j;
                }
            }
            q_words[w] = packed;
        }

        uint32_t cv_flags = FLAG_KEYED_HASH
                          | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                          | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
        uint32_t cv_out[16];
        blake3_compress(cv, q_words, leaf_idx, 64u, cv_flags, cv_out);
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            cv[w] = cv_out[w];
        }
    }

    uint32_t* dst_cv = out_leaf_cvs + leaf_idx * 8ull;
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        dst_cv[w] = cv[w];
    }
}

// Folds one level of the binary keyed BLAKE3 Merkle tree.
// Odd trailing nodes pair with zero_cv. Set is_root != 0 on the final reduction level.
extern "C" __global__ void prl_jobprep_merkle_level(
    const uint32_t* __restrict__ k_job_words,
    const uint32_t* __restrict__ in_nodes,
    uint32_t*       __restrict__ out_nodes,
    uint64_t                     in_count,
    const uint32_t* __restrict__ zero_cv,
    uint32_t                     is_root
) {
    uint64_t out_count = (in_count + 1ull) >> 1;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= out_count) {
        return;
    }

    uint32_t k_job[8];
    uint32_t left_cv[8];
    uint32_t right_cv[8];
    uint64_t left_idx = idx << 1;
    uint64_t right_idx = left_idx + 1ull;
    const uint32_t* left_ptr = in_nodes + left_idx * 8ull;
    const uint32_t* right_ptr = (right_idx < in_count) ? (in_nodes + right_idx * 8ull) : zero_cv;

    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        k_job[w] = k_job_words[w];
        left_cv[w] = left_ptr[w];
        right_cv[w] = right_ptr[w];
    }

    uint32_t parent_cv[8];
    blake3_keyed_parent_cv(k_job, left_cv, right_cv, is_root != 0u, parent_cv);

    uint32_t* dst = out_nodes + idx * 8ull;
    #pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        dst[w] = parent_cv[w];
    }
}
