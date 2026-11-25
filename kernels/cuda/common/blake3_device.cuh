// Clean-room BLAKE3 keyed and unkeyed device primitives for NVIDIA CUDA kernels.
// Exact bit-for-bit mirror of `kernels/hip/common/blake3_device.h` and `pow_ref.rs`.
#ifndef TOMINER_CUDA_BLAKE3_DEVICE_CUH
#define TOMINER_CUDA_BLAKE3_DEVICE_CUH

#include <stdint.h>

namespace tominer {
namespace blake3 {

static __device__ constexpr uint32_t IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

static constexpr uint32_t FLAG_CHUNK_START = 1u;
static constexpr uint32_t FLAG_CHUNK_END   = 2u;
static constexpr uint32_t FLAG_PARENT      = 4u;
static constexpr uint32_t FLAG_ROOT        = 8u;
static constexpr uint32_t FLAG_KEYED_HASH  = 16u;

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

__device__ __forceinline__ uint32_t load_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ void store_le32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

__device__ __forceinline__ void store_le64(uint8_t* p, uint64_t v) {
    store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    store_le32(p + 4, static_cast<uint32_t>(v >> 32));
}

__device__ __forceinline__ void load_block_le(
    const uint8_t* data,
    uint32_t len,
    uint32_t out_words[16]
) {
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        out_words[i] = 0u;
    }
    uint32_t full_words = len >> 2;
    for (uint32_t i = 0; i < full_words; ++i) {
        out_words[i] = load_le32(data + (i << 2));
    }
    uint32_t rem = len & 3u;
    if (rem > 0u) {
        uint32_t tail = 0u;
        uint32_t base = full_words << 2;
        for (uint32_t b = 0; b < rem; ++b) {
            tail |= static_cast<uint32_t>(data[base + b]) << (b << 3);
        }
        out_words[full_words] = tail;
    }
}

__device__ __forceinline__ void g_mix(
    uint32_t state[16],
    uint32_t a,
    uint32_t b,
    uint32_t c,
    uint32_t d,
    uint32_t mx,
    uint32_t my
) {
    state[a] = state[a] + state[b] + mx;
    state[d] = rotr32(state[d] ^ state[a], 16u);
    state[c] = state[c] + state[d];
    state[b] = rotr32(state[b] ^ state[c], 12u);
    state[a] = state[a] + state[b] + my;
    state[d] = rotr32(state[d] ^ state[a], 8u);
    state[c] = state[c] + state[d];
    state[b] = rotr32(state[b] ^ state[c], 7u);
}

__device__ __forceinline__ void round_fn(uint32_t state[16], const uint32_t m[16]) {
    // Column step
    g_mix(state, 0u, 4u,  8u, 12u, m[0],  m[1]);
    g_mix(state, 1u, 5u,  9u, 13u, m[2],  m[3]);
    g_mix(state, 2u, 6u, 10u, 14u, m[4],  m[5]);
    g_mix(state, 3u, 7u, 11u, 15u, m[6],  m[7]);
    // Diagonal step
    g_mix(state, 0u, 5u, 10u, 15u, m[8],  m[9]);
    g_mix(state, 1u, 6u, 11u, 12u, m[10], m[11]);
    g_mix(state, 2u, 7u,  8u, 13u, m[12], m[13]);
    g_mix(state, 3u, 4u,  9u, 14u, m[14], m[15]);
}

__device__ __forceinline__ void permute_msg(uint32_t m[16]) {
    uint32_t p[16];
    p[0]  = m[2];  p[1]  = m[6];  p[2]  = m[3];  p[3]  = m[10];
    p[4]  = m[7];  p[5]  = m[0];  p[6]  = m[4];  p[7]  = m[13];
    p[8]  = m[1];  p[9]  = m[11]; p[10] = m[12]; p[11] = m[5];
    p[12] = m[9];  p[13] = m[14]; p[14] = m[15]; p[15] = m[8];
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        m[i] = p[i];
    }
}

__device__ __forceinline__ void blake3_compress(
    const uint32_t cv[8],
    const uint32_t block[16],
    uint64_t counter,
    uint32_t block_len,
    uint32_t flags,
    uint32_t out[16]
) {
    uint32_t state[16];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        state[i] = cv[i];
    }
    state[8]  = IV[0];
    state[9]  = IV[1];
    state[10] = IV[2];
    state[11] = IV[3];
    state[12] = static_cast<uint32_t>(counter & 0xFFFFFFFFull);
    state[13] = static_cast<uint32_t>(counter >> 32);
    state[14] = block_len;
    state[15] = flags;

    uint32_t m[16];
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        m[i] = block[i];
    }

    round_fn(state, m); permute_msg(m);
    round_fn(state, m); permute_msg(m);
    round_fn(state, m); permute_msg(m);
    round_fn(state, m); permute_msg(m);
    round_fn(state, m); permute_msg(m);
    round_fn(state, m); permute_msg(m);
    round_fn(state, m);

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        state[i] ^= state[i + 8u];
        state[i + 8u] ^= cv[i];
    }
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        out[i] = state[i];
    }
}

// Hashes a 1024-byte chunk (16 x 64-byte blocks) with KEYED_HASH (no ROOT flag).
__device__ __forceinline__ void blake3_keyed_chunk_cv(
    const uint32_t key_words[8],
    const uint8_t* data_1024b,
    uint64_t chunk_counter,
    uint32_t out_cv[8]
) {
    uint32_t cv[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        cv[i] = key_words[i];
    }

    for (uint32_t blk = 0; blk < 16u; ++blk) {
        uint32_t block[16];
        const uint8_t* ptr = data_1024b + (blk << 6);
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) {
            block[w] = load_le32(ptr + (w << 2));
        }
        uint32_t flags = FLAG_KEYED_HASH
                       | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                       | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
        uint32_t out16[16];
        blake3_compress(cv, block, chunk_counter, 64u, flags, out16);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cv[i] = out16[i];
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_cv[i] = cv[i];
    }
}

// Hashes an all-zero 1024-byte chunk with KEYED_HASH (no ROOT flag).
__device__ __forceinline__ void blake3_keyed_zero_chunk_cv(
    const uint32_t key_words[8],
    uint64_t chunk_counter,
    uint32_t out_cv[8]
) {
    uint32_t cv[8];
    uint32_t zero_block[16];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        cv[i] = key_words[i];
    }
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        zero_block[i] = 0u;
    }

    for (uint32_t blk = 0; blk < 16u; ++blk) {
        uint32_t flags = FLAG_KEYED_HASH
                       | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                       | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
        uint32_t out16[16];
        blake3_compress(cv, zero_block, chunk_counter, 64u, flags, out16);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cv[i] = out16[i];
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_cv[i] = cv[i];
    }
}

// Hashes a 1024-byte constant-fill chunk (`fill_byte` across valid bytes up to `total_bytes`,
// zero-padded beyond `total_bytes` on a partial final leaf) with KEYED_HASH (no ROOT flag).
__device__ __forceinline__ void blake3_keyed_const_chunk_cv(
    const uint32_t key_words[8],
    uint8_t fill_byte,
    uint64_t total_bytes,
    uint64_t chunk_counter,
    uint32_t out_cv[8]
) {
    uint32_t cv[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        cv[i] = key_words[i];
    }

    uint64_t leaf_start = chunk_counter << 10;
    uint64_t rem_bytes = (total_bytes > leaf_start) ? (total_bytes - leaf_start) : 0ull;
    uint32_t valid = (rem_bytes >= 1024ull) ? 1024u : static_cast<uint32_t>(rem_bytes);
    uint32_t fill_word = 0x01010101u * static_cast<uint32_t>(fill_byte);

    if (valid == 1024u) {
        uint32_t block[16];
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) {
            block[w] = fill_word;
        }
        for (uint32_t blk = 0; blk < 16u; ++blk) {
            uint32_t flags = FLAG_KEYED_HASH
                           | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                           | ((blk == 15u) ? FLAG_CHUNK_END : 0u);
            uint32_t out16[16];
            blake3_compress(cv, block, chunk_counter, 64u, flags, out16);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                cv[i] = out16[i];
            }
        }
    } else {
        for (uint32_t blk = 0; blk < 16u; ++blk) {
            uint32_t block[16];
            uint32_t blk_start = blk << 6;
            #pragma unroll
            for (uint32_t w = 0; w < 16u; ++w) {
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
            for (uint32_t i = 0; i < 8u; ++i) {
                cv[i] = out16[i];
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_cv[i] = cv[i];
    }
}

// Combines two 32-byte chaining values into a keyed parent CV (or root digest).
__device__ __forceinline__ void blake3_keyed_parent_cv(
    const uint32_t key_words[8],
    const uint32_t left_cv[8],
    const uint32_t right_cv[8],
    bool is_root,
    uint32_t out_cv[8]
) {
    uint32_t block[16];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        block[i] = left_cv[i];
        block[i + 8u] = right_cv[i];
    }
    uint32_t flags = FLAG_KEYED_HASH | FLAG_PARENT | (is_root ? FLAG_ROOT : 0u);
    uint32_t out16[16];
    blake3_compress(key_words, block, 0ull, 64u, flags, out16);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_cv[i] = out16[i];
    }
}

// Single-block keyed BLAKE3 hash for messages with msg_len <= 64.
__device__ __forceinline__ void blake3_keyed_hash_short(
    const uint32_t key_words[8],
    const uint8_t* msg,
    uint32_t msg_len,
    uint8_t out_hash[32]
) {
    uint32_t block[16];
    load_block_le(msg, msg_len, block);
    uint32_t out16[16];
    blake3_compress(
        key_words,
        block,
        0ull,
        msg_len,
        FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT,
        out16
    );
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        store_le32(out_hash + (i << 2), out16[i]);
    }
}

// Single-chunk multi-block keyed BLAKE3 hash for messages with msg_len <= 1024.
__device__ __forceinline__ void blake3_keyed_hash_multi(
    const uint32_t key_words[8],
    const uint8_t* msg,
    uint32_t msg_len,
    uint8_t out_hash[32]
) {
    uint32_t cv[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        cv[i] = key_words[i];
    }

    uint32_t num_blocks = (msg_len == 0u) ? 1u : ((msg_len + 63u) >> 6);
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        uint32_t offset = blk << 6;
        uint32_t blen = (offset + 64u <= msg_len) ? 64u : (msg_len - offset);
        uint32_t block[16];
        load_block_le(msg + offset, blen, block);
        uint32_t flags = FLAG_KEYED_HASH
                       | ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                       | ((blk + 1u == num_blocks) ? (FLAG_CHUNK_END | FLAG_ROOT) : 0u);
        uint32_t out16[16];
        blake3_compress(cv, block, 0ull, blen, flags, out16);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cv[i] = out16[i];
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        store_le32(out_hash + (i << 2), cv[i]);
    }
}

// Single-block keyed BLAKE3 hash for a fixed 64-byte (16 LE u32 words) message,
// returning 8 LE u32 words matching `blake3::keyed_hash(key, msg64)`.
__device__ __forceinline__ void blake3_keyed_64b(
    const uint32_t key_words[8],
    const uint32_t msg_words[16],
    uint32_t out_words[8]
) {
    uint32_t out16[16];
    blake3_compress(
        key_words,
        msg_words,
        0ull,
        64u,
        FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT,
        out16
    );
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        out_words[i] = out16[i];
    }
}

// Single-block keyed BLAKE3 XOF generating 1024 bytes (16 output blocks of 64 B).
__device__ __forceinline__ void blake3_keyed_xof_1024(
    const uint32_t key_words[8],
    const uint8_t* msg,
    uint32_t msg_len,
    uint8_t out_1024b[1024]
) {
    uint32_t block[16];
    load_block_le(msg, msg_len, block);
    constexpr uint32_t flags = FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT;
    for (uint64_t ctr = 0; ctr < 16ull; ++ctr) {
        uint32_t out16[16];
        blake3_compress(key_words, block, ctr, msg_len, flags, out16);
        uint8_t* dst = out_1024b + (ctr << 6);
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) {
            store_le32(dst + (w << 2), out16[w]);
        }
    }
}

// Unkeyed single-chunk BLAKE3 hash for messages with msg_len <= 1024 (used by pearl.challenge).
__device__ __forceinline__ void blake3_hash_unkeyed_short(
    const uint8_t* msg,
    uint32_t msg_len,
    uint8_t out_hash[32]
) {
    uint32_t cv[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        cv[i] = IV[i];
    }

    uint32_t num_blocks = (msg_len == 0u) ? 1u : ((msg_len + 63u) >> 6);
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        uint32_t offset = blk << 6;
        uint32_t blen = (offset + 64u <= msg_len) ? 64u : (msg_len - offset);
        uint32_t block[16];
        load_block_le(msg + offset, blen, block);
        uint32_t flags = ((blk == 0u) ? FLAG_CHUNK_START : 0u)
                       | ((blk + 1u == num_blocks) ? (FLAG_CHUNK_END | FLAG_ROOT) : 0u);
        uint32_t out16[16];
        blake3_compress(cv, block, 0ull, blen, flags, out16);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cv[i] = out16[i];
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        store_le32(out_hash + (i << 2), cv[i]);
    }
}

}  // namespace blake3
}  // namespace tominer

#endif  // TOMINER_CUDA_BLAKE3_DEVICE_CUH
