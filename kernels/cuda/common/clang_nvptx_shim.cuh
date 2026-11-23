// Clean-room minimal CUDA device-only shim header for compiling `.cu` kernels
// directly to NVIDIA PTX via `clang++ -x cuda --cuda-device-only -nocudalib -nocudainc`
// on build hosts without the proprietary CUDA Toolkit (`nvcc`) installed.
#ifndef TOMINER_CLANG_NVPTX_SHIM_CUH
#define TOMINER_CLANG_NVPTX_SHIM_CUH

#include <stddef.h>
#include <stdint.h>

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))

struct __attribute__((aligned(8))) uint2 {
    unsigned int x;
    unsigned int y;
};

struct __attribute__((aligned(16))) uint4 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    unsigned int w;
};

struct __tominer_blockIdx_t {
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_ctaid_x(); } } x;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_ctaid_y(); } } y;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_ctaid_z(); } } z;
};
struct __tominer_threadIdx_t {
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_tid_x(); } } x;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_tid_y(); } } y;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_tid_z(); } } z;
};
struct __tominer_blockDim_t {
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_ntid_x(); } } x;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_ntid_y(); } } y;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_ntid_z(); } } z;
};
struct __tominer_gridDim_t {
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_nctaid_x(); } } x;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_nctaid_y(); } } y;
    struct { __device__ __forceinline__ operator unsigned() const { return __nvvm_read_ptx_sreg_nctaid_z(); } } z;
};

static constexpr __tominer_blockIdx_t blockIdx{};
static constexpr __tominer_threadIdx_t threadIdx{};
static constexpr __tominer_blockDim_t blockDim{};
static constexpr __tominer_gridDim_t gridDim{};

__device__ __forceinline__ unsigned atomicAdd(unsigned* addr, unsigned val) {
    unsigned old;
    asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ unsigned atomicExch(unsigned* addr, unsigned val) {
    unsigned old;
    asm volatile("atom.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ uint64_t __cvta_generic_to_shared(const void* ptr) {
    uint64_t out;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(out) : "l"(ptr));
    return out;
}

__device__ __forceinline__ unsigned int __byte_perm(
    unsigned int x,
    unsigned int y,
    unsigned int s
) {
    unsigned int out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(y), "r"(s));
    return out;
}

__device__ __forceinline__ unsigned int __ldg(const unsigned int* ptr) {
    unsigned int out;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(out) : "l"(ptr));
    return out;
}

__device__ __forceinline__ uint4 __ldg(const uint4* ptr) {
    uint4 out;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
}

#endif  // TOMINER_CLANG_NVPTX_SHIM_CUH
