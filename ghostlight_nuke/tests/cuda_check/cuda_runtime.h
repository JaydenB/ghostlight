// Stand-ins for the CUDA SDK headers, so clang can compile src/gl_cuda.cu to PTX on a machine without CUDA (a compile
// check only: tests/check_cuda.sh). Device math and atomics come from clang's own CUDA headers.
#pragma once
#include <cstddef>
#include <climits>
#include <cmath>
#define CUDA_VERSION 12000
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __forceinline__ __inline__ __attribute__((always_inline))
struct dim3 { unsigned x = 1, y = 1, z = 1; __host__ __device__ dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
#include "__clang_cuda_builtin_vars.h"
#include "__clang_cuda_libdevice_declares.h"
#define __float2ll_rn __nv_float2ll_rn
#undef __DEVICE__
#define __DEVICE__ static __device__ __forceinline__
#include "__clang_cuda_math.h"
#undef __DEVICE__
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ float atomicAdd(float* p, float v) { return __nvvm_atom_add_gen_f(p, v); }
__device__ __forceinline__ int atomicAdd(int* p, int v) { return __nvvm_atom_add_gen_i(p, v); }
__device__ __forceinline__ int atomicMin(int* p, int v) { return __nvvm_atom_min_gen_i(p, v); }
__device__ __forceinline__ int atomicMax(int* p, int v) { return __nvvm_atom_max_gen_i(p, v); }
#else
__device__ float atomicAdd(float*, float); __device__ int atomicAdd(int*, int); __device__ int atomicMin(int*, int); __device__ int atomicMax(int*, int);
#endif
typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
struct cudaDeviceProp { char name[256]; size_t totalGlobalMem; };
cudaError_t cudaGetDeviceCount(int*); cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int); cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaFree(void*); cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind); cudaError_t cudaMemset(void*, int, size_t);
cudaError_t cudaDeviceSynchronize(); cudaError_t cudaGetLastError(); const char* cudaGetErrorString(cudaError_t);
// what the <<< >>> launch lowers to
extern "C" int __cudaPushCallConfiguration(dim3, dim3, size_t = 0, void* = nullptr);
extern "C" int cudaConfigureCall(dim3, dim3, size_t = 0, void* = nullptr);
extern "C" cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, void*);
