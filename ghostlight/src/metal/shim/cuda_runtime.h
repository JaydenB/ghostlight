// ============================================================================
// cuda_runtime.h (Metal shim) - the slice of the CUDA runtime API the .cu host
// code uses, implemented over Metal by ../metal_runtime.mm.
//
// On the include path for the Metal build only; a CUDA build gets the toolkit's
// header. As with CUDA, a pointer from cudaMalloc is a GPU address: the host may
// offset it and store it in uploaded structs, but never dereference it.
// ============================================================================
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef __host__
  #define __host__
#endif
#ifndef __device__
  #define __device__
#endif
#define __forceinline__ inline

// ---- Vector types (same size and alignment as CUDA's and Metal's) ---------
struct alignas(8)  float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8)  int2   { int x, y; };
inline float2 make_float2(float x, float y)                   { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int2   make_int2(int x, int y)                         { return {x, y}; }

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

// ---- Runtime --------------------------------------------------------------
enum cudaError_t : int {
    cudaSuccess                 = 0,
    cudaErrorInvalidValue       = 1,
    cudaErrorMemoryAllocation   = 2,
    cudaErrorInsufficientDriver = 35,
    cudaErrorNoDevice           = 100,
    cudaErrorLaunchFailure      = 719,
};
enum cudaMemcpyKind {
    cudaMemcpyHostToDevice   = 1,
    cudaMemcpyDeviceToHost   = 2,
    cudaMemcpyDeviceToDevice = 3,
};

extern "C" cudaError_t cudaGetDeviceCount(int* count);
const char* cudaGetErrorString(cudaError_t e);
cudaError_t cudaGetLastError();
cudaError_t cudaDeviceSynchronize();

cudaError_t ghl_metal_malloc(void** ptr, size_t bytes);
template<class T> cudaError_t cudaMalloc(T** ptr, size_t bytes)
{
    return ghl_metal_malloc(reinterpret_cast<void**>(ptr), bytes);
}
cudaError_t cudaFree(void* ptr);
cudaError_t cudaMemset(void* ptr, int value, size_t bytes);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);

// ---- Textures: 1- or 4-channel float, clamp, bilinear, normalised ---------
typedef std::uint64_t cudaTextureObject_t;
typedef struct GhlMetalArray* cudaArray_t;

struct cudaChannelFormatDesc { int channels; };
template<class T> cudaChannelFormatDesc cudaCreateChannelDesc()
{
    return { (int)(sizeof(T) / sizeof(float)) };
}

enum cudaResourceType       { cudaResourceTypeArray = 0 };
enum cudaTextureAddressMode { cudaAddressModeClamp = 1 };
enum cudaTextureFilterMode  { cudaFilterModeLinear = 1 };
enum cudaTextureReadMode    { cudaReadModeElementType = 0 };

struct cudaResourceDesc {
    cudaResourceType resType;
    struct { struct { cudaArray_t array; } array; } res;
};
struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3];
    cudaTextureFilterMode  filterMode;
    cudaTextureReadMode    readMode;
    int                    normalizedCoords;
};
struct cudaResourceViewDesc;

cudaError_t cudaMallocArray(cudaArray_t* arr, const cudaChannelFormatDesc* desc,
                            size_t width, size_t height);
cudaError_t cudaFreeArray(cudaArray_t arr);
cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t w_offset, size_t h_offset,
                                const void* src, size_t src_pitch,
                                size_t width_bytes, size_t height, cudaMemcpyKind kind);
cudaError_t cudaCreateTextureObject(cudaTextureObject_t* tex, const cudaResourceDesc* res,
                                    const cudaTextureDesc* desc,
                                    const cudaResourceViewDesc* view);
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t tex);

// ---- Device intrinsics ----------------------------------------------------
// The device helpers in the .cu files still have to parse as host C++. Kernels
// are the only callers and the host build has none, so these are never defined.
using std::max;
using std::min;
template<class T> T tex2D(cudaTextureObject_t tex, float u, float v);
int      __float_as_int(float x);
unsigned __float_as_uint(float x);
