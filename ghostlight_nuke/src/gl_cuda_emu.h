// The CUDA runtime, cuFFT and launches on the CPU, so src/gl_cuda.cu doubles as the CPU renderer (src/gl_cpu.cpp) and can be
// tested on a Mac. Every block of a launch runs on a pool thread, its threads one after another, so kernels must not use
// shared memory or __syncthreads (they don't). Everything is in namespace glemu: the plugin may also link the real CUDA.
#pragma once
#include "gl_fft.h"
#include <atomic>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __restrict__
#define GL_LAUNCH(k, grid, block, ...) ::glemu::launch(::glemu::dim3(grid), ::glemu::dim3(block), [&]() { k(__VA_ARGS__); })

namespace glemu {
inline int hwThreads() { static const int n = std::max(1, int(std::thread::hardware_concurrency())); return n; }
struct dim3 { unsigned x = 1, y = 1, z = 1; dim3() = default; dim3(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
inline thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;
template <class F> void launch(dim3 g, dim3 b, const F& f) {
  const int nb = int(g.x * g.y);
  if (nb <= 0) return;
  glc::parallelFor(nb, hwThreads(), [&](int k) {
    blockIdx = dim3(unsigned(k) % g.x, unsigned(k) / g.x); blockDim = b; gridDim = g;
    for (unsigned t = 0; t < b.x; ++t) { threadIdx = dim3(t); f(); }
  });
}

inline float atomicAdd(float* p, float v) { return std::atomic_ref<float>(*p).fetch_add(v, std::memory_order_relaxed); }
inline int atomicAdd(int* p, int v) { return std::atomic_ref<int>(*p).fetch_add(v, std::memory_order_relaxed); }
inline int atomicMin(int* p, int v) { std::atomic_ref<int> r(*p); int o = r.load(); while (v < o && !r.compare_exchange_weak(o, v)) {} return o; }
inline int atomicMax(int* p, int v) { std::atomic_ref<int> r(*p); int o = r.load(); while (v > o && !r.compare_exchange_weak(o, v)) {} return o; }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }

typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
struct cudaDeviceProp { char name[256]; size_t totalGlobalMem; };
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { std::snprintf(p->name, sizeof p->name, "CPU, %d threads", hwThreads()); p->totalGlobalMem = size_t(8) << 30; return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return "emulated"; }

struct cufftComplex { float x, y; };
typedef float cufftReal;
typedef int cufftHandle;
enum cufftType { CUFFT_C2C, CUFFT_R2C, CUFFT_C2R };
enum { CUFFT_SUCCESS = 0, CUFFT_FORWARD = -1, CUFFT_INVERSE = 1 };
struct PlanInfo { int nx, ny; cufftType t; };
inline std::vector<PlanInfo>& plans() { static std::vector<PlanInfo> p; return p; }
inline std::mutex& planLock() { static std::mutex m; return m; }
inline int cufftPlan2d(cufftHandle* h, int nx, int ny, cufftType t) {     // plans are only sizes: reuse them
  std::lock_guard<std::mutex> lk(planLock());
  auto& P = plans();
  for (size_t i = 0; i < P.size(); ++i) if (P[i].nx == nx && P[i].ny == ny && P[i].t == t) { *h = int(i); return CUFFT_SUCCESS; }
  P.push_back({nx, ny, t}); *h = int(P.size()) - 1; return CUFFT_SUCCESS;
}
inline PlanInfo plan(cufftHandle h) { std::lock_guard<std::mutex> lk(planLock()); return plans()[size_t(h)]; }
inline int cufftDestroy(cufftHandle) { return CUFFT_SUCCESS; }
// unnormalised, row-major nx rows of ny
inline int cufftExecC2C(cufftHandle h, cufftComplex* in, cufftComplex* out, int dir) {
  const PlanInfo P = plan(h); std::vector<glc::cf> a(size_t(P.nx) * P.ny);
  std::memcpy(a.data(), in, a.size() * 8); glc::fft2(a, P.ny, P.nx, dir == CUFFT_INVERSE, hwThreads()); std::memcpy(out, a.data(), a.size() * 8);
  return CUFFT_SUCCESS;
}
inline int cufftExecR2C(cufftHandle h, cufftReal* in, cufftComplex* out) {
  const PlanInfo P = plan(h); std::vector<glc::cf> a(size_t(P.nx) * P.ny);
  for (size_t i = 0; i < a.size(); ++i) a[i] = glc::cf(in[i], 0);
  glc::fft2(a, P.ny, P.nx, false, hwThreads());
  const int hw = P.ny / 2 + 1;
  for (int y = 0; y < P.nx; ++y) for (int x = 0; x < hw; ++x) { out[size_t(y) * hw + x].x = a[size_t(y) * P.ny + x].real(); out[size_t(y) * hw + x].y = a[size_t(y) * P.ny + x].imag(); }
  return CUFFT_SUCCESS;
}
inline int cufftExecC2R(cufftHandle h, cufftComplex* in, cufftReal* out) {
  const PlanInfo P = plan(h); std::vector<glc::cf> a(size_t(P.nx) * P.ny);
  const int hw = P.ny / 2 + 1;
  for (int y = 0; y < P.nx; ++y) for (int x = 0; x < P.ny; ++x) {             // Hermitian: fill the other half
    if (x < hw) a[size_t(y) * P.ny + x] = glc::cf(in[size_t(y) * hw + x].x, in[size_t(y) * hw + x].y);
    else { const int X = P.ny - x, Y = (P.nx - y) % P.nx; a[size_t(y) * P.ny + x] = std::conj(glc::cf(in[size_t(Y) * hw + X].x, in[size_t(Y) * hw + X].y)); }
  }
  glc::fft2(a, P.ny, P.nx, true, hwThreads());
  for (size_t i = 0; i < a.size(); ++i) out[i] = a[i].real();
  return CUFFT_SUCCESS;
}
}  // namespace glemu
