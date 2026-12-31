// The CUDA names the kernels use, in Metal terms. Prepended by cu2msl.py.
#include <metal_stdlib>
using namespace metal;

// nvcc fuses a*b + c by default and strict Metal maths does not. Match nvcc, so
// both backends round the same way.
#pragma METAL fp contract(fast)

#define M_PI 3.14159265358979323846f

typedef ulong cudaTextureObject_t;

// One launch: CUDA's grid (in blocks), its block size, and the first block of
// this dispatch. Must match GhlLaunch in metal_runtime.mm.
struct GhlLaunch { uint grid_x, grid_y, grid_z, block, base_x, base_y; };

#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup)

inline float fabsf(float x)  { return fabs(x); }
inline float sqrtf(float x)  { return sqrt(x); }
inline float sinf(float x)   { return sin(x); }
inline float cosf(float x)   { return cos(x); }
inline float tanf(float x)   { return tan(x); }
inline float asinf(float x)  { return asin(x); }
inline float expf(float x)   { return exp(x); }
inline float logf(float x)   { return log(x); }
inline float floorf(float x) { return floor(x); }
inline float atan2f(float y, float x) { return atan2(y, x); }
inline float powf(float x, float y)   { return pow(x, y); }
inline float fmodf(float x, float y)  { return fmod(x, y); }
inline float fminf(float a, float b)  { return fmin(a, b); }
inline float fmaxf(float a, float b)  { return fmax(a, b); }

inline float2 make_float2(float x, float y) { return float2(x, y); }

inline int   __float_as_int(float x)  { return as_type<int>(x); }
inline uint  __float_as_uint(float x) { return as_type<uint>(x); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }

inline void atomicAdd(device float* p, float v)
{
    atomic_fetch_add_explicit((device atomic_float*)p, v, memory_order_relaxed);
}
inline void atomicAdd(device int* p, int v)
{
    atomic_fetch_add_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
// Metal has no 64-bit add: add the halves, carrying when the low word wraps.
// The kernels only read these counters back after the launch, never mid-flight.
inline void atomicAdd(device ulong* p, ulong v)
{
    device atomic_uint* w = (device atomic_uint*)p;
    const uint lo  = uint(v);
    const uint old = atomic_fetch_add_explicit(w, lo, memory_order_relaxed);
    const uint hi  = uint(v >> 32) + (old + lo < old ? 1u : 0u);
    if (hi) atomic_fetch_add_explicit(w + 1, hi, memory_order_relaxed);
}
inline void atomicMin(device int* p, int v)
{
    atomic_fetch_min_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
inline void atomicMax(device int* p, int v)
{
    atomic_fetch_max_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
inline void atomicMax(device uint* p, uint v)
{
    atomic_fetch_max_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}

// Texture handles are the GPU address of this header; texels follow it, row
// major. Must match GhlTexture in metal_runtime.mm. Only the mode the renderers
// ask for exists: normalised coordinates, clamp, bilinear - with CUDA's 8-bit
// filter fraction, so both backends blend a texel edge identically.
struct GhlTexture { int width, height, channels, pad; };

template<class T> inline T ghl_texel(device const float* t, int i);
template<> inline float  ghl_texel<float>(device const float* t, int i)  { return t[i]; }
template<> inline float4 ghl_texel<float4>(device const float* t, int i)
{
    return float4(t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]);
}

template<class T> inline T tex2D(cudaTextureObject_t handle, float u, float v)
{
    device const GhlTexture* h = reinterpret_cast<device const GhlTexture*>(handle);
    device const float* t = (device const float*)(h + 1);
    const int   w = h->width, ht = h->height;
    // Clamp first so a far-off or NaN coordinate can't overflow the int casts.
    const float x = clamp(u * float(w)  - 0.5f, -1.0f, float(w));
    const float y = clamp(v * float(ht) - 0.5f, -1.0f, float(ht));
    const float xf = floor(x), yf = floor(y);
    const float a = round((x - xf) * 256.0f) / 256.0f;
    const float b = round((y - yf) * 256.0f) / 256.0f;
    const int x0 = clamp(int(xf), 0, w - 1),  x1 = clamp(int(xf) + 1, 0, w - 1);
    const int y0 = clamp(int(yf), 0, ht - 1), y1 = clamp(int(yf) + 1, 0, ht - 1);
    return (1.0f - a) * (1.0f - b) * ghl_texel<T>(t, y0 * w + x0)
         +         a  * (1.0f - b) * ghl_texel<T>(t, y0 * w + x1)
         + (1.0f - a) *         b  * ghl_texel<T>(t, y1 * w + x0)
         +         a  *         b  * ghl_texel<T>(t, y1 * w + x1);
}
