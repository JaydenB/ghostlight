// ============================================================================
// metal_runtime.mm - the CUDA runtime shim (shim/cuda_runtime.h), kernel
// launches, and the FFT backend, over Metal.
//
// Model: one queue, work in submission order, like CUDA's default stream.
// Buffers are shared-storage, addressed by gpuAddress, so "device pointers" sit
// in kernel arguments and uploaded structs just as CUDA's do. Host copies wait
// for the GPU and then memcpy.
//
// macOS kills a command buffer that holds the GPU for seconds, and a long one
// stalls the desktop. Large launches are therefore split into slices of about
// SLICE_SECONDS, sized from each pipeline's measured rate.
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "metal_runtime.h"
#include "../fft_backend.h"

#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "metal_runtime.mm must be compiled with -fobjc-arc"
#endif

// Must match prelude.metal.
struct GhlLaunch  { uint32_t grid_x, grid_y, grid_z, block, base_x, base_y; };
struct GhlTexture { int32_t width, height, channels, pad; };

struct GhlMetalArray { void* mem; int width, height, channels; };

namespace {

constexpr double   SLICE_SECONDS   = 0.1;
constexpr double   FIRST_THREADS   = 1 << 20;    // slice size before a rate is known
constexpr uint64_t MAX_GRID_X      = 1u << 30;   // threads per row of one dispatch
constexpr int      MAX_IN_FLIGHT   = 3;

struct Pipeline {
    id<MTLComputePipelineState> state = nil;
    size_t args_bytes = 0;
    double rate = 0.0;                           // threads / second, 0 = unmeasured
};

struct Runtime {
    std::recursive_mutex mutex;
    id<MTLDevice>        device = nil;
    id<MTLCommandQueue>  queue  = nil;

    std::map<uint64_t, id<MTLBuffer>>    buffers;     // by gpuAddress
    std::map<std::string, id<MTLLibrary>> libraries;  // by .cu name
    std::map<std::string, Pipeline>       pipelines;  // by "tu/kernel"

    id<MTLCommandBuffer>         open    = nil;       // being encoded
    id<MTLComputeCommandEncoder> encoder = nil;
    double                       open_seconds = 0.0;  // estimated work in `open`
    std::vector<id<MTLCommandBuffer>> in_flight;

    cudaError_t error = cudaSuccess;                  // sticky until reported
    std::string message = "Metal launch failure";
};

// Leaked, like the renderers' device caches: nothing races process teardown.
Runtime& rt()
{
    static Runtime* r = [] {
        Runtime* n = new Runtime();
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        // Apple7 (M1) is the floor: float atomics and buffer addresses.
        if (d && [d supportsFamily:MTLGPUFamilyApple7]) {
            n->device = d;
            n->queue  = [d newCommandQueue];
        }
        return n;
    }();
    return *r;
}

typedef std::lock_guard<std::recursive_mutex> Lock;

void fail(Runtime& r, cudaError_t e, const std::string& what)
{
    if (r.error != cudaSuccess) return;               // keep the first cause
    r.error = e;
    r.message = "Metal: " + what;
    fprintf(stderr, "Ghostlight %s\n", r.message.c_str());
}

cudaError_t take_error(Runtime& r)
{
    const cudaError_t e = r.error;
    r.error = cudaSuccess;
    return e;
}

void retire(Runtime& r, id<MTLCommandBuffer> cb)
{
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError)
        fail(r, cudaErrorLaunchFailure, cb.error.localizedDescription.UTF8String ?: "command buffer failed");
}

void end_encoder(Runtime& r)
{
    if (r.encoder) { [r.encoder endEncoding]; r.encoder = nil; }
}

void submit(Runtime& r)
{
    end_encoder(r);
    if (!r.open) return;
    [r.open commit];
    r.in_flight.push_back(r.open);
    r.open = nil;
    r.open_seconds = 0.0;
    while (r.in_flight.size() > MAX_IN_FLIGHT) {
        retire(r, r.in_flight.front());
        r.in_flight.erase(r.in_flight.begin());
    }
}

void wait_all(Runtime& r)
{
    submit(r);
    for (id<MTLCommandBuffer> cb : r.in_flight) retire(r, cb);
    r.in_flight.clear();
}

id<MTLCommandBuffer> open_buffer(Runtime& r)
{
    if (!r.open) r.open = [r.queue commandBuffer];
    return r.open;
}

id<MTLComputeCommandEncoder> open_encoder(Runtime& r)
{
    if (r.encoder) return r.encoder;
    r.encoder = [open_buffer(r) computeCommandEncoder];
    // Kernels reach buffers through raw addresses, so Metal must be told of all
    // of them. Declaring them also orders this work after earlier writers.
    std::vector<id<MTLResource>> all;
    for (auto& kv : r.buffers) all.push_back(kv.second);
    if (!all.empty())
        [r.encoder useResources:all.data() count:all.size()
                          usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    return r.encoder;
}

// The buffer holding [p, p + bytes), and p's offset in it. nil if none does.
id<MTLBuffer> find(Runtime& r, const void* p, size_t bytes, size_t* offset)
{
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    auto it = r.buffers.upper_bound(a);
    if (it == r.buffers.begin()) return nil;
    --it;
    if (a + bytes > it->first + it->second.length) return nil;
    *offset = (size_t)(a - it->first);
    return it->second;
}

Pipeline* get_pipeline(Runtime& r, const char* tu, const char* msl, const char* kernel)
{
    const std::string key = std::string(tu) + "/" + kernel;
    auto found = r.pipelines.find(key);
    if (found != r.pipelines.end()) return &found->second;

    NSError* err = nil;
    id<MTLLibrary> lib = r.libraries[tu];
    if (!lib) {
        // The counterpart of the CUDA build's flags (CMakeLists.txt): relaxed
        // division and square root, precise sin/cos/exp. Relaxed still honours
        // NaN and infinity, which the trace's guards test for; Metal's default
        // fast maths may assume them away.
        MTLCompileOptions* o = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            o.mathMode = MTLMathModeRelaxed;
            o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        o.languageVersion = MTLLanguageVersion3_1;
        lib = [r.device newLibraryWithSource:@(msl) options:o error:&err];
        if (!lib) {
            fail(r, cudaErrorLaunchFailure, std::string(tu) + ": " + err.localizedDescription.UTF8String);
            return nullptr;
        }
        r.libraries[tu] = lib;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@(kernel)];
    if (!fn) {
        fail(r, cudaErrorLaunchFailure, "no kernel " + key);
        return nullptr;
    }
    Pipeline p;
    MTLComputePipelineReflection* info = nil;
    p.state = [r.device newComputePipelineStateWithFunction:fn
                                                    options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                                 reflection:&info error:&err];
    if (!p.state) {
        fail(r, cudaErrorLaunchFailure, key + ": " + err.localizedDescription.UTF8String);
        return nullptr;
    }
    for (id<MTLBinding> b in info.bindings)
        if (b.type == MTLBindingTypeBuffer && b.index == 0)
            p.args_bytes = ((id<MTLBufferBinding>)b).bufferDataSize;
    return &(r.pipelines[key] = p);
}

} // namespace

// ---------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------
void ghl_metal_launch(const char* tu, const char* msl, const char* kernel,
                      dim3 grid, dim3 block,
                      const void* args, size_t args_bytes, bool shared)
{
    Runtime& r = rt();
    Lock lock(r.mutex);
    if (!r.device || r.error != cudaSuccess) return;
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    @autoreleasepool {
        Pipeline* p = get_pipeline(r, tu, msl, kernel);
        if (!p) return;
        // Host and device each lay the arguments out from the same declarations;
        // a mismatch means a type differs between the two compilers.
        if (p->args_bytes != args_bytes) {
            fail(r, cudaErrorLaunchFailure, std::string(kernel) + ": argument layout mismatch (host "
                 + std::to_string(args_bytes) + ", Metal " + std::to_string(p->args_bytes) + " bytes)");
            return;
        }

        // A complex kernel may allow fewer threads per group than CUDA's block.
        // blockIdx / threadIdx come from the grid position, so only a kernel
        // with __shared__ memory needs the group to be the whole block.
        size_t group = block.x;
        const size_t limit = p->state.maxTotalThreadsPerThreadgroup;
        if (group > limit) {
            if (shared) { fail(r, cudaErrorLaunchFailure, std::string(kernel) + ": block too large"); return; }
            while (group > limit) group = (group + 1) / 2;
        }

        // Slices are boxes of whole blocks: full rows while a row fits, else
        // pieces of one row.
        uint32_t y = 0, x = 0;
        while (y < grid.y) {
            const double budget = p->rate > 0.0 ? p->rate * SLICE_SECONDS : FIRST_THREADS;
            const double per_layer = (double)block.x * grid.z;
            uint64_t blocks = (uint64_t)std::max(1.0, budget / per_layer);
            uint32_t nx, ny;
            const bool row_fits = x == 0 && blocks >= grid.x
                               && (uint64_t)grid.x * block.x <= MAX_GRID_X;
            if (row_fits) {
                nx = grid.x;
                ny = (uint32_t)std::min<uint64_t>(blocks / grid.x, grid.y - y);
            } else {
                nx = (uint32_t)std::min<uint64_t>({blocks, MAX_GRID_X / block.x, grid.x - x});
                ny = 1;
            }

            const double threads = (double)nx * ny * per_layer;
            const GhlLaunch launch = {grid.x, grid.y, grid.z, block.x, x, y};
            const bool whole = nx == grid.x && ny == grid.y;

            // A slice of a split launch gets its own command buffer, which is
            // also what measures the rate; small launches share one.
            if (!whole) submit(r);
            id<MTLComputeCommandEncoder> enc = open_encoder(r);
            [enc setComputePipelineState:p->state];
            [enc setBytes:args length:args_bytes atIndex:0];
            [enc setBytes:&launch length:sizeof(launch) atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)nx * block.x, ny, grid.z)
                threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];

            if (!whole) {
                id<MTLCommandBuffer> cb = r.open;
                submit(r);
                if (p->rate <= 0.0) {                    // first slice: measure it now
                    retire(r, cb);
                    if (r.error != cudaSuccess) return;
                }
                if (cb.status == MTLCommandBufferStatusCompleted) {
                    const double s = std::max(cb.GPUEndTime - cb.GPUStartTime, 1e-5);
                    // Cost varies across a launch, so grow gently, shrink at once.
                    const double rate = threads / s;
                    p->rate = p->rate > 0.0 ? std::min(rate, 2.0 * p->rate)
                                            : std::min(rate, 8.0 * FIRST_THREADS / SLICE_SECONDS);
                }
            } else {
                r.open_seconds += p->rate > 0.0 ? threads / p->rate
                                                : SLICE_SECONDS * threads / FIRST_THREADS;
                if (r.open_seconds > SLICE_SECONDS) submit(r);
            }

            if (row_fits) y += ny;
            else if ((x += nx) >= grid.x) { x = 0; ++y; }
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime API
// ---------------------------------------------------------------------------
extern "C" cudaError_t cudaGetDeviceCount(int* count)
{
    *count = rt().device ? 1 : 0;
    return *count ? cudaSuccess : cudaErrorNoDevice;
}

const char* cudaGetErrorString(cudaError_t e)
{
    switch (e) {
        case cudaSuccess:                 return "no error";
        case cudaErrorInvalidValue:       return "invalid argument";
        case cudaErrorMemoryAllocation:   return "out of memory";
        case cudaErrorInsufficientDriver: return "driver too old";
        case cudaErrorNoDevice:           return "no Apple silicon GPU";
        case cudaErrorLaunchFailure:      return rt().message.c_str();
    }
    return "unknown error";
}

cudaError_t cudaGetLastError()
{
    Runtime& r = rt();
    Lock lock(r.mutex);
    return take_error(r);
}

cudaError_t cudaDeviceSynchronize()
{
    Runtime& r = rt();
    Lock lock(r.mutex);
    @autoreleasepool { wait_all(r); }
    return take_error(r);
}

cudaError_t ghl_metal_malloc(void** ptr, size_t bytes)
{
    Runtime& r = rt();
    Lock lock(r.mutex);
    *ptr = nullptr;
    if (!r.device) return cudaErrorNoDevice;
    if (bytes == 0) return cudaSuccess;
    @autoreleasepool {
        id<MTLBuffer> b = [r.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) return cudaErrorMemoryAllocation;
        end_encoder(r);                               // the next one must declare it
        r.buffers[b.gpuAddress] = b;
        *ptr = reinterpret_cast<void*>(b.gpuAddress);
    }
    return cudaSuccess;
}

cudaError_t cudaFree(void* ptr)
{
    if (!ptr) return cudaSuccess;
    Runtime& r = rt();
    Lock lock(r.mutex);
    @autoreleasepool {
        wait_all(r);
        return r.buffers.erase(reinterpret_cast<uint64_t>(ptr)) ? cudaSuccess : cudaErrorInvalidValue;
    }
}

cudaError_t cudaMemset(void* ptr, int value, size_t bytes)
{
    if (bytes == 0) return cudaSuccess;
    Runtime& r = rt();
    Lock lock(r.mutex);
    @autoreleasepool {
        size_t off = 0;
        id<MTLBuffer> b = find(r, ptr, bytes, &off);
        if (!b) return cudaErrorInvalidValue;
        if (!r.open && r.in_flight.empty()) {
            std::memset((char*)b.contents + off, value, bytes);
            return cudaSuccess;
        }
        end_encoder(r);                               // keep it in order, without a wait
        id<MTLBlitCommandEncoder> blit = [open_buffer(r) blitCommandEncoder];
        [blit fillBuffer:b range:NSMakeRange(off, bytes) value:(uint8_t)value];
        [blit endEncoding];
    }
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind)
{
    if (bytes == 0) return cudaSuccess;
    Runtime& r = rt();
    Lock lock(r.mutex);
    @autoreleasepool {
        wait_all(r);
        if (r.error != cudaSuccess) return take_error(r);
        size_t off = 0;
        if (kind != cudaMemcpyHostToDevice) {
            id<MTLBuffer> b = find(r, src, bytes, &off);
            if (!b) return cudaErrorInvalidValue;
            src = (const char*)b.contents + off;
        }
        if (kind != cudaMemcpyDeviceToHost) {
            id<MTLBuffer> b = find(r, dst, bytes, &off);
            if (!b) return cudaErrorInvalidValue;
            dst = (char*)b.contents + off;
        }
        std::memcpy(dst, src, bytes);
    }
    return cudaSuccess;
}

// ---------------------------------------------------------------------------
// Textures: a GhlTexture header and its texels in one buffer
// ---------------------------------------------------------------------------
cudaError_t cudaMallocArray(cudaArray_t* arr, const cudaChannelFormatDesc* desc,
                            size_t width, size_t height)
{
    *arr = nullptr;
    void* mem = nullptr;
    const GhlTexture h = {(int32_t)width, (int32_t)height, desc->channels, 0};
    cudaError_t e = cudaMalloc(&mem, sizeof(h) + width * height * desc->channels * sizeof(float));
    if (e != cudaSuccess) return e;
    e = cudaMemcpy(mem, &h, sizeof(h), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(mem); return e; }
    *arr = new GhlMetalArray{mem, (int)width, (int)height, desc->channels};
    return cudaSuccess;
}

cudaError_t cudaFreeArray(cudaArray_t arr)
{
    if (!arr) return cudaSuccess;
    const cudaError_t e = cudaFree(arr->mem);
    delete arr;
    return e;
}

cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t w_offset, size_t h_offset,
                                const void* src, size_t src_pitch,
                                size_t width_bytes, size_t height, cudaMemcpyKind kind)
{
    const size_t row = (size_t)dst->width * dst->channels * sizeof(float);
    if (kind != cudaMemcpyHostToDevice || w_offset || h_offset
        || width_bytes != row || src_pitch != row || height != (size_t)dst->height)
        return cudaErrorInvalidValue;                 // whole-image uploads only
    return cudaMemcpy((char*)dst->mem + sizeof(GhlTexture), src, row * height, kind);
}

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* tex, const cudaResourceDesc* res,
                                    const cudaTextureDesc* desc, const cudaResourceViewDesc*)
{
    if (!desc->normalizedCoords || desc->filterMode != cudaFilterModeLinear
        || desc->addressMode[0] != cudaAddressModeClamp
        || desc->addressMode[1] != cudaAddressModeClamp)
        return cudaErrorInvalidValue;                 // the one mode tex2D implements
    *tex = reinterpret_cast<cudaTextureObject_t>(res->res.array.array->mem);
    return cudaSuccess;
}

cudaError_t cudaDestroyTextureObject(cudaTextureObject_t) { return cudaSuccess; }

// ---------------------------------------------------------------------------
// FFT (fft_backend.h)
// ---------------------------------------------------------------------------
namespace {
struct FftGraph { MPSGraph* graph; MPSGraphTensor *in, *out; };
std::map<int, FftGraph>& fft_graphs()
{
    static auto* g = new std::map<int, FftGraph>();
    return *g;
}
} // namespace

bool fft2d_c2c_forward_inplace(void* d_data, int N, const char** err)
{
    if (err) *err = nullptr;
    auto bad = [&](const char* m) { if (err) *err = m; return false; };
    if (!d_data || N <= 0) return bad("fft2d: invalid arguments");

    Runtime& r = rt();
    Lock lock(r.mutex);
    @autoreleasepool {
        wait_all(r);
        if (r.error != cudaSuccess) return bad(cudaGetErrorString(take_error(r)));
        size_t off = 0;
        id<MTLBuffer> b = find(r, d_data, (size_t)N * N * 2 * sizeof(float), &off);
        if (!b || off != 0) return bad("fft2d: not the start of a device buffer");

        NSArray<NSNumber*>* shape = @[@(N), @(N)];
        auto it = fft_graphs().find(N);
        if (it == fft_graphs().end()) {
            FftGraph g;
            g.graph = [MPSGraph new];
            g.in    = [g.graph placeholderWithShape:shape dataType:MPSDataTypeComplexFloat32 name:nil];
            g.out   = [g.graph fastFourierTransformWithTensor:g.in axes:@[@0, @1]
                                                   descriptor:[MPSGraphFFTDescriptor descriptor] name:nil];
            it = fft_graphs().emplace(N, g).first;
        }
        const FftGraph& g = it->second;
        MPSGraphTensorData* in = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:shape
                                                                      dataType:MPSDataTypeComplexFloat32];
        __block NSError* error = nil;
        MPSGraphExecutionDescriptor* d = [MPSGraphExecutionDescriptor new];
        d.waitUntilCompleted = YES;
        d.completionHandler = ^(MPSGraphTensorDataDictionary*, NSError* e) { error = e; };
        MPSGraphTensorDataDictionary* out = [g.graph runAsyncWithMTLCommandQueue:r.queue
                                                                          feeds:@{g.in: in}
                                                                  targetTensors:@[g.out]
                                                               targetOperations:nil
                                                            executionDescriptor:d];
        if (error) return bad("Metal FFT failed");
        [out[g.out].mpsndarray readBytes:b.contents strideBytes:nil];
    }
    return true;
}

void fft_backend_release()
{
    Lock lock(rt().mutex);
    fft_graphs().clear();
}
