// ============================================================================
// metal_runtime.h - kernel launches for the Metal backend.
// ============================================================================
#pragma once

#include <cuda_runtime.h>

// Launch one translated kernel: what `kernel<<<grid, block>>>(args)` becomes.
//
// tu / msl     the .cu the kernel came from and its translated source, compiled
//              on first use and kept for the life of the process.
// kernel       function name; template arguments appended as _0 / _1.
// args         the packed arguments, laid out as the kernel's _args struct.
// shared       the kernel uses __shared__ memory, so blocks must stay whole.
//
// Asynchronous and in order, like CUDA's default stream. A failure is sticky:
// the next cudaDeviceSynchronize / cudaMemcpy returns it.
void ghl_metal_launch(const char* tu, const char* msl, const char* kernel,
                      dim3 grid, dim3 block,
                      const void* args, size_t args_bytes, bool shared);
