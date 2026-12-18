// The CPU renderer: src/gl_cuda.cu's kernels on CPU threads (src/gl_cuda_emu.h), as glc::cpu. The same ghosts, near field
// (the aperture's marks and ringing) and FFTs as on the GPU, so a machine without one renders the same frame, only slower.
// Needs C++20 (std::atomic_ref).
#define GL_CUDA_EMU 1
#include "gl_cuda.cu"
