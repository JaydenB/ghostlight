// No GPU backend (no CUDA, not Apple Silicon): the CPU renderer and convolution are used.
#include "gl_gpu.h"
namespace glc {
const char* gpuBackend() { return "none"; }
bool gpuAvailable(std::string& name) { name = "no GPU backend in this build"; return false; }
bool gpuGhosts(const void*, size_t, const GpuJob&, const std::vector<GpuLight>&, std::vector<float>&, std::string& err, const std::function<bool()>&, const GpuAperture*) { err = "no GPU"; return false; }
bool gpuKernel(const Kernel&, int, int, GpuKernel&, std::string& err) { err = "no GPU"; return false; }
bool gpuConvolve(const GpuKernel&, const std::vector<float>&, std::vector<float>&, std::string& err) { err = "no GPU"; return false; }
bool gpuNearField(const std::vector<std::complex<float>>&, int, double, const std::vector<double>&, GpuAperture&, std::string& err) { err = "no GPU"; return false; }
bool gpuPower(const std::vector<std::complex<float>>&, int, int, std::vector<float>&) { return false; }
bool gpuReadSlice(const GpuAperture&, int, std::vector<float>&) { return false; }
}  // namespace glc
