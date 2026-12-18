// The render backends: ghosts, the near field, FFTs and the per-pixel convolution.
//   src/gl_cuda.cu    NVIDIA (Linux, Windows): CUDA + cuFFT. The default on the farm.
//   src/gl_metal.mm   Apple Silicon: Metal + MPSGraph.
//   src/gl_gpu_stub.cpp  no GPU in this build: gpuAvailable() is false.
//   src/gl_cpu.cpp    the CPU: gl_cuda.cu's kernels on CPU threads (glc::cpu). Used when there is no GPU or the CPU is asked for.
// Each build links one GPU backend (glc::gpu*) and the CPU one (glc::cpu::gpu*); Backend picks between them.
#pragma once
#include <complex>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace glc {
// an RGB kernel (W x H x 3, y up), centre pixel (cx, cy)
struct Kernel {
  int w = 0, h = 0, cx = 0, cy = 0;
  std::vector<float> a;
  void init(int hw, int hh) { w = 2 * hw + 1; h = 2 * hh + 1; cx = hw; cy = hh; a.assign(size_t(w) * h * 3, 0.0f); }
  bool empty() const { return a.empty(); }
};
const char* gpuBackend();                                  // "CUDA", "Metal" or "none"

struct GpuLight { float tx, ty, r, g, b, pad; };       // direction, RGB energy (cmf weights are applied on the GPU)
struct GpuJob {
  int W, H;
  int N;                 // most mesh nodes per side
  int nGhosts, nLam;
  int probe;             // probe grid per side over the front element
  float minCell;         // cells smaller than this (px^2 per px of length) are splatted
  float spacing;         // ray spacing on the front element, mm
  float R0;              // front element radius, mm
  float cellPx = 0;      // > 0: no finer mesh than this many pixels a cell over the ghost's size (small ghosts, small frames)
  int minMesh = 17;      // ... but at least this many nodes across
  int refine = 24;       // a ghost found on few probes is probed again over its own box, this many a side (0: never)
};

// The probe's second look. A ghost found on fewer than kNarrow probe columns or rows is narrower than the probe grid
// can measure: its box is mostly padding, and its few landings say little of its size on the sensor, which sets its
// mesh. An anamorphic's ghosts are mostly like this (87 of the Cooke zoom's 89, 32 of the Zeiss 50's 96), and one
// through a 1.2 mm sliver of that zoom's 114 mm front element measured 8 px across for a true 49: a mesh too coarse,
// 6% of its light short and its tips cut off. Those are probed again over their own box, GpuJob::refine a side.
// q: a probe's answer, 8 ints (the index box of its hits, then the pixel box of their landings).
constexpr int kNarrow = 6;
inline bool probeNarrow(const int* q) { return q[2] >= q[0] && (q[2] - q[0] < q[3] - q[1] ? q[2] - q[0] : q[3] - q[1]) + 1 < kNarrow; }
// r: a further look's answer over box b (mm). Where its hits run off an edge of b, the ghost goes on past it (a sliver
// the first probe caught on one sample): b grows that way by its own length, and is looked at again. Otherwise b closes
// in on the hits (1.5 of this look's cells clear, as the first box), and is looked at again only if still narrow.
// The pixel box grows to hold every landing seen. Returns whether to look again; q's index box says so too.
constexpr int kLooks = 5;
inline bool probeRefined(float* b, int* q, const int* r, int n, float R0) {
  if (r[2] < r[0]) { q[0] = q[1] = 0; q[2] = q[3] = kNarrow; return false; }      // nothing more found: the box stands
  const float o[4] = {b[0], b[1], b[2], b[3]};
  bool grew = false;
  for (int c = 0; c < 2; ++c) {
    const float ext = o[2 + c] - o[c];
    if (r[c] <= 0 && o[c] > -R0) { b[c] = o[c] - ext > -R0 ? o[c] - ext : -R0; grew = true; }
    if (r[2 + c] >= n - 1 && o[2 + c] < R0) { b[2 + c] = o[2 + c] + ext < R0 ? o[2 + c] + ext : R0; grew = true; }
    if (r[4 + c] < q[4 + c]) q[4 + c] = r[4 + c];
    if (r[6 + c] > q[6 + c]) q[6 + c] = r[6 + c];
  }
  if (grew) { q[0] = q[1] = q[2] = q[3] = 0; return true; }                         // (narrow: looked at again)
  for (int c = 0; c < 2; ++c) {
    const float f = (o[2 + c] - o[c]) / float(n), lo = o[c] + (float(r[c]) - 1.0f) * f, hi = o[c] + (float(r[2 + c]) + 2.0f) * f;
    b[c] = lo > o[c] ? lo : o[c]; b[2 + c] = hi < o[2 + c] ? hi : o[2 + c];
    q[c] = r[c]; q[2 + c] = r[2 + c];
  }
  return probeNarrow(q);
}

// The aperture as the ghosts see it: |Fresnel transform|^2 slices on the GPU (gl_aperture.h), and which slice each
// (ghost, crossing, wavelength) uses: slices[(g * 3 + c) * nL + l], fractional; 0 = the plain aperture.
struct GpuAperture { std::shared_ptr<void> impl; float half = 1, ringing = 1; std::vector<float> slices; };
bool gpuNearField(const std::vector<std::complex<float>>& A, int n, double half, const std::vector<double>& taus, GpuAperture& out, std::string& err);
bool gpuPower(const std::vector<std::complex<float>>& A, int n, int bin, std::vector<float>& out);   // |FFT|^2, summed over bin x bin blocks (unshifted)
bool gpuReadSlice(const GpuAperture& ap, int slice, std::vector<float>& out);

bool gpuAvailable(std::string& name);                  // the GPU's name, or why there is none
// Adds every light's ghosts to out (W x H x 3, row 0 = Nuke y 0). params: the GP struct of gl_metal.mm
// (the head of glc::Tracer, see packParams in gl_frame.h).
bool gpuGhosts(const void* params, size_t paramBytes, const GpuJob& job, const std::vector<GpuLight>& lights,
                 std::vector<float>& out, std::string& err, const std::function<bool()>& aborted, const GpuAperture* ap = nullptr);

// A kernel's spectrum on the GPU, for frames of fw x fh, kept between frames.
struct GpuKernel { std::shared_ptr<void> impl; int fw = 0, fh = 0; bool ready() const { return bool(impl); } void clear() { impl.reset(); } };
bool gpuKernel(const Kernel& K, int fw, int fh, GpuKernel& out, std::string& err);
// out (fw x fh x 3) += src convolved with the kernel
bool gpuConvolve(const GpuKernel& k, const std::vector<float>& src, std::vector<float>& out, std::string& err);


namespace cpu {                                        // the same, on CPU threads (src/gl_cpu.cpp)
const char* gpuBackend();
bool gpuAvailable(std::string& name);
bool gpuGhosts(const void* params, size_t paramBytes, const GpuJob& job, const std::vector<GpuLight>& lights,
               std::vector<float>& out, std::string& err, const std::function<bool()>& aborted, const GpuAperture* ap = nullptr);
bool gpuNearField(const std::vector<std::complex<float>>& A, int n, double half, const std::vector<double>& taus, GpuAperture& out, std::string& err);
bool gpuPower(const std::vector<std::complex<float>>& A, int n, int bin, std::vector<float>& out);
bool gpuReadSlice(const GpuAperture& ap, int slice, std::vector<float>& out);
bool gpuKernel(const Kernel& K, int fw, int fh, GpuKernel& out, std::string& err);
bool gpuConvolve(const GpuKernel& k, const std::vector<float>& src, std::vector<float>& out, std::string& err);
}  // namespace cpu

// One backend's functions. Its GpuAperture / GpuKernel objects only work with it.
struct Backend {
  bool cpu;
  const char* (*backend)();
  bool (*available)(std::string&);
  bool (*ghosts)(const void*, size_t, const GpuJob&, const std::vector<GpuLight>&, std::vector<float>&, std::string&, const std::function<bool()>&, const GpuAperture*);
  bool (*nearField)(const std::vector<std::complex<float>>&, int, double, const std::vector<double>&, GpuAperture&, std::string&);
  bool (*power)(const std::vector<std::complex<float>>&, int, int, std::vector<float>&);
  bool (*readSlice)(const GpuAperture&, int, std::vector<float>&);
  bool (*kernel)(const Kernel&, int, int, GpuKernel&, std::string&);
  bool (*convolve)(const GpuKernel&, const std::vector<float>&, std::vector<float>&, std::string&);
};
inline const Backend& gpuDevice() {
  static const Backend b{false, &gpuBackend, &gpuAvailable, &gpuGhosts, &gpuNearField, &gpuPower, &gpuReadSlice, &gpuKernel, &gpuConvolve};
  return b;
}
inline const Backend& cpuDevice() {
  static const Backend b{true, &cpu::gpuBackend, &cpu::gpuAvailable, &cpu::gpuGhosts, &cpu::gpuNearField, &cpu::gpuPower, &cpu::gpuReadSlice, &cpu::gpuKernel, &cpu::gpuConvolve};
  return b;
}
// the GPU when it is wanted and there is one, else the CPU; name: what renders (or, on the CPU, why the GPU doesn't)
inline const Backend& pickDevice(bool wantGpu, std::string& name, std::string* whyNot = nullptr) {
  std::string g;
  if (wantGpu && gpuAvailable(g)) { name = g; return gpuDevice(); }
  if (whyNot) *whyNot = wantGpu ? g : "the CPU is selected";
  cpu::gpuAvailable(name);
  return cpuDevice();
}

}  // namespace glc
