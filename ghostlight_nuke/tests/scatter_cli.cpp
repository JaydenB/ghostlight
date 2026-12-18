// Kernels of gl_scatter.h for tests:  scatter_cli <out.f32> half=<px> key=value ...
#include "gl_scatter.h"
#include <chrono>
#include <fstream>
#include <map>
int main(int argc, char** argv) {
  std::map<std::string, double> a;
  for (int i = 2; i < argc; ++i) { std::string s = argv[i]; auto e = s.find('='); a[s.substr(0, e)] = std::atof(s.c_str() + e + 1); }
  auto g = [&](const char* k, double d) { auto it = a.find(k); return it == a.end() ? d : it->second; };
  glc::ScatterGeom G; glc::ScatterSettings S;
  const glc::SpectralTable& sp = glc::spectralTable(0, int(g("nL", 32)));
  G.nL = sp.n; G.lam = sp.lam; G.cmf = sp.cmf; G.ppmm = g("ppmm", 26.7); G.efl = g("efl", 58); G.fno = g("fno", 16);
  G.bfd = g("bfd", 30); G.nRear = g("nrear", 1.5); G.halfH = g("halfH", 12); G.halfDiag = g("halfDiag", 21.6); G.eDir.assign(sp.n, 1.0);
  S.dots = g("dots", 0) != 0; S.dotGain = g("dotGain", 1); S.pitchUm = g("pitch", 5.98); S.pitchYUm = g("pitchY", 0); S.fill = g("fill", 0.62);
  S.depthWaves = g("depth", 1.15); S.rPd = g("rpd", 0.10); S.rMetal = g("rmetal", 0.75); S.maxOrder = int(g("orders", 6)); S.reflectorMm = g("L", 0);
  S.reflector = int(g("reflector", 0)); S.oval = g("oval", 0);
  S.veil = g("veil", 0) != 0; S.veilGain = g("vgain", 0.03); S.veilSpread = g("vspread", 0.12); S.veilFalloff = g("vfall", 1.5);
  const int hw = int(g("half", 400)), hh = int(g("halfh", hw));
  glc::Kernel K; K.init(hw, hh);
  auto t0 = std::chrono::steady_clock::now();
  if (S.dots) glc::addDots(K, G, S, 8);
  if (S.veil) glc::addVeil(K, G, S, 8);
  auto t1 = std::chrono::steady_clock::now();
  if (g("fft", 0)) {           // convolution check: a random sparse source, direct sum vs FFT
    const int W = 220, H = 150; std::vector<float> src(W * H * 3, 0), o1(W * H * 3, 0), o2(W * H * 3, 0);
    std::srand(3);
    for (int i = 0; i < 25; ++i) { int p = std::rand() % (W * H); for (int c = 0; c < 3; ++c) src[p * 3 + c] = float(std::rand() % 1000) / 100; }
    glc::KernelFFT F; F.build(K.a, K.w, K.h, K.cx, K.cy, W, H, 8); F.apply(src, o1, 8);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if (src[(y * W + x) * 3] || src[(y * W + x) * 3 + 1])
      for (int Y = 0; Y < H; ++Y) for (int X = 0; X < W; ++X) {
        int kx = X - x + K.cx, ky = Y - y + K.cy; if (kx < 0 || ky < 0 || kx >= K.w || ky >= K.h) continue;
        for (int c = 0; c < 3; ++c) o2[(Y * W + X) * 3 + c] += src[(y * W + x) * 3 + c] * K.a[(size_t(ky) * K.w + kx) * 3 + c];
      }
    double m = 0, d = 0; for (size_t i = 0; i < o1.size(); ++i) { m = std::max(m, double(std::fabs(o2[i]))); d = std::max(d, double(std::fabs(o1[i] - o2[i]))); }
    std::printf("fft size %d x %d  max |fft - direct| / max %.2e\n", F.w, F.h, d / m);
  }
  if (g("time", 0)) {
    const int W = int(g("time", 0)), H = W * 9 / 16; std::vector<float> src(size_t(W) * H * 3, 0.001f), o(src.size(), 0);
    auto a0 = std::chrono::steady_clock::now(); glc::KernelFFT F; F.build(K.a, K.w, K.h, K.cx, K.cy, W, H, 8);
    auto a1 = std::chrono::steady_clock::now(); F.apply(src, o, 8); auto a2 = std::chrono::steady_clock::now();
    auto ms = [](auto d) { return std::chrono::duration<double>(d).count() * 1000; };
    std::printf("frame %d: kernel spectrum %.0f ms, convolve %.0f ms (transform %d x %d)\n", W, ms(a1 - a0), ms(a2 - a1), F.w, F.h);
  }
  std::ofstream o(argv[1], std::ios::binary); o.write((const char*)K.a.data(), K.a.size() * 4);
  std::printf("kernel %d x %d in %.0f ms\n", K.w, K.h, std::chrono::duration<double>(t1 - t0).count() * 1000);
}
