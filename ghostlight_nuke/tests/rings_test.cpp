// The metal aperture rings (src/gl_rings.h).
//   rings_test                                  the checks:
//     1. the energy: every ring path on a 36 x 24 frame (Helios, f/8, perfect-mirror metal, uncoated glass), as a share of
//        the direct beam: one random ray at a time through the trace, the GPU and the CPU renderers, against the number
//        dev/research/rings_mc.py gets from its own tracer (0.2218, no GhostLight code in it);
//     2. the GPU and the CPU draw the same picture of the finished, bump-mapped metal;
//     3. nothing broken (every pixel finite, none negative beyond what saturated colours are in Rec.709) over lenses, f-stops, blade counts, finishes and previews;
//     4. wide open there is next to no metal in the beam, and the light grows as the blades come in;
//     5. rings on leaves the ghosts and the starburst as they were; off, the layer is empty.
//   rings_test <preset> <fno> <x 0..1> <y 0..1> <out prefix> [surface prefix]     every path's light, and pictures
#include "gl_frame.h"
#include <fstream>
#include <random>

static double corr(const std::vector<float>& a, const std::vector<float>& b) {
  double n = a.size(), x = 0, y = 0, xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < a.size(); ++i) { x += a[i]; y += b[i]; xx += double(a[i]) * a[i]; yy += double(b[i]) * b[i]; xy += double(a[i]) * b[i]; }
  return (xy - x * y / n) / std::sqrt((xx - x * x / n) * (yy - y * y / n));
}
static double sum(const std::vector<float>& v) { double s = 0; for (float x : v) s += x; return s; }
int paths(int argc, char** argv, double* total);
int checks() {
  using namespace glc;
  int bad = 0; std::string err, name;
  auto check = [&](const char* n, bool ok, const char* f, double a, double b, double c) { std::printf("%-52s %s ", n, ok ? "ok  " : "FAIL"); std::printf(f, a, b, c); std::printf("\n"); std::fflush(stdout); bad += !ok; };
  const bool gpu = gpuAvailable(name);
  { const char* a[] = {"", "0", "8", "0.712", "0.667"}; double t[3];
    if (paths(5, const_cast<char**>(a), t)) return 1;
    auto near = [](double v) { return std::fabs(v / 0.2218 - 1) < 0.015; };
    check("light off the metal, against a separate tracer", near(t[0]) && near(t[1]) && near(t[2]), "0.2218 of the beam: rays %.4f  GPU %.4f  CPU %.4f", t[0], t[1], t[2]); }
  FlareFrame ff;
  auto shot = [&](int lens, float fno, int W, int H, float x, float y, const std::function<void(FrameSettings&)>& set, FrameLayers& O) {
    LensData L; parseLens(kPresetData[lens], L, err);
    FrameSettings F; F.S.W = W; F.S.H = H; F.S.halfX = 18; F.S.fno = fno; F.S.blades = 8; F.S.nL = 8; F.S.space = 1; F.S.coat.preset = 3;
    F.S.lightX = x * W; F.S.lightY = y * H; F.S.maxGhosts = 24; F.rays = 160; F.gpu = gpu; F.split = true; F.energy = 1e5f;
    F.rings.on = true; set(F); O = FrameLayers();
    const bool ok = ff.render(L, F, nullptr, O, err, nullptr); if (!ok) std::printf("%s\n", err.c_str()); return ok;
  };
  if (gpu) for (float f : {2.8f, 8.0f}) {
    FrameLayers a, b; shot(0, f, 480, 320, .68f, .7f, [](FrameSettings& F) { F.rings.facets = 48; }, a); shot(0, f, 480, 320, .68f, .7f, [](FrameSettings& F) { F.rings.facets = 48; F.gpu = false; }, b);
    const double c = corr(a.rings, b.rings), e = sum(a.rings) / sum(b.rings);
    check("the same metal on the GPU and the CPU", c > 0.99 && std::fabs(e - 1) < 0.01, "f/%.1f  correlation %.5f  energy ratio %.4f", f, c, e);
  }
  { int n = 0, broken = 0; double low = 0;
    // light of any spectrum is >= 0 in XYZ; in Rec.709 saturated colours (a thin sliver of metal splits into them) are not
    auto look = [&](const FrameLayers& O) {
      ++n; double lo = 0, hi = 0;
      for (size_t i = 0; i + 2 < O.rings.size(); i += 3) {
        const double r = O.rings[i], g = O.rings[i + 1], b = O.rings[i + 2]; if (!std::isfinite(r + g + b)) { ++broken; break; }
        for (double v : {0.4124 * r + 0.3576 * g + 0.1805 * b, 0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0193 * r + 0.1192 * g + 0.9505 * b}) { lo = std::min(lo, v); hi = std::max(hi, v); }
      }
      if (hi > 0) low = std::min(low, lo / hi);
    };
    for (float f : {2.0f, 2.2f, 2.5f, 4.0f, 11.0f, 22.0f}) for (int b : {0, 3, 5, 8, 15}) { FrameLayers O; if (!shot(0, f, 360, 240, .68f, .7f, [&](FrameSettings& F) { F.S.blades = b; F.rings.facets = 24; F.S.nL = 5; }, O)) ++broken; look(O); }
    for (int l = 0; l < kPresetCount; l += 3) for (float f : {2.8f, 8.0f}) { FrameLayers O; if (!shot(l, f, 360, 240, .3f, .8f, [&](FrameSettings& F) { F.rings.facets = 24; F.S.nL = 5; F.S.bladeCurve = .5f; F.rings.finish = l % kRingFinishCount; F.rings.seed = l % 11; }, O)) ++broken; look(O); }
    for (int p : {1, 2}) for (float f : {2.2f, 8.0f}) { FrameLayers O; if (!shot(0, f, 1500, 1000, .68f, .7f, [&](FrameSettings& F) { F.preview = p; }, O)) ++broken; look(O); }
    check("every pixel sound", !broken && low > -0.002, "%.0f renders, %.0f broken, lowest / peak, in XYZ, %.2g", n, broken, low); }
  { double e[4]; int k = 0; for (float f : {2.0f, 2.8f, 5.6f, 8.0f}) { FrameLayers O; shot(0, f, 480, 320, .68f, .7f, [](FrameSettings& F) { F.rings.facets = 48; }, O); e[k++] = sum(O.rings) / sum(O.ghosts); }
    check("none wide open, more as the blades come in", e[0] < 0.002 && e[1] > 10 * e[0] && e[2] > e[1] && e[3] > e[2], "metal / ghost light: f/2 %.5f  f/5.6 %.3f  f/8 %.3f", e[0], e[2], e[3]); }
  { FrameLayers a, b, c; shot(0, 5.6f, 480, 320, .68f, .7f, [](FrameSettings&) {}, a); shot(0, 5.6f, 480, 320, .68f, .7f, [](FrameSettings& F) { F.rings.on = false; }, b);
    double d = 0, m = 0; for (size_t i = 0; i < a.ghosts.size(); ++i) { d = std::max(d, double(std::fabs(a.ghosts[i] - b.ghosts[i]))); m = std::max(m, double(b.ghosts[i])); }
    double s = 0; for (size_t i = 0; i < a.spikes.size(); ++i) s = std::max(s, double(std::fabs(a.spikes[i] - b.spikes[i])));
    check("the ghosts and starburst don't change", d < 1e-4 * m && s == 0 && sum(b.rings) == 0 && sum(a.rings) > 0, "largest ghost change / peak %.1e  starburst %.1e  metal when off %.1g", d / m, s, sum(b.rings)); }
  std::printf("%s\n", bad ? "FAILURES" : "rings OK");
  return bad;
}
int main(int argc, char** argv) { if (argc < 6) return checks(); double t[3]; return paths(argc, argv, t); }

int paths(int argc, char** argv, double* total) {
  using namespace glc;
  LensData L; std::string err;
  if (argc < 5 || !parseLens(kPresetData[std::atoi(argv[1])], L, err)) { std::printf("%s\n", err.c_str()); return 2; }
  Settings S; S.W = 600; S.H = 400; S.halfX = 18; S.fno = float(std::atof(argv[2])); S.blades = 8; S.nL = 16; S.space = 1; S.aimMode = 0; S.bare = 1;
  Tracer T; fillCommon(T, L, spectralTable(1, 16), S);
  Tracer A0 = T; A0.lightX = 300; A0.lightY = 200; A0.init();
  double eAxis = 0; for (int l = 0; l < T.nL; ++l) eAxis += double(A0.directEnergy(l)) * T.cmf[l * 3 + 1];
  T.lightX = float(std::atof(argv[3]) * 600); T.lightY = float(std::atof(argv[4]) * 400); T.init();
  RingSettings R; R.on = true; R.thickMm = 0; setRings(T, R, 1);
  for (float& v : T.mR) v = 1.0f;
  T.mLobe = 0; T.mLobeN = 0;
  if (argc > 6) {                                          // the metal's surface itself, 8 um a pixel: all facets, then one
    const int n = 1200; Tracer k = T; RingSettings Q; Q.on = true; setRings(k, Q, kMaxFacets); double s = 0, c = 0;
    for (int f = -1; f < 60; f += 20) {
      std::vector<float> m(size_t(n) * n, 0.0f);
      for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        const float x = i * 0.008f - 1.0f, y = (j - n / 3) * 0.008f; float& v = m[size_t(j) * n + i];
        int mb = std::hypot(x, y) > k.irisClear ? 255 : 0; for (int b = 1; b <= k.blades && !mb; ++b) if (k.metalMargin(x, y, 1, b) > 0) mb = b;
        if (!mb) continue;
        if (f < 0) { for (int l = 0; l < kMaxFacets; ++l) v += k.metalShade(x, y, 1, mb, l, 8, 0.008f) / kMaxFacets; s += v; ++c; } else v = k.metalShade(x, y, 1, mb, f, 8, 0.008f);
      }
      std::ofstream o(std::string(argv[6]) + "_" + std::to_string(f < 0 ? 0 : f) + ".f32", std::ios::binary); o.write((char*)m.data(), m.size() * 4);
    }
    std::printf("the surface's mean over all facets %.4f\n", s / c); return 0;
  }
  if (argc > 5) std::printf("iris: blade tips %.4f, clear %.4f; the light comes in along %.5f %.5f\n", T.irisSemi, T.irisClear, T.tX, T.tY);
  std::string name; const Backend& G = pickDevice(true, name); const Backend& C = pickDevice(false, name);
  Tracer K = T; double tot[3] = {0, 0, 0};
  for (int g = 0; g < T.nG; ++g) {
    std::mt19937 rng(g); std::uniform_real_distribution<float> U(-T.R0, T.R0);
    double e = 0; long n = 0;
    const int mid = 8;
    while (n < 2000000) {
      const float u = U(rng), v = U(rng); float o[10];
      if (u * u + v * v > T.R0 * T.R0) continue;
      ++n;
      if (K.traceRay(T.gQ[g], T.gP[g], mid, u, v, T.tX, T.tY, 1, o) == 1 && std::fabs(o[0]) < 18 && std::fabs(o[1]) < 12) e += o[2];
    }
    const double mono = e / n / A0.directEnergy(mid);
    double dev[2];
    for (int b = 0; b < 2; ++b) {
      Tracer t = T; t.nG = 1; t.gQ[0] = T.gQ[g]; t.gP[0] = T.gP[g];
      GpuJob j; j.W = 600; j.H = 400; j.N = 401; j.nGhosts = 1; j.nLam = T.nL; j.probe = 128; j.refine = 48; j.minCell = 0.35f; j.R0 = T.R0; j.spacing = 0.1f; j.cellPx = 0;
      std::vector<GpuLight> l{{T.tX, T.tY, float(1 / eAxis), float(1 / eAxis), float(1 / eAxis), 0.0f}};
      std::vector<float> im(600 * 400 * 3, 0.0f);
      if (!(b ? C : G).ghosts(&t, packBytes(), j, l, im, err, nullptr, nullptr)) { std::printf("%s\n", err.c_str()); return 1; }
      dev[b] = 0; for (size_t i = 1; i < im.size(); i += 3) dev[b] += im[i];
      if (argc > 5) { std::ofstream f(std::string(argv[5]) + (b ? "_cpu_" : "_gpu_") + std::to_string(g) + ".f32", std::ios::binary); f.write((char*)im.data(), im.size() * 4); }
    }
    if (argc > 5) std::printf("path %d %d   one ray at a time (550 nm or so) %.5f   GPU %.5f   CPU %.5f\n", T.gQ[g], T.gP[g] & 255, mono, dev[0], dev[1]);
    tot[0] += mono; tot[1] += dev[0]; tot[2] += dev[1];
  }
  for (int i = 0; i < 3; ++i) total[i] = tot[i];
  if (argc > 5) std::printf("all            %.5f   GPU %.5f   CPU %.5f\n", tot[0], tot[1], tot[2]);
  return 0;
}
