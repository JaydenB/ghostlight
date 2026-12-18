// A frame's ghosts for any number of lights, on the GPU when there is one, else the CPU renderer.
#pragma once
#include "gl_core.h"
#include "gl_gpu.h"
#include "gl_fft.h"
#include "gl_scatter.h"
#include "gl_aperture.h"
#include "gl_rings.h"
#include "gl_starburst.h"
#include <array>
#include <cstddef>

namespace glc {

struct Light { float x = 0, y = 0; float rgb[3] = {0, 0, 0}; };      // Nuke pixels; the light's own RGB sum

// the coatings, for cache keys
inline void coatKey(const CoatingSettings& c, std::vector<double>& k) {
  k.push_back(c.preset); k.push_back(c.seed); k.push_back(c.custom);
  if (c.custom) {
    for (const CoatKind& q : c.family.kinds) { k.push_back(q.share); for (const CoatLayer& L : q.stack) { k.push_back(L.film); k.push_back(L.nm); } k.push_back(-1); }
    k.push_back(c.family.jitter);
  }
}

// Bright pixels -> at most `maxLights` lights, all of their energy kept. img: W x H x 3, already
// masked by the source channel. Blocks are split where energy x size^2 is largest.
inline std::vector<Light> clusterSources(const std::vector<float>& img, int W, int H, float threshold, int maxLights) {
  // summed-area tables of the thresholded image (energy and first moments)
  const int W1 = W + 1;
  std::vector<double> T(size_t(W1) * (H + 1) * 5, 0.0);
  for (int y = 0; y < H; ++y) {
    double row[5] = {0, 0, 0, 0, 0};
    for (int x = 0; x < W; ++x) {
      const float* p = &img[(size_t(y) * W + x) * 3];
      const float m = std::max(p[0], std::max(p[1], p[2]));
      if (m > threshold && std::isfinite(m)) {
        const double r = std::max(0.0f, p[0]), g = std::max(0.0f, p[1]), b = std::max(0.0f, p[2]), e = r + g + b;
        row[0] += r; row[1] += g; row[2] += b; row[3] += e * x; row[4] += e * y;
      }
      for (int c = 0; c < 5; ++c) T[(size_t(y + 1) * W1 + x + 1) * 5 + c] = T[(size_t(y) * W1 + x + 1) * 5 + c] + row[c];
    }
  }
  struct Block { int x0, y0, x1, y1; double e[5], cost; };
  auto make = [&](int x0, int y0, int x1, int y1) {
    Block b{x0, y0, x1, y1, {}, 0};
    for (int c = 0; c < 5; ++c)
      b.e[c] = T[(size_t(y1) * W1 + x1) * 5 + c] - T[(size_t(y0) * W1 + x1) * 5 + c] - T[(size_t(y1) * W1 + x0) * 5 + c] + T[(size_t(y0) * W1 + x0) * 5 + c];
    const double s = std::max(x1 - x0, y1 - y0);
    b.cost = s <= 1 ? 0 : std::max(0.0, b.e[0] + b.e[1] + b.e[2]) * s * s;
    return b;
  };
  auto less = [](const Block& a, const Block& b) { return a.cost < b.cost; };
  std::vector<Block> heap{make(0, 0, W, H)};
  std::vector<Light> out;
  if (!(heap[0].e[0] + heap[0].e[1] + heap[0].e[2] > 0)) return out;
  while (int(heap.size()) < maxLights && heap.front().cost > 0) {
    std::pop_heap(heap.begin(), heap.end(), less);
    const Block b = heap.back(); heap.pop_back();
    Block two[2];
    if (b.x1 - b.x0 >= b.y1 - b.y0) { const int m = (b.x0 + b.x1) / 2; two[0] = make(b.x0, b.y0, m, b.y1); two[1] = make(m, b.y0, b.x1, b.y1); }
    else { const int m = (b.y0 + b.y1) / 2; two[0] = make(b.x0, b.y0, b.x1, m); two[1] = make(b.x0, m, b.x1, b.y1); }
    for (auto& t : two) if (t.e[0] + t.e[1] + t.e[2] > 1e-9) { heap.push_back(t); std::push_heap(heap.begin(), heap.end(), less); }
  }
  for (const Block& b : heap) {
    const double e = b.e[0] + b.e[1] + b.e[2];
    if (!(e > 0)) continue;
    Light l; l.x = float(b.e[3] / e + 0.5); l.y = float(b.e[4] / e + 0.5);
    for (int c = 0; c < 3; ++c) l.rgb[c] = float(b.e[c]);
    out.push_back(l);
  }
  return out;
}

// Light direction and direct-beam luminance over the frame, for many lights: exact on a grid, bicubic between
// (one light is solved exactly, as the CPU renderer does).
class AimTable {
 public:
  void build(const Tracer& base, int threads) {
    const double W = base.fmtW, H = base.fmtH;
    n_.assign(size_t(NX) * NY, {});
    Tracer A = base; A.aimMode = 0; A.lightX = base.fmtW / 2; A.lightY = base.fmtH / 2; A.init();
    eAxis_ = 0;
    for (int l = 0; l < A.nL; ++l) eAxis_ += double(A.directEnergy(l)) * A.cmf[l * 3 + 1];
    const double mid0 = std::max(1e-12f, A.directEnergy(A.nL / 2));
    parallelFor(NX * NY, threads, [&](int k) {
      Tracer T = base; T.aimMode = 0;
      T.lightX = float(W * (k % NX) / (NX - 1)); T.lightY = float(H * (k / NX) / (NY - 1));
      T.init();
      n_[k] = {T.tX, T.tY, float(T.directEnergy(T.nL / 2) / mid0)};
    });
  }
  bool ready() const { return !n_.empty(); }
  // (x, y): fractions of the frame
  void at(float x, float y, float& tx, float& ty, double& e) const {
    const double u = std::max(0.0, std::min(double(NX - 1), double(x) * (NX - 1))), v = std::max(0.0, std::min(double(NY - 1), double(y) * (NY - 1)));
    const int i = std::min(int(u), NX - 2), j = std::min(int(v), NY - 2);
    double wx[4], wy[4], r[3] = {0, 0, 0};
    cr(u - i, wx); cr(v - j, wy);
    for (int b = 0; b < 4; ++b) for (int a = 0; a < 4; ++a) {
      const int X = std::max(0, std::min(NX - 1, i - 1 + a)), Y = std::max(0, std::min(NY - 1, j - 1 + b));
      const auto& q = n_[size_t(Y) * NX + X];
      for (int c = 0; c < 3; ++c) r[c] += wx[a] * wy[b] * q[c];
    }
    tx = float(r[0]); ty = float(r[1]); e = std::max(1e-6, r[2]) * eAxis_;
  }
 private:
  enum { NX = 25, NY = 15 };
  static void cr(double t, double w[4]) {
    w[0] = 0.5 * (-t * t * t + 2 * t * t - t); w[1] = 0.5 * (3 * t * t * t - 5 * t * t + 2);
    w[2] = 0.5 * (-3 * t * t * t + 4 * t * t + t); w[3] = 0.5 * (t * t * t - t * t);
  }
  std::vector<std::array<float, 3>> n_;
  double eAxis_ = 1;
};

inline size_t packBytes() { return offsetof(Tracer, padF) + sizeof(Tracer::padF); }

struct GhostJob {
  Settings S;                  // fno, blades, spectral, film back, ghost gain (lightX/Y, energy unused)
  std::vector<Light> lights;
  bool gpu = true;             // the GPU if there is one, else the CPU backend (gl_cpu.cpp: the same mesh renderer)
  const Backend* dev = nullptr;    // the backend to use (null: pick from `gpu`)
  bool legacyCpu = false;      // the older CPU renderer (gl_core.h Renderer): tests' independent reference
  int rays = 160;              // rays across the direct pupil
  int scale = 1;               // render at 1/scale and upsample (energy kept)
  float cellPx = 0;            // > 0: each ghost's mesh no finer than this many pixels a cell (GpuJob::cellPx)
  bool axisNorm = false;       // a light's rgb is its direct image ON AXIS (one light, panned): the ghosts follow the lens's own
                               // transmission at every angle. Off: rgb is the light's direct image where it is (a plate's pixel,
                               // already vignetted), so ghosts are relative to that.
  const GpuAperture* aperture = nullptr;   // the near field (GPU); null = the geometric iris
  const RingSettings* rings = nullptr;     // render the metal aperture rings' ghosts (gl_rings.h) instead of the glass's
  int lobes = 1;                           // ... with this many samples of their finish's lobe, shared out over the lights
};

// The metal rings' ghosts: the paths that need about the same blur between their lobe samples (ringTravel) are rendered
// together, on a canvas wider than the frame by that blur, blurred and added to the frame.
inline bool ringPasses(const Backend& B, const Tracer& T, const GpuJob& mj, const std::vector<GpuLight>& ml, const RingSettings& R, std::vector<float>& out, int threads,
                       std::string& err, const std::function<bool()>& aborted) {
  const double sig = kLobeBlur * kRingFinishes[std::max(0, std::min(R.finish, kRingFinishCount - 1))].lobeDeg * M_PI / 180 / std::sqrt(2.0), ppx = mj.W / (2.0 * T.halfX), ppy = mj.H / (2.0 * T.halfY);
  std::vector<std::array<int, 2>> surf;                     // one entry for each glass surface
  for (int g = 0; g < T.nG; ++g) { const std::array<int, 2> k{T.gQ[g], T.gP[g] & 255}; if (surf.empty() || surf.back() != k) surf.push_back(k); }
  std::vector<std::array<double, 2>> blur(surf.size());
  parallelFor(int(surf.size()), threads, [&](int i) {
    Tracer t = T; double sx, sy; ringTravel(t, surf[size_t(i)][0], surf[size_t(i)][1], ml[0].tx, ml[0].ty, sx, sy);
    blur[size_t(i)] = {std::min(sx * sig * ppx, 0.12 * mj.W), std::min(sy * sig * ppy, 0.12 * mj.W)};
  });
  std::vector<char> done(surf.size(), 0);
  for (size_t i = 0; i < surf.size(); ++i) {
    if (done[i]) continue;
    const double b0 = std::max(0.5, std::hypot(blur[i][0], blur[i][1]));
    double bx = 0, by = 0; std::vector<char> in(surf.size(), 0);
    for (size_t k = i; k < surf.size(); ++k) {
      const double b = std::max(0.5, std::hypot(blur[k][0], blur[k][1]));
      if (done[k] || b > 1.35 * b0 || b < b0 / 1.35) continue;
      done[k] = in[k] = 1; bx = std::max(bx, blur[k][0]); by = std::max(by, blur[k][1]);
    }
    Tracer t = T; t.nG = 0;
    for (int g = 0; g < T.nG; ++g) for (size_t k = 0; k < surf.size(); ++k) if (in[k] && surf[k][0] == T.gQ[g] && surf[k][1] == (T.gP[g] & 255)) { t.gQ[t.nG] = T.gQ[g]; t.gP[t.nG] = T.gP[g]; ++t.nG; }
    // (what the blur will soften needs no more pixels than that)
    const int px = int(std::ceil(2.5 * bx)), py = int(std::ceil(2.5 * by)), W0 = mj.W + 2 * px, H0 = mj.H + 2 * py, k = std::max(1, std::min(8, int(std::min(bx, by) / 1.6)));
    const int W = std::max(2, (W0 + k - 1) / k), H = std::max(2, (H0 + k - 1) / k);
    const float fx = float(W0) / W, fy = float(H0) / H;
    t.halfX *= float(W0) / float(mj.W); t.halfY *= float(H0) / float(mj.H); t.fmtW = float(W); t.fmtH = float(H);
    GpuJob j = mj; j.W = W; j.H = H; j.nGhosts = t.nG;
    std::vector<float> im(size_t(W) * H * 3, 0.0f);
    const size_t perLight = size_t(t.nG) * 2 * size_t(std::max(j.probe, j.refine)) * size_t(std::max(j.probe, j.refine));
    const size_t most = std::max<size_t>(1, (size_t(1) << 30) / std::max<size_t>(perLight, 1)), round = size_t(std::max(1, T.mLobeN));
    if (most < round) t.mLobeN = int(most);                 // (a very big lens: fewer samples of the lobe rather than a wrong one)
    const size_t step = most < round ? most : most / round * round;       // (a light's sample is its number in the pass: whole rounds only)
    for (size_t at = 0; at < ml.size(); at += step) {
      const std::vector<GpuLight> part(ml.begin() + at, ml.begin() + std::min(ml.size(), at + step));
      if (!B.ghosts(&t, packBytes(), j, part, im, err, aborted, nullptr)) return false;
    }
    ringBlur(im, W, H, bx / fx, by / fy, threads, [](int n, int th, const std::function<void(int)>& f) { parallelFor(n, th, f); });
    const float g = 1.0f / (fx * fy);
    parallelFor(mj.H, threads, [&](int y) {
      const float v = std::max(0.0f, std::min(float(H - 1), (y + py + 0.5f) / fy - 0.5f)); const int j0 = std::min(int(v), H - 2); const float b = v - j0;
      float* o = &out[size_t(y) * mj.W * 3];
      for (int x = 0; x < mj.W; ++x) {
        const float u = std::max(0.0f, std::min(float(W - 1), (x + px + 0.5f) / fx - 0.5f)); const int i0 = std::min(int(u), W - 2); const float a = u - i0;
        const float* p = &im[(size_t(j0) * W + i0) * 3]; const float* q = p + size_t(W) * 3;
        for (int c = 0; c < 3; ++c) o[x * 3 + c] += g * ((1 - b) * ((1 - a) * p[c] + a * p[3 + c]) + b * ((1 - a) * q[c] + a * q[3 + c]));
      }
    });
  }
  return true;
}

// out += every light's ghosts. `used` says what rendered them.
inline bool renderGhosts(const LensData& L, const GhostJob& J, AimTable& aim, std::vector<float>& out, std::string& err,
                         std::string& used, const std::function<bool()>& aborted = nullptr) {
  const int threads = J.S.threads > 0 ? J.S.threads : std::max(1u, std::thread::hardware_concurrency());
  if (J.lights.empty()) return true;
  if (J.scale > 1) {                                   // smaller frame, same field of view
    GhostJob j = J; j.scale = 1;
    const int k = J.scale, w = std::max(2, (J.S.W + k - 1) / k), h = std::max(2, (J.S.H + k - 1) / k);
    const float fx = float(J.S.W) / w, fy = float(J.S.H) / h;
    j.S.W = w; j.S.H = h;
    j.S.halfYOverride = J.S.halfX * float(J.S.H) / float(J.S.W);
    for (auto& l : j.lights) { l.x /= fx; l.y /= fy; }
    std::vector<float> lo(size_t(w) * h * 3, 0.0f);
    if (!renderGhosts(L, j, aim, lo, err, used, aborted)) return false;
    const float g = 1.0f / (fx * fy);
    parallelFor(J.S.H, threads, [&](int y) {
      const float v = std::max(0.0f, std::min(float(h - 1), (y + 0.5f) / fy - 0.5f)); const int j0 = std::min(int(v), h - 2); const float b = v - j0;
      float* o = &out[size_t(y) * J.S.W * 3];
      for (int x = 0; x < J.S.W; ++x) {
        const float u = std::max(0.0f, std::min(float(w - 1), (x + 0.5f) / fx - 0.5f)); const int i0 = std::min(int(u), w - 2); const float a = u - i0;
        const float* p = &lo[(size_t(j0) * w + i0) * 3]; const float* q = p + size_t(w) * 3;
        for (int c = 0; c < 3; ++c) o[x * 3 + c] += g * ((1 - b) * ((1 - a) * p[c] + a * p[3 + c]) + b * ((1 - a) * q[c] + a * q[3 + c]));
      }
    });
    return true;
  }
  Settings S = J.S; S.aimMode = 0; S.thinMip = 1;
  const SpectralTable& sp = spectralTable(S.space, std::max(3, std::min(S.nL, ML)));
  Tracer T;
  fillCommon(T, L, sp, S);
  if (!T.nG) return true;
  bool many = J.lights.size() > 4 && !J.rings;       // (the rings' few lights are solved exactly)
  for (auto& l : J.lights) many = many && l.x >= 0 && l.y >= 0 && l.x <= S.W && l.y <= S.H;   // the table covers the frame
  if (many && !aim.ready()) aim.build(T, threads);
  struct Solved { float tx, ty; double e; };
  std::vector<Solved> sv(J.lights.size());
  Prof tAim("  aim the light(s)");
  if (many) {
    for (size_t i = 0; i < sv.size(); ++i) aim.at(J.lights[i].x / S.W, J.lights[i].y / S.H, sv[i].tx, sv[i].ty, sv[i].e);
  } else {
    std::vector<Tracer> A(sv.size(), T);
    parallelFor(int(sv.size()), threads, [&](int i) { A[i].lightX = J.lights[i].x; A[i].lightY = J.lights[i].y; A[i].init(); });
    std::vector<double> e(sv.size() * T.nL);
    parallelFor(int(e.size()), threads, [&](int k) { const int i = k / T.nL, l = k % T.nL; e[k] = double(A[i].directEnergy(l)) * T.cmf[l * 3 + 1]; });
    for (size_t i = 0; i < sv.size(); ++i) { sv[i] = {A[i].tX, A[i].tY, 0.0}; for (int l = 0; l < T.nL; ++l) sv[i].e += e[i * T.nL + l]; }
  }
  if (J.axisNorm) {
    // relative to the direct beam on axis, not where the light is: off axis the rims cut the direct beam, and dividing the
    // ghosts by it flashed them up at the frame edge (then cut them off where the direct beam is gone though ghosts still pass)
    Tracer A0 = T; A0.lightX = 0.5f * S.W; A0.lightY = 0.5f * S.H; A0.init();
    double eAxis = 0;
    for (int l = 0; l < T.nL; ++l) eAxis += double(A0.directEnergy(l)) * T.cmf[l * 3 + 1];
    for (Solved& v : sv) v.e = eAxis;
  }
  tAim.stop();
  std::string gname;
  if (!J.legacyCpu) {
    const Backend& B = J.dev ? *J.dev : pickDevice(J.gpu, gname);
    if (J.dev) B.available(gname);
    Prof t(B.cpu ? "  ghosts on the CPU" : "  ghosts on the GPU");
    T.lightX = 0.5f * S.W; T.lightY = 0.5f * S.H;
    T.init();
    std::vector<GpuLight> ml;
    if (J.rings && !setRings(T, *J.rings, J.lobes)) return true;
    for (size_t i = 0; i < sv.size(); ++i) {
      const float k = sv[i].e > 1e-12 ? float(S.ghostGain / sv[i].e) : 0.0f;
      ml.push_back({sv[i].tx, sv[i].ty, k * J.lights[i].rgb[0], k * J.lights[i].rgb[1], k * J.lights[i].rgb[2], 0.0f});
    }
    if (J.rings) {
      // every sample of the finish's lobe is a light of its own: as many as the light's disc and the lobe ask for, the two
      // shuffled against each other (both are sunflowers, filled from the middle out)
      const int nd = int(ml.size()), n = std::max(nd, J.lobes);
      std::vector<GpuLight> v;
      for (int i = 0; i < n; ++i) {
        GpuLight q = ml[size_t((i * 19 + 7) % nd)];
        const float w = float(nd) / float(n); q.r *= w; q.g *= w; q.b *= w;
        v.push_back(q);
      }
      ml.swap(v);
    }
    GpuJob mj;
    mj.W = S.W; mj.H = S.H; mj.N = std::max(17, std::min(513, int(2.5f * J.rays) / 8 * 8 + 1)); mj.nGhosts = T.nG; mj.nLam = T.nL;
    mj.minCell = 0.35f; mj.R0 = T.R0; mj.cellPx = J.cellPx;
    {
      // The probe grid covers the whole front element, and must still find the patch of it a ghost's rays come
      // through -- about the entrance pupil, across its narrow way (an anamorphic's is narrower by the squeeze), often
      // less. A lens with a front element far wider than its pupil (a cine zoom: 114 mm against 6.6) seen through 40
      // probes a side had ghosts found on one or two of them, or not at all. So: 6 probes across the pupil (2 with many
      // lights, where the probes are a large part of the work), and the ghosts found on few of them are then probed
      // again, close up, for their box and their size on the sensor (gl_gpu.h).
      Tracer Tq = T;
      const double pupil = std::max(0.2, std::min(2.0 * T.R0, std::fabs(L.efl) / std::max(double(T.fno), std::max(L.fnoOpen, 0.5))) / std::max(1.0, squeeze(Tq)));
      int need = int(std::ceil((many ? 2.0 : 6.0) * 2.0 * T.R0 / pupil));
      // (with the robust aim: a light off the frame gets the whole grid. Far off axis a ghost comes through a sliver of the
      // front glass narrower than the probes' spacing, found on one frame and missed on the next -- it blinked in a pan.
      // 7 frames of a 2048-path lens off the frame: 3.4 s -> 4.8 s. In the frame nothing changes)
      bool off = false; for (const Light& l : J.lights) off = off || l.x < 0 || l.y < 0 || l.x > S.W || l.y > S.H;
      if (off && Tracer::robustAimOn()) need = 128;
      mj.probe = std::max(many ? 20 : 40, std::min(need, many ? 32 : 128));
      mj.refine = many ? 12 : 24;
    }
    mj.spacing = float(std::min(2.0 * T.R0, L.efl / L.fnoOpen) / std::max(8, J.rays - 1));   // `rays` across the entrance pupil
    used = gname;
    if (J.rings) return ringPasses(B, T, mj, ml, *J.rings, out, threads, err, aborted);
    // a few thousand lights per pass keeps GPU indices and memory in range: (light, ghost) pairs x probes < 2^30
    const size_t perLight = size_t(T.nG) * 2 * size_t(std::max(mj.probe, mj.refine)) * size_t(std::max(mj.probe, mj.refine));
    const size_t chunk = std::max<size_t>(1, std::min<size_t>(2048, (size_t(1) << 30) / std::max<size_t>(perLight, 1)));
    for (size_t at = 0; at < ml.size(); at += chunk) {
      const std::vector<GpuLight> part(ml.begin() + at, ml.begin() + std::min(ml.size(), at + chunk));
      if (!B.ghosts(&T, packBytes(), mj, part, out, err, aborted, J.aperture)) return false;
    }
    return true;
  }
  used = "CPU (reference renderer)";
  for (size_t i = 0; i < sv.size(); ++i) {
    Settings s = S;
    s.aimMode = 1; s.aimTX = sv[i].tx; s.aimTY = sv[i].ty;
    s.lightEnergy = 1.0f; s.grid = J.rays; s.axisNorm = J.axisNorm ? 1 : 0;
    for (int c = 0; c < 3; ++c) s.tint[c] = J.lights[i].rgb[c];
    std::vector<float> one;
    Renderer r;
    if (!r.render(L, s, one, err, aborted)) return false;
    for (size_t k = 0; k < one.size(); ++k) out[k] += one[k];
  }
  return true;
}

#include "gl_anchor.h"

// ---------------------------------------------------------------------------- one node frame
struct FrameSettings {
  Settings S;                      // W, H, halfX, fno, blades, irisRotDeg, clearStop, nL, space, maxGhosts, lightX/Y, lightSizeDeg
  int mode = 0;                    // 0 one light, 1 every pixel of a source image
  float energy = 1e5f;             // one light: its direct image's sum
  float tint[3] = {1, 1, 1};
  float threshold = 1.0f; int maxSources = 256; float sourceGain = 1.0f;    // per pixel
  bool ghosts = true; float ghostGain = 1.0f;
  std::vector<uint8_t> pairOn;     // by rank; missing = on
  ScatterSettings scatter;
  RingSettings rings;              // the metal aperture rings: light off the iris itself, back into the ghosts (gl_rings.h)
  ApertureSettings aperture;       // the ghosts' aperture blemishes (S.bladeCurve / bladeWear / bladeSeed go with it)
  StarSettings star;               // the starburst's own obstacles and obstacle image (the blades are shared)
  bool gpu = true; int preview = 0; int rays = 160;   // gpu false (or no GPU): the CPU backend, the same renderer
  float meshPx = 1.5f;             // a ghost's ray mesh needs no cells finer than this many pixels (0 = rays alone decide)
  bool legacyCpu = false;          // tests: the older, independent CPU renderer and no near field
  bool split = false;              // keep the scatter layers apart
  bool reference = false;          // per pixel: every source pixel its own light, full rays and resolution (slow, exact)
  int anchors = 0;                 // per pixel: > 0 = the anchor-grid image operator (gl_anchor.h), this many anchors across
  float hotShare = 0.5f;           // with anchors: the brightest pixels holding this share of the light are rendered as lights
  // one light, motion blur: the scatter (starburst, dots, veil) placed at each of these light positions (px), each with
  // an equal share, instead of at S.lightX/Y alone: the light's path over this render's slice of the shutter
  std::vector<std::array<double, 2>> scatterAt;
};
struct FrameLayers {
  int W = 0, H = 0;
  std::vector<float> ghosts, rings, spikes, dots, veil, source;    // W x H x 3 each (spikes holds all the scatter when not split)
  int nLights = 0, anchorTasks = 0; std::string used;
};

class FlareFrame {
 public:
  bool render(const LensData& lens, const FrameSettings& F, const std::vector<float>* image, FrameLayers& out, std::string& err,
              const std::function<bool()>& aborted = nullptr) {
    Prof total("frame (all)");
    const Settings& S = F.S;
    const int W = S.W, H = S.H, threads = S.threads > 0 ? S.threads : std::max(1u, std::thread::hardware_concurrency());
    if (W < 2 || H < 2) { err = "empty format"; return false; }
    const size_t n = size_t(W) * H * 3;
    out = FrameLayers(); out.W = W; out.H = H;
    std::string gname, whyCpu;
    const Backend& B = pickDevice(F.gpu, gname, &whyCpu);
    const bool legacy = F.legacyCpu && !F.gpu;
    const Backend* dev = legacy ? nullptr : &B;
    const bool gpu = dev && !dev->cpu;
    if (Prof::on()) std::fprintf(stderr, "GhostLight  rendering on %s%s%s\n", legacy ? "the reference CPU renderer" : gname.c_str(), whyCpu.empty() || gpu ? "" : ": ", gpu ? "" : whyCpu.c_str());
    // the lens with the unticked pairs taken out
    LensData L = lens;
    if (!F.pairOn.empty()) {
      L.q.clear(); L.p.clear(); L.share.clear();
      for (size_t i = 0; i < lens.q.size(); ++i)
        if (i >= F.pairOn.size() || F.pairOn[i]) { L.q.push_back(lens.q[i]); L.p.push_back(lens.p[i]); L.share.push_back(lens.share[i]); }
    }
    // ---- the light(s)
    std::vector<Light> lights;
    if (F.mode == 1) {
      out.source.assign(n, 0.0f);
      if (image && image->size() == n)
        parallelFor(H, threads, [&](int y) {
          for (size_t i = size_t(y) * W * 3; i < size_t(y + 1) * W * 3; i += 3) {
            const float* p = &(*image)[i];
            const float m = std::max(p[0], std::max(p[1], p[2]));
            if (!(m > F.threshold) || !std::isfinite(m)) continue;
            for (int c = 0; c < 3; ++c) out.source[i + c] = std::max(0.0f, p[c]) * F.sourceGain * F.tint[c];
          }
        });
      if (F.reference) {                               // every pixel above the threshold, as it is
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
          const float* p = &out.source[(size_t(y) * W + x) * 3];
          if (p[0] + p[1] + p[2] > 0) { Light l; l.x = x + 0.5f; l.y = y + 0.5f; for (int c = 0; c < 3; ++c) l.rgb[c] = p[c]; lights.push_back(l); }
        }
      } else {                                         // (previews of the anchor grid group the pixels too: 128 lights fast, 32 fastest)
        const int most = F.preview == 2 ? std::min(F.maxSources, 32) : F.preview == 1 && F.anchors > 0 ? std::min(F.maxSources, 128) : F.maxSources;
        lights = clusterSources(out.source, W, H, 0.0f, std::max(1, most));
      }
    } else {
      const double rad = 0.5 * S.lightSizeDeg * M_PI / 180.0, rpx = std::tan(rad) * L.efl * W / (2.0 * S.halfX);
      int k = S.lightSizeDeg <= 0 || legacy ? 1 : gpu ? (F.preview ? 16 : 48) : (F.preview ? 8 : 16);
      double kx = 1.0, ky = 1.0;                       // a light at a distance: the disc through each meridian's own image
      if (k > 1 && S.lightDistMm > 0.0f) {             // scale there (an anamorphic's is an ellipse on the sensor, round desqueezed)
        Tracer T; fillCommon(T, L, spectralTable(S.space, std::max(3, std::min(S.nL, ML))), S); T.init();
        double sx, sy;
        if (lightScale(T, sx, sy)) { kx = sx / std::fabs(L.efl); ky = sy / std::fabs(L.efl); }
        // ... and points enough that each one's sharp streak lies within half a pixel of the next (4 per pixel of radius):
        // 48 striped the streak of a big disc
        // ... and no more than 4 px apart over its area (2026-12-15: a long lens's 200 px lamp at 9 px rippled its near-focus
        // ghosts, one sharp copy per point)
        if (!F.preview) k = std::max(k, std::min(2048, int(std::ceil(std::max(4.0 * rpx * std::max(kx, ky), M_PI * rpx * rpx * kx * ky / 16.0)))));
      }
      for (int i = 0; i < k; ++i) {                    // the light's disc as a sunflower of points
        Light l;
        const double r = k > 1 ? rpx * std::sqrt((i + 0.5) / k) : 0.0, a = i * 2.399963229728653;
        l.x = float(S.lightX + kx * r * std::cos(a)); l.y = float(S.lightY + ky * r * std::sin(a));
        for (int c = 0; c < 3; ++c) l.rgb[c] = F.energy * F.tint[c] / k;
        lights.push_back(l);
      }
    }
    out.nLights = int(lights.size());
    // ---- ghosts
    out.ghosts.assign(n, 0.0f);
    if (F.ghosts && F.ghostGain > 0 && !lights.empty()) {
      GhostJob J; J.S = S; J.S.ghostGain = F.ghostGain; J.lights = lights; J.gpu = gpu; J.dev = dev; J.legacyCpu = legacy;
      J.axisNorm = F.mode == 0;                        // one light: its brightness is fixed on axis
      if (!legacy) J.S.lightSizeDeg = 0.0f;            // the disc is in the lights already
      const double many = double(lights.size());
      J.rays = F.reference ? F.rays : std::max(24, int(F.rays * std::pow(many, -1.0 / 3.0)));
      J.scale = many > 4 && !F.reference ? 2 : 1;
      J.cellPx = F.reference ? 0.0f : F.meshPx;
      if (F.preview == 1 && !F.reference) { J.rays = std::max(24, J.rays * 2 / 5); J.S.nL = std::min(S.nL, 8); J.scale *= 2; }
      if (F.preview == 2 && !F.reference) { J.rays = std::max(16, J.rays / 4); J.S.nL = std::min(S.nL, 5); J.scale *= 4; }
      std::vector<double> key{double(S.fno), double(S.blades), double(S.irisRotDeg), double(S.clearStop), double(S.halfX), double(S.nL), double(S.space),
                              double(W), double(H), double(J.S.nL), L.efl, L.fnoOpen, double(L.N), L.s.empty() ? 0.0 : L.s[0][1]};
      key.push_back(S.bladeCurve); key.push_back(S.bladeWear); key.push_back(S.bladeSeed); key.push_back(S.focusMm); key.push_back(S.lightDistMm);
      key.push_back(S.hood); key.push_back(S.hood > 0 ? S.hoodDepth : 0.0f); key.push_back(S.hood > 0 ? S.hoodClearDeg : 0.0f);
      coatKey(S.coat, key);
      if (key != aimKey_) { aim_ = AimTable(); aimKey_ = key; }
      if (dev && (F.aperture.ringing > 0 || F.aperture.blemished())) {
        Prof t("near field (aperture slices)");
        if (!nearField(*dev, L, J.S, F.aperture, F.preview, threads, err)) return false;
        J.aperture = &near_;
      }
      if (F.mode == 1 && F.anchors > 0 && !F.reference && !F.preview) {
        // two tiers: the brightest pixels (the share of the light hotShare, at most 1024 of them) each as a light, exactly;
        // the rest through the anchors, whose blended shapes matter least on diffuse light
        std::vector<float> cold = out.source;
        if (F.hotShare > 0) {
          std::vector<std::pair<float, int>> px;
          double tot = 0;
          for (int i = 0; i < W * H; ++i) { const float e = cold[size_t(i) * 3] + cold[size_t(i) * 3 + 1] + cold[size_t(i) * 3 + 2]; if (e > 0) { px.push_back({e, i}); tot += e; } }
          std::sort(px.begin(), px.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
          double acc = 0;
          std::vector<Light> hl;                         // each its own light: hot pixels can be far apart
          for (size_t k = 0; k < px.size() && k < 1024 && acc < F.hotShare * tot; ++k) {
            const size_t i = size_t(px[k].second) * 3;
            Light l; l.x = float(px[k].second % W) + 0.5f; l.y = float(px[k].second / W) + 0.5f;
            for (int c = 0; c < 3; ++c) { l.rgb[c] = cold[i + c]; cold[i + c] = 0; }
            hl.push_back(l); acc += px[k].first;
          }
          if (!hl.empty()) {
            Prof t("ghosts: the brightest pixels as lights");
            GhostJob HJ = J; HJ.lights = hl; HJ.scale = 1;
            HJ.rays = std::max(24, int(F.rays * std::pow(double(hl.size()), -1.0 / 6.0)));
            if (!renderGhosts(L, HJ, aim_, out.ghosts, err, out.used, aborted)) return false;
          }
        }
        AnchorJob AJ; AJ.S = J.S; AJ.cellPx = J.cellPx; AJ.across = F.anchors; AJ.gpu = gpu; AJ.dev = dev; AJ.legacyCpu = legacy; AJ.aperture = J.aperture;
        AJ.rays = F.preview == 2 ? std::max(16, F.rays / 4) : F.preview == 1 ? std::max(24, F.rays * 2 / 5) : F.rays;
        Prof t("ghosts: the anchor grid");
        if (!renderGhostsAnchored(L, AJ, cold, out.ghosts, err, out.used, aborted, &out.anchorTasks)) return false;
      } else { Prof t("ghosts"); if (!renderGhosts(L, J, aim_, out.ghosts, err, out.used, aborted)) return false; }
    }
    // ---- the metal aperture rings: ghosts with the iris itself as one of their two mirrors
    if (F.rings.on && F.rings.gain > 0 && !lights.empty() && !legacy) {
      Prof t("aperture rings");
      out.rings.assign(n, 0.0f);
      GhostJob J; J.S = S; J.S.ghostGain = F.rings.gain; J.S.lightSizeDeg = 0.0f; J.gpu = gpu; J.dev = dev; J.axisNorm = F.mode == 0; J.rings = &F.rings;
      J.lobes = std::max(8, std::min(F.preview ? 24 : kMaxFacets, F.rings.facets));
      J.lights = lights;
      if (F.mode == 1) J.lights = clusterSources(out.source, W, H, 0.0f, F.preview ? 16 : 64);
      J.rays = std::max(24, int(F.rays * std::pow(double(std::max(J.lobes, int(J.lights.size()))), -1.0 / 3.0)));
      J.cellPx = F.meshPx; J.scale = 1;       // (the metal's scratches are a pixel or two wide)
      if (F.preview) { J.S.nL = std::min(S.nL, F.preview == 2 ? 5 : 8); J.scale = F.preview == 2 ? 4 : 2; }
      std::string used;
      if (!renderGhosts(L, J, aim_, out.rings, err, used, aborted)) return false;
    }
    if (out.used.empty()) out.used = legacy ? "CPU (reference renderer)" : gname;
    if (aborted && aborted()) { err = "aborted"; return false; }
    // ---- source scatter: shift-invariant kernels, drawn at the light or convolved with the source image
    const ScatterSettings& C = F.scatter;
    if (lights.empty() || !(C.spikes || C.dots || C.veil)) return true;
    int hw = W, hh = H;
    if (F.mode == 0) {                                 // a light off the frame needs a longer kernel (to 3 frames)
      auto grow = [](int full, double p) { const double far = std::max(std::fabs(p), std::fabs(full - p)); return far <= full ? full : std::min(3 * full, int(std::ceil(far / 128.0)) * 128); };
      hw = grow(W, S.lightX); hh = grow(H, S.lightY);
    }
    PupilUse pu;                                       // (the starburst is one PSF for the whole frame: on axis, no rims)
    { Prof t("scatter kernels"); if (!kernels(L, F, hw, hh, gpu ? dev : nullptr, threads, pu, err, aborted)) return false; }
    Prof tc("scatter: place / convolve");
    std::vector<float>* dst[3] = {&out.spikes, &out.dots, &out.veil};
    const float gain[3] = {C.spikeGain, C.dotGain, C.veilGain};
    // one light: its scatter comes from the light that reaches the sensor, which off axis the lens vignettes (the light's
    // brightness is fixed on axis, as the ghosts')
    double vignette = 1.0;
    if (F.mode == 0) {
      const SpectralTable& sp = spectralTable(S.space, std::max(3, std::min(S.nL, ML)));
      Settings a = S; a.aimMode = 0;
      Tracer T1; fillCommon(T1, L, sp, a); Tracer T0 = T1; T1.init();
      T0.lightX = 0.5f * W; T0.lightY = 0.5f * H; T0.init();
      double e1 = 0, e0 = 0;
      for (int l = 0; l < T1.nL; ++l) { e1 += double(T1.directEnergy(l)) * T1.cmf[l * 3 + 1]; e0 += double(T0.directEnergy(l)) * T0.cmf[l * 3 + 1]; }
      vignette = e0 > 1e-12 ? std::max(0.0, e1 / e0) : 1.0;
    }
    for (int i = 0; i < 3; ++i) {
      if (!want_[i]) continue;
      std::vector<float>& D = *dst[F.split ? i : 0];
      if (D.empty()) D.assign(n, 0.0f);
      if (F.mode == 0) {
        const Kernel& K = part_[i];
        // (the starburst is lens-free, so the lens's vignetting does not dim it either: it stays as tuned for every lens)
        const double vg = i == 0 ? 1.0 : vignette;
        const bool tails = i == 0 && tails_.ok();      // the starburst past its kernel: the measured tails
        const double rl = rpx_;
        // at the light, or (motion blur) at each point of its path through this slice of the shutter, an equal share each:
        // the kernel's own sub-pixel placement, as a render there would be (a fill of the image afterwards would blur a
        // sharp core across a diagonal streak a second time)
        std::vector<std::array<double, 2>> at = F.scatterAt;
        if (at.empty()) at.push_back({double(S.lightX), double(S.lightY)});
        float k3[3]; for (int c = 0; c < 3; ++c) k3[c] = float(F.energy * F.tint[c] * gain[i] * vg / double(at.size()));
        parallelFor(H, threads, [&](int y) {
          float* o = &D[size_t(y) * W * 3];
          for (const auto& P : at) {
            const double ox = K.cx + 0.5 - P[0], oy = K.cy + 0.5 - P[1];
            const double v = y + oy; const int j = int(std::floor(v)); const float b = float(v - j);
            if (j < 0 || j + 1 >= K.h) {
              if (tails) for (int x = 0; x < W; ++x) { float t3[3]; tails_.at(x + 0.5 - P[0], y + 0.5 - P[1], t3, rl); for (int c = 0; c < 3; ++c) o[x * 3 + c] += k3[c] * t3[c]; }
              continue;
            }
            for (int x = 0; x < W; ++x) {
              const double u = x + ox; const int q = int(std::floor(u)); const float a = float(u - q);
              if (q < 0 || q + 1 >= K.w) {
                if (tails) { float t3[3]; tails_.at(x + 0.5 - P[0], y + 0.5 - P[1], t3, rl); for (int c = 0; c < 3; ++c) o[x * 3 + c] += k3[c] * t3[c]; }
                continue;
              }
              const float* p = &K.a[(size_t(j) * K.w + q) * 3]; const float* r = p + size_t(K.w) * 3;
              for (int c = 0; c < 3; ++c)
                o[x * 3 + c] += k3[c] * ((1 - b) * ((1 - a) * p[c] + a * p[3 + c]) + b * ((1 - a) * r[c] + a * r[3 + c]));
            }
          }
        });
      } else {
        std::vector<float> one(n, 0.0f);
        if (gpu && mk_[i].ready()) { if (!dev->convolve(mk_[i], out.source, one, err)) return false; }
        else ck_[i].apply(out.source, one, threads);
        parallelFor(H, threads, [&](int y) { for (size_t q = size_t(y) * W * 3; q < size_t(y + 1) * W * 3; ++q) D[q] += gain[i] * one[q]; });
      }
    }
    return true;
  }

 private:
  AimTable aim_; std::vector<double> aimKey_;
  GpuAperture near_; std::vector<double> nearKey_;

  // the near-field slices this lens, iris and spectrum need, and which one every (ghost, crossing, wavelength) uses
  bool nearField(const Backend& dev, const LensData& L, const Settings& S0, const ApertureSettings& A, int preview, int threads, std::string& err) {
    Settings S = S0; S.aimMode = 0; S.lightX = 0.5f * S.W; S.lightY = 0.5f * S.H;
    std::vector<double> key{double(S.fno), double(S.blades), double(S.irisRotDeg), double(S.clearStop), double(S.nL), double(S.space), double(S.maxGhosts), double(S.bladeCurve), double(S.bladeWear), double(S.bladeSeed),
                            L.efl, L.fnoOpen, double(L.N), L.s.empty() ? 0.0 : L.s[0][1], A.dust, A.scratches, A.smear, A.hairs, A.onion, A.ringing, double(preview), double(dev.cpu)};
    for (int v : {A.seedDust, A.seedScratches, A.seedSmear, A.seedHairs, A.seedOnion}) key.push_back(v);
    for (size_t i = 0; i < L.q.size(); ++i) key.push_back(L.q[i] * 100 + L.p[i]);
    key.push_back(S.focusMm); key.push_back(S.lightDistMm);
    if (key == nearKey_) return true;
    nearKey_.clear();
    const SpectralTable& sp = spectralTable(S.space, std::max(3, std::min(S.nL, ML)));
    Tracer T; fillCommon(T, L, sp, S); T.init();
    const int n = preview ? 512 : 1024;
    const ApertureRaster R = irisRaster(T, A, n, threads);
    const double px = 2 * R.half / n, r = R.half / 1.28;
    // below tauMin a fringe is under two raster pixels: the plain aperture. Above tauMax (a ghost near focus) the pattern outgrows the raster.
    const double tauMin = 8 * px * px, tauMax = 0.25 * r * r, step = preview ? std::log(1.16) : std::log(1.08);
    std::vector<double> want(size_t(T.nG) * 3 * T.nL, 0.0);
    std::vector<int> use;                                  // grid indices needed
    auto index = [&](double tau) { return std::log(std::min(tau, tauMax) / tauMin) / step; };
    for (int g = 0; g < T.nG; ++g) {
      const int ns = T.gQ[g] < T.stopIdx && T.stopIdx < T.gP[g] ? 3 : 1;
      for (int c = 0; c < ns; ++c) {
        const double z = A.ringing > 0 ? ghostFresnelZ(T, T.gQ[g], T.gP[g], c) : 0.0;
        for (int l = 0; l < T.nL; ++l) {
          const double tau = z * T.lam[l] * 1e-6;
          want[(size_t(g) * 3 + c) * T.nL + l] = tau;
          if (tau > tauMin) { const int i = int(index(tau)); use.push_back(i); use.push_back(i + 1); }
        }
      }
    }
    std::sort(use.begin(), use.end()); use.erase(std::unique(use.begin(), use.end()), use.end());
    std::vector<double> taus;
    for (int i : use) taus.push_back(tauMin * std::exp(i * step));
    if (!dev.nearField(R.a, n, R.half, taus, near_, err)) return false;
    near_.ringing = A.ringing;
    near_.slices.assign(want.size(), 0.0f);
    for (size_t k = 0; k < want.size(); ++k)
      if (want[k] > tauMin) {
        const double i = index(want[k]);
        near_.slices[k] = float(1 + (std::lower_bound(use.begin(), use.end(), int(i)) - use.begin()) + (i - int(i)));
      }
    nearKey_ = key;
    return true;
  }

  // the scatter's three parts (starburst, grid flare, veil), each at gain 1 on its own key; per pixel, their spectra
  Kernel part_[3]; std::vector<double> partKey_[3], specKey_[3]; GpuKernel mk_[3]; KernelFFT ck_[3]; bool want_[3] = {false, false, false};
  Starburst sb_; std::vector<double> sbKey_;     // the starburst's bands (the costly part), kept on their own
  StarTailRGB tails_;                             // ... and its tails in pixels (one light: evaluated past the kernel)
  double rpx_ = 0;                                // the light's radius in pixels (it widens the rays' tails)

  struct PupilUse { bool rims = false; float tx = 0, ty = 0; };
  // dev: the GPU backend for FFTs and convolution, null on the CPU (the CPU code here is the same as the CPU backend's)
  bool kernels(const LensData& L, const FrameSettings& F, int hw, int hh, const Backend* dev, int threads, const PupilUse& pu, std::string& err,
               const std::function<bool()>& aborted) {
    const bool gpu = dev != nullptr;
    const Settings& S = F.S; const ScatterSettings& C = F.scatter; const ApertureSettings& A = F.aperture;
    const bool want[3] = {C.spikes, C.dots, C.veil};
    const double ppmm = S.W / (2.0 * S.halfX), rpx = F.mode == 0 ? std::tan(0.5 * S.lightSizeDeg * M_PI / 180.0) * L.efl * ppmm : 0.0;
    std::vector<double> base{double(hw), double(hh), double(S.W), double(S.H), double(S.halfX), double(S.space), double(S.nL), L.efl, L.mEP, L.fnoOpen, double(L.N),
                             L.s.empty() ? 0.0 : L.s[0][1], double(S.fno), double(S.blades), double(S.irisRotDeg), double(S.clearStop), double(S.bladeCurve), double(S.bladeWear),
                             double(S.bladeSeed), double(F.preview != 0), double(gpu), rpx > 0.75 ? rpx : 0.0, double(S.lightDistMm > 0.0f)};
    coatKey(S.coat, base);                           // the direct beam's transmission (eDir) follows the coatings
    std::vector<double> keys[3];
    for (int i = 0; i < 3; ++i) {
      want_[i] = want[i];
      if (!want[i]) continue;
      std::vector<double>& k = keys[i]; k = base; k.push_back(i);
      if (i == 0) {
        const StarSettings& St = F.star; const ApertureSettings& M = St.marks;
        if (F.mode == 0) { k[0] = 0; k[1] = 0; }         // one light: a kernel as small as the near part, wherever the light is
        for (double v : {double(C.spikeScale), double(M.dust), double(M.scratches), double(M.smear), double(M.hairs), double(St.strength), double(St.scale),
                         double(St.rotDeg), St.imageKey, double(St.iw), double(St.ih), double(St.fnoOpen), double(St.glow), double(St.fringe), double(St.strokes), double(St.crack), double(St.seed)}) k.push_back(v);
        for (int v : {M.seedDust, M.seedScratches, M.seedSmear, M.seedHairs}) k.push_back(v);
      } else if (i == 1) {
        for (double v : {double(C.pitchUm), double(C.pitchYUm), double(C.depthWaves), double(C.fill), double(C.rPd), double(C.rMetal), double(C.maxOrder), double(C.reflectorMm),
                         double(C.reflector), double(C.oval), double(A.dust), double(A.scratches), double(A.smear), double(A.hairs), double(A.onion)}) k.push_back(v);
        for (int v : {A.seedDust, A.seedScratches, A.seedSmear, A.seedHairs, A.seedOnion}) k.push_back(v);
      } else {
        for (double v : {double(C.veilSpread), double(C.veilFalloff)}) k.push_back(v);
      }
    }
    bool need = false;
    for (int i = 0; i < 3; ++i) need = need || (want[i] && keys[i] != partKey_[i]);
    if (need) {
      const SpectralTable& sp = spectralTable(S.space, std::max(3, std::min(S.nL, ML)));
      Settings a = S; a.aimMode = 0; a.lightX = 0.5f * S.W; a.lightY = 0.5f * S.H;
      Tracer T; fillCommon(T, L, sp, a); T.init();
      // the light's disc: a light at a distance takes each meridian's own image scale there (lightScale: an anamorphic's disc
      // is an ellipse on the sensor, round desqueezed), as its ghosts do; at infinity, one focal length both ways (as before)
      double rdx = rpx, rdy = rpx;
      if (rpx > 0.75 && S.lightDistMm > 0.0f) {
        double sx, sy;
        if (lightScale(T, sx, sy)) { rdx = rpx * sx / std::fabs(L.efl); rdy = rpx * sy / std::fabs(L.efl); }
      }
      // the geometry the kernels need, at a set of wavelengths
      auto geom = [&](const SpectralTable& t, ScatterGeom& G) {
        Tracer U; fillCommon(U, L, t, a); U.init();
        G.nL = t.n; G.lam = t.lam; G.cmf = t.cmf; G.ppmm = ppmm; G.efl = L.efl; G.fno = U.fno; G.halfH = U.halfY; G.halfDiag = std::hypot(double(U.halfX), double(U.halfY));
        G.bfd = std::max(0.5, -double(L.s[L.N - 1][0])); G.nRear = L.N > 1 ? std::max(1.0, double(U.sN[(L.N - 2) * ML + t.n / 2])) : 1.5;
        G.eDir.resize(t.n);
        parallelFor(t.n, threads, [&](int l) { Tracer B = U; G.eDir[l] = B.directEnergy(l); });
      };
      ScatterSettings C1 = C; C1.spikeGain = C1.dotGain = C1.veilGain = 1.0f;      // gains are applied when the parts are used
      for (int i = 0; i < 3; ++i) {
        if (!want[i] || keys[i] == partKey_[i]) continue;
        partKey_[i].clear(); specKey_[i].clear(); mk_[i].clear(); ck_[i].clear();
        Kernel& K = part_[i]; K = Kernel(); K.init(hw, hh);
        if (i == 0) {
          // the starburst: one PSF for the frame (gl_starburst.h): bands, then the near kernel and the tails in pixels
          Prof t("  starburst");
          // (lens-free: the same pattern for every lens prescription -- no lens transmission tints it either)
          ScatterGeom G32; geom(spectralTable(S.space, 32), G32); std::fill(G32.eDir.begin(), G32.eDir.end(), 1.0);
          // (the same table on the CPU as on the GPU: a farm's CPU render matches the GPU session it was tuned in. At
          // n 1024 its tails took over at half the radius, and bright lights' far streaks differed by up to ~30%)
          const int n = F.preview ? 512 : 2048;
          const double size = std::max(0.05f, C.spikeScale);
          const StarSettings& St = F.star; const ApertureSettings& M = St.marks;
          std::vector<double> sk{double(n), double(gpu), double(S.fno), double(S.blades), double(S.irisRotDeg), double(S.clearStop), double(S.bladeCurve), double(S.bladeWear), double(S.bladeSeed),
                                 M.dust, M.scratches, M.smear, M.hairs, double(St.strength), double(St.scale), double(St.rotDeg), St.imageKey, double(St.iw), double(St.ih),
                                 double(St.fnoOpen), double(St.glow), double(St.fringe), double(St.strokes), double(St.crack), double(St.seed), ppmm, size};
          for (int v : {M.seedDust, M.seedScratches, M.seedSmear, M.seedHairs}) sk.push_back(v);
          if (!(sk == sbKey_ && sb_.ok())) {
            sbKey_.clear(); sb_.clear();
            auto power = [&](const std::vector<cf>& v, int m, int bin, std::vector<float>& o) { return gpu && dev->power(v, m, bin, o); };
            if (!buildStarburst(S, St, n, 1.0 / ppmm, size, threads, power, sb_, aborted)) {
              if (aborted && aborted()) { err = "aborted"; return false; }
            } else sbKey_ = sk;
          }
          if (sb_.ok()) {
            starTails(sb_, G32, size, tails_);
            if (F.mode == 0) {                           // one light: the near part (and the light's blur) only
              const int nh = int(std::ceil(tails_.r1Max + sb_.spotR() + std::max(rdx, rdy) + 3));   // (+ the lens's blur)
              K.init(nh, nh);
            }
            starKernel(K, sb_, tails_, G32, size, threads, false);   // the near part; the tails after the light's blur
          }
          rpx_ = rpx;
        } else if (i == 1) {
          Prof t("  pixel diffraction kernel");
          ScatterGeom Gd; geom(spectralTable(S.space, 32), Gd);   // 32 wavelengths: big discs far out show steps with fewer
          // every dot is an image of the aperture
          apertureStamp(irisRaster(T, A, F.preview ? 128 : 256, threads), std::sqrt(irisArea(T, 360) / M_PI), Gd);
          addDots(K, Gd, C1, threads);
        } else {
          Prof t("  veil kernel");
          ScatterGeom G; geom(sp, G);
          addVeil(K, G, C1, threads);
        }
        if (rpx > 0.75) {                              // a light of some size: the kernel, blurred by its disc
          Prof t("  light size blur");
          Kernel D; const int m = int(std::ceil(std::max(rdx, rdy))) + 1; D.init(m, m);
          double sum = 0;
          const double rm = std::min(rdx, rdy);
          for (int pass = 0; pass < 2; ++pass)
            for (int y = 0; y < D.h; ++y) for (int x = 0; x < D.w; ++x) {
              const double e = rdx == rdy ? rpx - std::hypot(double(x - D.cx), double(y - D.cy))
                                          : rm * (1.0 - std::hypot(double(x - D.cx) / rdx, double(y - D.cy) / rdy));
              const double v = std::max(0.0, std::min(1.0, e + 0.5));
              if (!pass) sum += v; else for (int c = 0; c < 3; ++c) D.a[(size_t(y) * D.w + x) * 3 + c] = float(v / sum);
            }
          std::vector<float> b(K.a.size(), 0.0f);
          GpuKernel mk;
          if (gpu && dev->kernel(D, K.w, K.h, mk, err) && dev->convolve(mk, K.a, b, err)) {}
          else { KernelFFT f; f.build(D.a, D.w, D.h, D.cx, D.cy, K.w, K.h, threads); std::fill(b.begin(), b.end(), 0.0f); f.apply(K.a, b, threads); }
          for (float& v : b) v = std::max(0.0f, v);
          K.a.swap(b);
        }
        if (i == 0 && tails_.ok()) starKernelTails(K, tails_, rpx > 0.75 ? rpx : 0.0, threads);
        partKey_[i] = keys[i];
        if (aborted && aborted()) { err = "aborted"; return false; }
      }
    }
    // per pixel: each part's spectrum at the frame (the part itself is then not needed)
    if (F.mode == 1)
      for (int i = 0; i < 3; ++i) {
        if (!want[i]) continue;
        std::vector<double> sk = partKey_[i]; sk.push_back(S.W); sk.push_back(S.H);
        if (sk == specKey_[i] && (mk_[i].ready() || ck_[i].ready())) continue;
        mk_[i].clear(); ck_[i].clear();
        if (part_[i].empty()) { partKey_[i].clear(); return kernels(L, F, hw, hh, dev, threads, pu, err, aborted); }   // (spent: make it again)
        if (gpu && !dev->kernel(part_[i], S.W, S.H, mk_[i], err)) mk_[i].clear();
        if (!mk_[i].ready()) ck_[i].build(part_[i].a, part_[i].w, part_[i].h, part_[i].cx, part_[i].cy, S.W, S.H, threads);
        specKey_[i] = sk;
        part_[i] = Kernel();
      }
    return true;
  }
};

}  // namespace glc
