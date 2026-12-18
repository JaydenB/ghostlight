// GhostLight's hood / matte box: one place for its maths, so every caller (the ghost trace, a CPU pass such as a body
// flare) cuts the same beam. BodyFlare's makeHood (nuke_body/src/bf_core.h), sized from the frame's edge.
//
//  * The opening sits `L` mm in front of the front vertex. A ray that meets the front element at (u, v) mm, travelling
//    (tX, tY, tz) (tz = sqrt(1 - tX^2 - tY^2), along the axis into the lens), crosses the opening's plane at
//    (u, v) - (tX, tY) / tz * L; it passes if that point is inside: a circle of radius X (round hood) or a rectangle of
//    half sizes X, Y (matte box). hoodMargin() says by how much, mm.
//  * The ghost kernels can't include this file: dev/gen.py patches the same expression into the generated trace
//    (src/gen/gl_trace*.inc: clip modes 1, 4, 6 clip, 5 and 7 take the margin). tests/hood_test.cpp checks that the trace
//    and hoodMargin() cut the same rays. hoodMargin() takes the light at infinity; with a light at a distance
//    (Tracer::lightDist) the kernels test each ray's own direction.
//  * The opening = the front element's clear aperture plus what the frame's edges (plus the clearance, degrees) sweep
//    across L (hoodOpening), so it never vignettes the frame. fitHood() finds the frame edge's slopes by aiming lights
//    all round it (16 a side, so the lens's distortion counts) and caches them per lens, iris, focus and frame.
//
// Needs only the standard library; fitHood / setHood take any tracer with the Blink kernels' fields (glc::Tracer, or the
// CUDA / Metal parameter mirrors after fillCommon).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace glc {

// The knob's types (the `hood` knob: none / round hood / matte box).
enum HoodType { kHoodNone = 0, kHoodRound = 1, kHoodBox = 2 };

// An opening in front of the lens: its type, its distance in front of the front vertex, and half its size across and up
// (a round hood's radius in both), mm.
struct Hood {
  int type = kHoodNone;
  float L = 0.0f, X = 0.0f, Y = 0.0f;
};

// How far inside the opening a ray passes, mm (< 0: the hood blocks it). (u, v): where it meets the front element, mm;
// (tX, tY): its direction's sideways parts (the light's direction, as the trace takes it). Float maths written as the
// generated trace's, so the two agree to the bit.
inline float hoodMargin(const Hood& h, float u, float v, float tX, float tY) {
  const float tz = std::sqrt(std::max(1.0f - tX * tX - tY * tY, 1e-12f));
  const float dx = u - tX / tz * h.L;
  const float dy = v - tY / tz * h.L;
  return h.type == kHoodRound ? h.X - std::sqrt(dx * dx + dy * dy) : std::min(h.X - std::fabs(dx), h.Y - std::fabs(dy));
}
// true if the ray gets past the hood (always, with no hood)
inline bool hoodPasses(const Hood& h, float u, float v, float tX, float tY) {
  return h.type <= kHoodNone || hoodMargin(h, u, v, tX, tY) >= 0.0f;
}

// The opening's half size, mm: the front element's clear radius R0 plus what a slope `slope` (tan of the angle off the
// axis), widened by the clearance, sweeps across `depth`.
inline double hoodOpening(double R0, double depth, double clearDeg, double slope) {
  const double pi = 3.14159265358979323846, m = std::max(0.0, clearDeg) * pi / 180;
  return R0 + depth * std::tan(std::min(std::atan(slope) + m, 89.0 * pi / 180));
}

// The steepest slopes (tan of the angle off the axis) of a light on the frame's edge, as the lens sees it: across, up and
// overall. halfX, halfY: the frame, mm (a tracer's own format may be a wider canvas, gl_anchor.h). Aims 16 lights a
// side (BodyFlare: 6): a lens with mustache distortion (Nikkor 24) has its steepest slope between BodyFlare's points,
// 0.24% steeper -- a 0.26 mm sliver of the rim shadowed behind a 250 mm matte box. Cached (8 entries): it depends on the
// lens, iris, focus and frame, not on the light.
template <class K>
std::array<double, 3> hoodEdgeSlopes(const K& k, float halfX, float halfY) {
  // the per-surface strides of the tracer's spectral and table arrays (glc::ML, glc::NT), read off K's own arrays so
  // this header needs nothing from gl_core.h
  const int ms = int(sizeof(k.sZ) / sizeof(k.sZ[0])), ml = int(sizeof(k.sN) / sizeof(k.sN[0])) / ms, nt = int(sizeof(k.sT) / sizeof(k.sT[0])) / ms;
  const int li = k.nL / 2;
  std::vector<double> key{double(k.nS), double(k.stopIdx), double(halfX), double(halfY), double(k.efl), double(k.mEP), double(k.fno), double(k.fnoOpen),
                          double(k.clearStop), double(k.blades), double(k.irisRot), double(k.bladeCurve), double(k.bladeWear), double(k.irisSemiSolved),
                          double(k.sensorDz), double(k.sensorDzX), double(k.lam[li])};
  for (int i = 0; i < 16 && k.bladeWear; ++i) { key.push_back(k.bladeDA[i]); key.push_back(k.bladeDR[i]); }
  for (int s = 0; s < k.nS; ++s) {
    for (double v : {double(k.sZ[s]), double(k.sR[s]), double(k.sK[s]), double(k.sSA[s]), double(k.sRoll[s]), double(k.sForm[s]), double(k.sN[s * ml + li])}) key.push_back(v);
    for (int t = 0; t < nt; ++t) key.push_back(k.sT[s * nt + t]);
  }
  static std::mutex lock;
  static std::vector<std::pair<std::vector<double>, std::array<double, 3>>> cache;
  {
    std::lock_guard<std::mutex> lk(lock);
    for (auto& c : cache) if (c.first == key) return c.second;
  }
  const int n = 16, N = 4 * (n + 1);
  std::vector<std::array<double, 2>> s(size_t(N), {0.0, 0.0});
  std::atomic<int> next{0};
  auto work = [&]() {
    for (int q; (q = next++) < N;) {
      const int e = q / (n + 1);
      const float a = float(q % (n + 1)) / n;
      // a light on the frame's edge (left, right, top, bottom), in a format of the frame's own size
      K A = k; A.hoodType = 0; A.aimMode = 0; A.halfX = halfX; A.halfY = halfY; A.fmtW = A.fmtH = 1.0f;
      A.lightX = e < 2 ? float(e) : a; A.lightY = e < 2 ? a : float(e - 2);
      A.init();
      const double tz = std::sqrt(std::max(1e-12, 1.0 - double(A.tX) * A.tX - double(A.tY) * A.tY));
      s[q] = {std::fabs(double(A.tX)) / tz, std::fabs(double(A.tY)) / tz};
    }
  };
  std::vector<std::thread> pool;
  const int nt2 = std::max(1, std::min(N, int(std::thread::hardware_concurrency())));
  for (int t = 1; t < nt2; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  std::array<double, 3> sl{0, 0, 0};
  for (int q = 0; q < N; ++q) {
    const int e = q / (n + 1), i = q % (n + 1);
    const double v[3] = {s[q][0], s[q][1], std::hypot(s[q][0], s[q][1])};
    for (int c = 0; c < 3; ++c) {
      // a light whose aim failed (the Newton solve lands far off: rare, e.g. one point of the Mir-1B's edge) is a spike
      // 3-4x its neighbours, not the frame's edge; the edge's own slope changes a few percent from one point to the next
      double nb = 0;
      for (int j : {i - 1, i + 1}) if (j >= 0 && j <= n) { const auto& w = s[size_t(e * (n + 1) + j)]; nb = std::max(nb, c == 0 ? w[0] : c == 1 ? w[1] : std::hypot(w[0], w[1])); }
      if (v[c] <= 1.25 * nb) sl[c] = std::max(sl[c], v[c]);
    }
  }
  // the aim jitters from one light to the next (it centres the direct bundle over a sampled pupil): up to 5e-4 of the
  // slope between these points, so the opening clears 0.2% more (at most 0.4 mm on a 250 mm box)
  for (double& v : sl) v *= 1.002;
  std::lock_guard<std::mutex> lk(lock);
  cache.insert(cache.begin(), {key, sl});
  if (cache.size() > 8) cache.resize(8);
  return sl;
}

// The hood for a filled tracer (fillCommon), `type` (HoodType) `depth` mm in front of the front vertex, `clearDeg`
// degrees of clearance, round a frame of half size halfX x halfY mm. Round hood: a circle at the steepest slope
// overall, cut for the frame's corners. Matte box: a rectangle at the steepest slopes across and up.
template <class K>
Hood fitHood(const K& k, int type, float depth, float clearDeg, float halfX, float halfY) {
  Hood h;
  if (type <= kHoodNone || !(depth > 0.0f)) return h;
  const std::array<double, 3> sl = hoodEdgeSlopes(k, halfX, halfY);
  const double R0 = k.sSA[0];
  h.type = std::min(int(kHoodBox), type); h.L = depth;
  if (h.type == kHoodRound) h.X = h.Y = float(hoodOpening(R0, depth, clearDeg, sl[2]));
  else { h.X = float(hoodOpening(R0, depth, clearDeg, sl[0])); h.Y = float(hoodOpening(R0, depth, clearDeg, sl[1])); }
  return h;
}

// a tracer's hood, and setting it (the trace reads hoodType, hoodL, hoodX, hoodY)
template <class K>
Hood hoodOf(const K& k) { Hood h; h.type = k.hoodType; h.L = k.hoodL; h.X = k.hoodX; h.Y = k.hoodY; return h; }
template <class K>
void setHood(K& k, int type, float depth, float clearDeg, float halfX, float halfY) {
  k.hoodType = 0; k.hoodL = k.hoodX = k.hoodY = 0.0f;           // the fit's aims see no hood
  const Hood h = fitHood(k, type, depth, clearDeg, halfX, halfY);
  k.hoodType = h.type; k.hoodL = h.L; k.hoodX = h.X; k.hoodY = h.Y;
}

}  // namespace glc
