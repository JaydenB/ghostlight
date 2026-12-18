// The real aperture: blemishes on it (dust, scratches, smear, hairs, ring marks from grinding), the near field it
// throws into every ghost (ringing, shadows), and its far field (the halo the blemishes add around the light).
//
//   Near field.  A ghost is the iris seen out of focus. With the ray matrix [A B; C D] from the iris to the sensor along
//                that ghost's path and collimated light arriving, the Collins integral is a Fresnel transform of the
//                aperture over z = B / M (M = ghost size / iris size, from the same matrices), so the pattern depends
//                on lambda z only. Nothing is tuned: each ghost has its own ringing. (Scandolo et al. 2018 sec. 4.5 and
//                Joo et al. 2016 sec. 5.2 use the same transform with the order chosen by eye.)
//   Far field.   |FFT|^2 of the pupil as the light at that position sees it: iris, rims (cat's eye), blemishes; mapped to
//                the sensor with the lens's own Jacobian, so anamorphics and distortion are right (Schrade et al. 2019
//                trace the same pupil; focus errors and aberrations belong to the plate's own image of the light).
#pragma once
#include "gl_core.h"
#include "gl_fft.h"
#include "gl_scatter.h"

namespace glc {

struct ApertureSettings {
  float dust = 0, scratches = 0, smear = 0, hairs = 0, onion = 0;    // amounts, 0..1
  float ringing = 1.0f;                                              // near-field diffraction in the ghosts: 1 = physical
  int seedDust = 0, seedScratches = 0, seedSmear = 0, seedHairs = 0, seedOnion = 0;   // 0..10: another set of each
  float dustDensity = 1.0f, dustSize = 1.0f;                         // specks per amount and their size: 1 a real lens's (the
                                                                     // ghosts'); the starburst's own dust is an obstacle image's
  bool blemished() const { return dust > 0 || scratches > 0 || smear > 0 || hairs > 0 || onion > 0; }
  bool farField() const { return dust > 0 || scratches > 0 || smear > 0 || hairs > 0; }   // rings on an asphere are a geometry effect in ghosts
};

// ---------------------------------------------------------------------------- ray matrices
// From the iris to the sensor along ghost (q, p), after its crossing number `cross` (0..2), in the x (0) or y (1) meridian:
// M = d(sensor) / d(iris) for collimated light, B = d(sensor) / d(angle at the iris). false if it never crosses.
struct GhostABCD { double M = 0, B = 0; bool ok = false; };
inline GhostABCD ghostMatrix(const Tracer& T, int q, int p, int li, int cross, int axis) {
  GhostABCD r;
  std::vector<std::pair<int, int>> steps;                    // surface, reflect
  const int nSteps = q < 0 ? T.nS : 2 * p - 2 * q + T.nS;
  for (int st = 0; st < nSteps; ++st) {
    int k = st, refl = 0;
    if (q >= 0) {
      int s = st;
      if (s < p) k = s;
      else if ((s -= p) == 0) { k = p; refl = 1; }
      else if ((s -= 1) < p - q - 1) k = p - 1 - s;
      else if ((s -= p - q - 1) == 0) { k = q; refl = 1; }
      else k = q + s;
    }
    steps.push_back({k, refl});
  }
  auto power = [&](int k) {                                  // curvature in this meridian
    if (T.sR[k] == 0.0f) return 0.0;
    const double c = 1.0 / T.sR[k];
    if (T.sForm[k] != 2 && T.sForm[k] != 3) return c;
    const double a = T.sRoll[k] * M_PI / 180.0, w = T.sForm[k] == 2 ? (axis ? std::sin(a) : std::cos(a)) : (axis ? std::cos(a) : std::sin(a));
    return c * w * w;
  };
  // paraxial: s = d(y) per unit length along the direction of travel
  auto trace = [&](size_t from, double y, double s, int dir, int want, size_t& at, double& yAt, double& sAt, int& dirAt) -> double {
    int seen = -1;
    double z = from == 0 ? T.sZ[steps[0].first] : T.sZ[steps[from - 1].first];
    for (size_t i = from; i < steps.size(); ++i) {
      const int k = steps[i].first;
      const double dz = std::fabs(T.sZ[k] - z); y += s * dz; z = T.sZ[k];
      if (want >= 0 && k == T.stopIdx && ++seen == want) { at = i; yAt = y; sAt = s; dirAt = dir; return y; }
      const double n1 = k > 0 ? T.sN[(k - 1) * ML + li] : 1.0, n2 = T.sN[k * ML + li];
      const double c = power(k) * dir;                       // curvature seen along the direction of travel
      if (steps[i].second) { s = s + 2.0 * c * y; dir = -dir; }
      else { const double na = dir > 0 ? n1 : n2, nb = dir > 0 ? n2 : n1; s = (na * s - (nb - na) * c * y) / nb; }
    }
    y += s * std::fabs(z);
    at = steps.size();
    return y;
  };
  size_t at = 0, e = 0; double yS = 0, sS = 0, d0 = 0, d1 = 0; int dir = 1, dd = 1;
  trace(0, 1.0, 0.0, 1, cross, at, yS, sS, dir);
  if (at >= steps.size() || std::fabs(yS) < 1e-12) return r;
  // on from the iris (the stop surface itself is air to air: no power)
  const double yEnd = trace(at + 1, yS, sS, dir, -1, e, d0, d1, dd);
  const double yB = trace(at + 1, 0.0, 1.0, dir, -1, e, d0, d1, dd);
  r.M = yEnd / yS; r.B = yB; r.ok = true;
  return r;
}

// lambda-free Fresnel distance z = |B / M| (mm) of a ghost's crossing; the geometric mean of the two meridians
inline double ghostFresnelZ(const Tracer& T, int q, int p, int cross) {
  double z[2];
  for (int a = 0; a < 2; ++a) {
    const GhostABCD g = ghostMatrix(T, q, p, T.nL / 2, cross, a);
    if (!g.ok) return 0.0;
    z[a] = std::fabs(g.B) / std::max(1e-9, std::fabs(g.M));
  }
  return std::sqrt(std::max(1e-12, z[0]) * std::max(1e-12, z[1]));
}

// ---------------------------------------------------------------------------- the aperture raster
// Complex transmission over a square of half width `half` (mm, iris plane), n x n, y up.
struct ApertureRaster { int n = 0; double half = 1; std::vector<cf> a; };

namespace ap_detail {
struct Rng { uint32_t s; explicit Rng(uint32_t k) : s(k * 2654435761u + 12345u) { for (int i = 0; i < 4; ++i) (*this)(); } double operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s / 4294967296.0; } };
inline float vnoise(float x, float y, uint32_t seed) {            // value noise, -1..1
  const float fx = std::floor(x), fy = std::floor(y); const int ix = int(fx), iy = int(fy);
  auto h = [&](int a, int b) { return hash11(int(seed * 1013u + uint32_t(a) * 73856093u ^ uint32_t(b) * 19349663u)); };
  float u = x - fx, v = y - fy; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
  return (1 - v) * ((1 - u) * h(ix, iy) + u * h(ix + 1, iy)) + v * ((1 - u) * h(ix, iy + 1) + u * h(ix + 1, iy + 1));
}
}  // namespace ap_detail

// The blemishes are fixed in the glass (mm over the wide-open iris of radius Rc): stopping down keeps the ones inside.
// toIris: raster position (mm, raster plane) -> iris plane mm; opening: signed distance (raster px units handled here).
// The edge ramp of the marks: x = signed distance / pixel (inside > 0). bspline: the integral of a cubic B-spline (2 px each
// way) instead of a 1 px linear ramp -- a box lets ~8% of an edge's detail fold back into the transform, a cubic B-spline ~0.2%
// (the starburst reads the transform itself; the ghosts only use the raster as a mask).
inline double apRamp(double x, bool bspline) {
  if (!bspline) return std::max(0.0, std::min(1.0, x + 0.5));
  if (x <= -2) return 0.0;
  if (x >= 2) return 1.0;
  const double a = std::fabs(x);
  double t;                                                           // the integral from 0 to a of the cubic B-spline
  if (a <= 1) t = (2.0 / 3.0) * a - a * a * a / 3.0 + a * a * a * a / 8.0;
  else { const double b = 2 - a; t = 0.5 - b * b * b * b / 24.0; }
  return x >= 0 ? 0.5 + t : 0.5 - t;
}
template <class ToIris, class Open>
void drawAperture(ApertureRaster& R, const ApertureSettings& A, double Rc, double refLamMm, int threads, const ToIris& toIris, const Open& openCov,
                  const double invIris[4], const double irisOrg[2], bool bsplineEdges = false) {
  const int n = R.n; const double px = 2 * R.half / n;
  R.a.assign(size_t(n) * n, cf(0, 0));
  const bool smear = A.smear > 0, onion = A.onion > 0;
  ap_detail::Rng wr(uint32_t(A.seedSmear) * 7 + 3);
  const double wa = wr() * M_PI, wc = std::cos(wa), ws = std::sin(wa);      // the wipe direction
  // by 16 x 16 tiles: one wholly open or wholly shut (its centre well inside / outside, and its corners too) is filled
  // without asking every pixel; only tiles on an edge are drawn pixel by pixel
  const int TB = 16, nt = (n + TB - 1) / TB;
  const double D = 8 * 0.5 * TB * px * std::sqrt(2.0);
  parallelFor(nt * nt, threads, [&](int tk) {
    const int ti = tk % nt, tj = tk / nt, i0 = ti * TB, j0 = tj * TB, i1 = std::min(n, i0 + TB), j1 = std::min(n, j0 + TB);
    const double cc = openCov(0.5 * (i0 + i1) * px - R.half, 0.5 * (j0 + j1) * px - R.half, D);
    int state = cc >= 1 ? 1 : cc <= 0 ? -1 : 0;
    for (int k = 0; k < 4 && state != 0; ++k) {
      const double c = openCov((((k & 1) ? i1 - 1 : i0) + 0.5) * px - R.half, (((k >> 1) ? j1 - 1 : j0) + 0.5) * px - R.half, px);
      if (state > 0 ? c < 1 : c > 0) state = 0;
    }
    if (state < 0) return;
    for (int j = j0; j < j1; ++j) for (int i = i0; i < i1; ++i) {
      const double X = (i + 0.5) * px - R.half, Y = (j + 0.5) * px - R.half;
      const double c = state > 0 ? 1.0 : openCov(X, Y, px);
      if (c <= 0) continue;
      float t = float(c), ph = 0;
      if (smear || onion) {
        double sx, sy; toIris(X, Y, sx, sy);
        if (smear) {                                   // a wiped film: ridges along the wipe, thickness in waves
          const double al = (sx * wc + sy * ws) / Rc, ac = (-sx * ws + sy * wc) / Rc;
          const uint32_t sd = uint32_t(A.seedSmear) * 101u + 7u;
          const float f = 0.8f * ap_detail::vnoise(float(al * 2.5), float(ac * 34), sd) + 0.6f * ap_detail::vnoise(float(al * 5), float(ac * 90), sd + 5) + 0.4f * ap_detail::vnoise(float(al * 8), float(ac * 170), sd + 9);
          const float patch = 0.5f + 0.5f * ap_detail::vnoise(float(al * 1.7 + 9), float(ac * 2.3), sd + 11);
          ph += A.smear * 2.6f * f * patch;
          t *= 1.0f - 0.10f * A.smear * patch;
        }
        if (onion) {                                   // concentric tool marks, a few nm deep, wandering (Joo et al. sec. 4)
          const double r = std::hypot(sx, sy), th = std::atan2(sy, sx);
          const double so = A.seedOnion + 1.0, wob = 0.010 * Rc * (std::sin(3 * th + so) + 0.6 * std::sin(5 * th + 2.1 * so)) * (r / Rc);
          const double rr = (r + wob) / Rc * 72.0;                           // 72 rings to the rim
          const float amp = 0.75f + 0.5f * ap_detail::vnoise(float(rr * 0.6), 3.3f, uint32_t(A.seedOnion) * 13u + 23u);
          ph += float(A.onion * amp * 2 * M_PI * 9e-6 * 0.55 / refLamMm * std::sin(2 * M_PI * rr));   // 9 nm x (n - 1)
        }
      }
      R.a[size_t(j) * n + i] = ph == 0 ? cf(t, 0) : cf(t * std::cos(ph), t * std::sin(ph));
    }
  });
  // specks, scratches and hairs: anti-aliased discs and lines, multiplied in
  auto toRas = [&](double sx, double sy, double& X, double& Y) { const double a = sx - irisOrg[0], b = sy - irisOrg[1]; X = invIris[0] * a + invIris[1] * b; Y = invIris[2] * a + invIris[3] * b; };
  const double scale = std::sqrt(std::fabs(invIris[0] * invIris[3] - invIris[1] * invIris[2]));
  auto dot = [&](double sx, double sy, double rad, double opacity) {
    double X, Y; toRas(sx, sy, X, Y); const double r = rad * scale;
    const double e = r + (bsplineEdges ? 2 * px : 0.0);
    const int x0 = int(std::floor((X - e + R.half) / px)) - 1, x1 = int(std::ceil((X + e + R.half) / px)) + 1, y0 = int(std::floor((Y - e + R.half) / px)) - 1, y1 = int(std::ceil((Y + e + R.half) / px)) + 1;
    const double soft = std::min(1.0, r / px);       // a speck under a pixel dims it by its area
    for (int j = std::max(0, y0); j < std::min(n, y1); ++j) for (int i = std::max(0, x0); i < std::min(n, x1); ++i) {
      const double d = std::hypot((i + 0.5) * px - R.half - X, (j + 0.5) * px - R.half - Y);
      const double c = apRamp((std::max(r, 0.5 * px) - d) / px, bsplineEdges) * soft * soft;
      if (c > 0) R.a[size_t(j) * n + i] *= float(1 - opacity * c);
    }
  };
  auto line = [&](double ax, double ay, double bx, double by, double wid, double opacity) {
    double X0, Y0, X1, Y1; toRas(ax, ay, X0, Y0); toRas(bx, by, X1, Y1);
    const double w = 0.5 * wid * scale, len = std::max(1e-9, std::hypot(X1 - X0, Y1 - Y0)), ux = (X1 - X0) / len, uy = (Y1 - Y0) / len, soft = std::min(1.0, 2 * w / px), hw = std::max(w, 0.5 * px);
    const double pad = bsplineEdges ? 2 * px : 0.0;
    const int x0 = int(std::floor((std::min(X0, X1) - hw - pad + R.half) / px)) - 1, x1 = int(std::ceil((std::max(X0, X1) + hw + pad + R.half) / px)) + 1;
    const int y0 = int(std::floor((std::min(Y0, Y1) - hw - pad + R.half) / px)) - 1, y1 = int(std::ceil((std::max(Y0, Y1) + hw + pad + R.half) / px)) + 1;
    for (int j = std::max(0, y0); j < std::min(n, y1); ++j) for (int i = std::max(0, x0); i < std::min(n, x1); ++i) {
      const double x = (i + 0.5) * px - R.half - X0, y = (j + 0.5) * px - R.half - Y0, al = x * ux + y * uy, ac = std::fabs(-x * uy + y * ux);
      const double c = apRamp((hw - ac) / px, bsplineEdges) * std::max(0.0, std::min(1.0, std::min(al, len - al) / px + 0.5)) * soft;
      if (c > 0) R.a[size_t(j) * n + i] *= float(1 - opacity * c);
    }
  };
  if (A.dust > 0) {
    ap_detail::Rng g(uint32_t(A.seedDust) * 31 + 1);
    const int k = int((30 + 170 * A.dust) * std::max(0.0f, A.dustDensity));
    for (int i = 0; i < k; ++i) { const double r = Rc * std::sqrt(g()), t = 2 * M_PI * g(), z = std::pow(g(), 3.0), o = 0.45 + 0.5 * g(); dot(r * std::cos(t), r * std::sin(t), Rc * A.dustSize * (0.0015 + 0.014 * z) * std::sqrt(std::min(1.0f, A.dust + 0.15f)), o); }
  }
  if (A.scratches > 0) {                               // cleaning marks: mostly arcs of one wipe, some stray
    ap_detail::Rng g(uint32_t(A.seedScratches) * 57 + 2);
    const int k = int(12 + 70 * A.scratches); const double base = g() * M_PI;
    for (int i = 0; i < k; ++i) {
      const double r = Rc * 0.95 * std::sqrt(g()), t = 2 * M_PI * g(), a = base + (g() < 0.75 ? 0.35 * (g() - 0.5) : M_PI * g()), L = Rc * (0.15 + 0.9 * g() * g()), w = Rc * (0.0006 + 0.0022 * g()), o = 0.25 + 0.5 * g();
      const double bend = 0.25 * (g() - 0.5); double x = r * std::cos(t), y = r * std::sin(t), an = a - 0.5 * bend; const int sg = 8;
      for (int s = 0; s < sg; ++s) { const double nx = x + L / sg * std::cos(an), ny = y + L / sg * std::sin(an); line(x, y, nx, ny, w, o); x = nx; y = ny; an += bend / sg; }
    }
  }
  if (A.hairs > 0) {
    ap_detail::Rng g(uint32_t(A.seedHairs) * 91 + 4);
    const int k = int(1 + 5 * A.hairs);
    for (int i = 0; i < k; ++i) {
      const double r = Rc * 0.7 * std::sqrt(g()), t = 2 * M_PI * g(), w = Rc * (0.006 + 0.006 * g()), L = Rc * (0.5 + 1.0 * g()), bend = 2.6 * (g() - 0.5); double x = r * std::cos(t), y = r * std::sin(t), an = 2 * M_PI * g(); const int sg = 24;
      for (int s = 0; s < sg; ++s) { const double nx = x + L / sg * std::cos(an), ny = y + L / sg * std::sin(an); line(x, y, nx, ny, w, 0.85); x = nx; y = ny; an += bend / sg * (0.5 + s / double(sg)); }
    }
  }
}

// the iris-plane raster of the near field: the iris itself plus the blemishes
inline ApertureRaster irisRaster(const Tracer& T0, const ApertureSettings& A, int n, int threads) {
  ApertureRaster R; R.n = n; R.half = 1.28 * std::max(1e-6f, T0.blades >= 3 ? std::max(T0.irisSemi, 0.0f) : T0.irisSemi);
  if (T0.irisClear > 0) R.half = std::min(R.half, 1.28 * double(T0.irisClear));
  const double id[4] = {1, 0, 0, 1}, org[2] = {0, 0};
  drawAperture(R, A, T0.sSA[T0.stopIdx], 550e-6, threads, [](double X, double Y, double& x, double& y) { x = X; y = Y; },
               [&](double X, double Y, double px) { Tracer& T = const_cast<Tracer&>(T0); return std::max(0.0, std::min(1.0, T.irisMargin(float(X), float(Y)) / px + 0.5)); }, id, org);
  return R;
}
// the grid flare's dots are images of the aperture: its transmission, y up, half width in mean iris radii
inline void apertureStamp(const ApertureRaster& r, double meanIrisRadius, ScatterGeom& G) {
  G.stampN = r.n; G.stamp.resize(r.a.size());
  for (int y = 0; y < r.n; ++y) for (int x = 0; x < r.n; ++x) G.stamp[size_t(r.n - 1 - y) * r.n + x] = std::norm(r.a[size_t(y) * r.n + x]);
  G.stampHalf = r.half / std::max(1e-9, meanIrisRadius);
}

// ---------------------------------------------------------------------------- the far field
// The pupil for light from direction (tx, ty), over the plane of the front vertex: iris, rims and blemishes.
struct Pupil {
  ApertureRaster R; double cx = 0, cy = 0;       // raster centre, mm
  double J[4] = {1, 0, 0, 1};                    // d(sensor x, y mm, y down the frame) / d(tx, ty)
  double rimLoss = 0;                            // the share of the iris's light the rims take
  bool ok = false;
};
// grid of direct rays -> rim margin and iris position, bilinear
inline Pupil buildPupil(Tracer T, float tx, float ty, const ApertureSettings& A, bool rims, int n, int threads, double halfMin = 0) {
  Pupil P;
  T.aimMode = 1; T.aimTX = tx; T.aimTY = ty; T.init();
  const int li = T.nL / 2;
  P.cx = 0.5 * (T.pbox[0] + T.pbox[2]); P.cy = 0.5 * (T.pbox[1] + T.pbox[3]);
  const double ext = 0.5 * std::max(T.pbox[2] - T.pbox[0], T.pbox[3] - T.pbox[1]);
  if (!(ext > 0)) return P;
  P.R.n = n; P.R.half = std::max(halfMin, 1.15 * ext);
  // the centroid's Jacobian
  auto centre = [&](float ax, float ay, double c[2]) {
    Tracer B = T; double sx = 0, sy = 0; int k = 0; float o[10];
    for (int j = 0; j < 9; ++j) for (int i = 0; i < 9; ++i) {
      const float u = float(P.cx + 0.4 * ext * (i - 4) / 4), v = float(P.cy + 0.4 * ext * (j - 4) / 4);
      if (B.traceRay(-1, -1, li, u, v, ax, ay, 0, o)) { sx += o[0]; sy += o[1]; ++k; }
    }
    c[0] = sx / std::max(1, k); c[1] = sy / std::max(1, k); return k > 40;
  };
  const float h = 1e-3f; double px[2], mx[2], py[2], my[2];
  if (!centre(tx + h, ty, px) || !centre(tx - h, ty, mx) || !centre(tx, ty + h, py) || !centre(tx, ty - h, my)) return P;
  P.J[0] = (px[0] - mx[0]) / (2 * h); P.J[1] = (py[0] - my[0]) / (2 * h); P.J[2] = (px[1] - mx[1]) / (2 * h); P.J[3] = (py[1] - my[1]) / (2 * h);
  const int G = 97; const double gs = 2 * P.R.half / (G - 1);
  struct Node { float m, sx, sy; };
  std::vector<Node> N(size_t(G) * G);
  parallelFor(G, threads, [&](int j) {
    Tracer B = T; float o[10];
    for (int i = 0; i < G; ++i) {
      Node& q = N[size_t(j) * G + i];
      const float u = float(P.cx - P.R.half + gs * i), v = float(P.cy - P.R.half + gs * j);
      if (B.traceRay(-1, -1, li, u, v, tx, ty, 7, o)) q = {o[3], o[4], o[5]}; else q = {-1e3f, 1e3f, 1e3f};
    }
  });
  auto at = [&](double X, double Y, Node& r) {
    const double a = (X + P.R.half) / gs, b = (Y + P.R.half) / gs; const int i = std::max(0, std::min(G - 2, int(a))), j = std::max(0, std::min(G - 2, int(b))); const float u = float(a - i), v = float(b - j);
    const Node &p = N[size_t(j) * G + i], &q = N[size_t(j) * G + i + 1], &s = N[size_t(j + 1) * G + i], &t = N[size_t(j + 1) * G + i + 1];
    auto mix = [&](float A0, float B0, float C0, float D0) { return (1 - v) * ((1 - u) * A0 + u * B0) + v * ((1 - u) * C0 + u * D0); };
    r = {mix(p.m, q.m, s.m, t.m), mix(p.sx, q.sx, s.sx, t.sx), mix(p.sy, q.sy, s.sy, t.sy)};
  };
  // the linear map iris -> raster around the centre (for placing blemishes), and the iris size of a raster pixel
  Node c0, cX, cY; at(0, 0, c0); at(0.3 * ext, 0, cX); at(0, 0.3 * ext, cY);
  const double e = 0.3 * ext, m00 = (cX.sx - c0.sx) / e, m10 = (cX.sy - c0.sy) / e, m01 = (cY.sx - c0.sx) / e, m11 = (cY.sy - c0.sy) / e, det = m00 * m11 - m01 * m10;
  if (std::fabs(det) < 1e-12) return P;
  const double inv[4] = {m11 / det, -m01 / det, -m10 / det, m00 / det}, org[2] = {c0.sx, c0.sy};
  const double sPer = std::sqrt(std::fabs(det));
  std::vector<double> iris(64, 0), kept(64, 0);
  drawAperture(P.R, A, T.sSA[T.stopIdx], 550e-6, threads, [&](double X, double Y, double& x, double& y) { Node r; at(X, Y, r); x = r.sx; y = r.sy; },
               [&](double X, double Y, double px_) {
                 Node r; at(X, Y, r);
                 double c = std::max(0.0, std::min(1.0, T.irisMargin(r.sx, r.sy) / (px_ * sPer) + 0.5));
                 if (rims && c > 0) c *= std::max(0.0, std::min(1.0, r.m / px_ + 0.5));
                 return c;
               }, inv, org);
  // how much the rims take (coarse)
  double a = 0, b = 0;
  for (int j = 0; j < 128; ++j) for (int i = 0; i < 128; ++i) { Node r; at((i + 0.5) / 64.0 * P.R.half - P.R.half, (j + 0.5) / 64.0 * P.R.half - P.R.half, r); if (T.irisMargin(r.sx, r.sy) >= 0) { a += 1; if (r.m >= 0) b += 1; } }
  P.rimLoss = a > 0 ? 1 - b / a : 0;
  P.ok = true;
  return P;
}

// |FFT|^2 of a pupil as the fraction of its light per table cell, with a summed-area table. A table cell is bin x bin FFT
// cells (summed on the GPU: the kernel only needs a pixel's worth); zero frequency is the centre of FFT cell n/2, so table
// coordinate org = (n / 2 + 0.5) / bin.
struct FarField {
  int n = 0, bin = 1; double dq = 1, org = 0, iJ[4] = {1, 0, 0, 1}, detI = 1, J[4] = {1, 0, 0, 1}, half = 1; std::vector<double> sat;
  bool ready() const { return n > 0; }
  // the fraction of the light landing on a pixel (px mm) at offset (X, Y mm, y up) at wavelength lam (mm); 0 past the table
  double at(double X, double Y, double pxmm, double lam, double size = 1.0) const {
    const double k = 1.0 / (lam * size * dq), u = (iJ[0] * X + iJ[1] * -Y) * k, v = (iJ[2] * X + iJ[3] * -Y) * k;
    const double hx = std::max(0.5, 0.5 * pxmm * (std::fabs(iJ[0]) + std::fabs(iJ[1])) * k), hy = std::max(0.5, 0.5 * pxmm * (std::fabs(iJ[2]) + std::fabs(iJ[3])) * k);
    const double r = std::max(std::fabs(u) + hx, std::fabs(v) + hy) / (0.5 * n);
    if (r >= 0.98) return 0;
    const double fade = r < 0.80 ? 1.0 : (0.98 - r) / 0.18;
    const double x0 = u - hx + org, x1 = u + hx + org, y0 = v - hy + org, y1 = v + hy + org;
    auto S = [&](double x, double y) {           // integral up to (x, y), bilinear in the table
      const int i = std::max(0, std::min(n - 1, int(x))), j = std::max(0, std::min(n - 1, int(y))); const double a = x - i, b = y - j; const size_t w = n + 1;
      const double *p = &sat[size_t(j) * w + i], *q = p + w;
      return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * q[0] + a * q[1]);
    };
    const double box = (S(x1, y1) - S(x0, y1) - S(x1, y0) + S(x0, y0)) / ((x1 - x0) * (y1 - y0));
    return fade * box * detI * pxmm * pxmm * k * k;
  }
};
// the FFT cells a pixel spans at the longest wavelength and largest size (its narrow way): how far the table can be binned
// (J: the pupil's d(sensor mm)/d(direction); half: the pupil raster's half width, mm; n: the FFT size)
inline int farFieldBin(const double J[4], double half, int n, double pxmm, double lamMaxMm, double size) {
  const double a = J[0], b = J[1], c = J[2], d = J[3], t = a * a + b * b + c * c + d * d, dt = a * d - b * c;
  const double smax = std::sqrt(0.5 * (t + std::sqrt(std::max(0.0, t * t - 4 * dt * dt))));   // the Jacobian's larger singular value
  const double cells = pxmm / (smax * lamMaxMm * std::max(0.05, size) / (2 * half));
  int bin = 1;
  while (bin * 2 <= cells / 8 && bin * 2 <= n / 512) bin *= 2;                           // a pixel at least 8 cells; the table at least 512
  return bin;
}
// power(pupil, n, bin, out): |FFT|^2 summed over bin x bin blocks, unshifted ((n / bin)^2); false = do it here
inline bool farField(const Pupil& P, FarField& F, int threads, const std::function<bool(const std::vector<cf>&, int, int, std::vector<float>&)>& power,
                     int bin = 1, const std::function<bool()>& aborted = nullptr) {
  if (!P.ok) return false;
  const int n = P.R.n;
  bin = std::max(1, bin); while (bin > 1 && (n % (2 * bin) != 0)) bin /= 2;
  const int m = n / bin;
  F.n = m; F.bin = bin; F.dq = bin / (2 * P.R.half); F.org = (n / 2 + 0.5) / bin; F.half = P.R.half;
  for (int k = 0; k < 4; ++k) F.J[k] = P.J[k];
  const double det = P.J[0] * P.J[3] - P.J[1] * P.J[2];
  if (std::fabs(det) < 1e-9) { F.n = 0; return false; }
  F.iJ[0] = P.J[3] / det; F.iJ[1] = -P.J[1] / det; F.iJ[2] = -P.J[2] / det; F.iJ[3] = P.J[0] / det; F.detI = 1 / std::fabs(det);
  std::vector<float> pw;
  if (!power || !power(P.R.a, n, bin, pw) || pw.size() != size_t(m) * m) {
    std::vector<cf> t = P.R.a;
    fft2(t, n, n, false, threads);
    if (aborted && aborted()) { F.n = 0; return false; }
    pw.assign(size_t(m) * m, 0.0f);
    parallelFor(m, threads, [&](int by) {
      float* o = &pw[size_t(by) * m];
      for (int y = by * bin; y < (by + 1) * bin; ++y) for (int x = 0; x < n; ++x) o[x / bin] += std::norm(t[size_t(y) * n + x]);
    });
  }
  if (aborted && aborted()) { F.n = 0; return false; }
  double e = 0;
  { std::vector<double> part(size_t(std::max(1, threads)), 0.0); const size_t N = P.R.a.size(), step = (N + part.size() - 1) / part.size();
    parallelFor(int(part.size()), threads, [&](int k) { double v = 0; for (size_t i = k * step; i < std::min(N, (k + 1) * step); ++i) v += std::norm(P.R.a[i]); part[k] = v; });
    for (double v : part) e += v; }
  if (!(e > 0)) { F.n = 0; return false; }
  const double s = 1.0 / (double(n) * n * e);
  // the summed-area table, shifted so zero frequency sits mid-table (n / 2 is a whole number of blocks): rows, then columns
  const size_t w = size_t(m) + 1;
  F.sat.assign(w * (m + 1), 0.0);
  parallelFor(m, threads, [&](int y) {
    double row = 0; const int Y = (y + m / 2) % m; double* o = &F.sat[size_t(y + 1) * w + 1];
    for (int x = 0; x < m; ++x) { row += pw[size_t(Y) * m + (x + m / 2) % m] * s; o[x] = row; }
  });
  const int cb = 64;
  parallelFor((m + cb - 1) / cb, threads, [&](int b) {
    const int x0 = 1 + b * cb, x1 = std::min(m + 1, x0 + cb);
    for (int y = 2; y <= m; ++y) { double* o = &F.sat[size_t(y) * w]; const double* q = o - w; for (int x = x0; x < x1; ++x) o[x] += q[x]; }
  });
  return true;
}

// The starburst: the pupil's |FFT|^2, a scaled copy per wavelength (Hullin et al. 2011, sec. 3.3), each pixel the pattern's
// integral over it. size (Hullin's w0) and gain (I0): 1 = physical. Its reach is the FFT's: n / 2 cycles over the pupil.
inline void addStarburst(Kernel& K, const ScatterGeom& G, const FarField& F, double gain, double size, int threads) {
  double wsum = 0;
  for (int l = 0; l < G.nL; ++l) wsum += G.eDir[l] * G.cmf[l * 3 + 1];
  if (!(wsum > 0) || !F.ready()) return;
  const double px = 1.0 / G.ppmm;
  parallelFor(K.h, threads, [&](int y) {
    for (int x = 0; x < K.w; ++x) {
      const double X = (x - K.cx) * px, Y = (y - K.cy) * px, rp = std::hypot(X, Y) * G.ppmm;
      if (rp < 1.5) continue;
      const double core = rp < 3.0 ? (rp - 1.5) / 1.5 : 1.0;        // the core is the light's own image: the plate has it
      double out[3] = {0, 0, 0};
      for (int l = G.nL - 1; l >= 0; --l) {                         // the reddest reaches furthest
        const double a = F.at(X, Y, px, G.lam[l] * 1e-6, size);
        if (a == 0) break;
        for (int c = 0; c < 3; ++c) out[c] += a * G.eDir[l] * G.cmf[l * 3 + c];
      }
      float* o = &K.a[(size_t(y) * K.w + x) * 3];
      for (int c = 0; c < 3; ++c) o[c] += float(std::max(0.0, out[c] * core * gain / wsum));
    }
  });
}
}  // namespace glc
