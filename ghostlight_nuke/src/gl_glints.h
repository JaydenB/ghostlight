// Small marks seen far out of focus: a cut in a matte box wall, a scratch on the front glass. No Nuke dependency.
//
// One mark is a handful of short grooves (or pits) a few tens of microns apart. Lit by the light it sends each colour into its own
// pattern of directions, |sum a_j exp(2 pi i D.r_j / lambda)|^2, with D how far the ray turned from the mirror (a wall) or
// straight-through (glass) direction, measured along the surface. The lens sees the mark far out of focus, so what lands on the
// sensor is the opening of the iris, as seen from the mark, with that pattern drawn inside it:
//   * a disc that stays where it is as the light moves (the mark doesn't move), squeezed by an anamorphic lens like its bokeh;
//   * rainbow cells inside it, sliding through as the light moves: the pattern is fixed to the light's direction;
//   * near the light's mirror image the cells are large and white, further off smaller and coloured, drawn out toward it.
// A wall evenly covered in marks gives the smooth white glow gl_walls.h traces; a few hundred of them give what lenses show.
//
// The discs' shapes come from real rays through the loaded lens (kept while lens, iris and marks stay: a moving light only redraws
// the patterns). Nothing is drawn at random per frame, so a pan has no crawl.
#pragma once
#include "gl_loops.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>

namespace glt {

constexpr int kMaxGrooves = 10;
struct Mark {
  double P[3], n[3], t1[3], t2[3];              // where it is, its surface: normal (toward the light's side), two tangents
  int m = 1; float x[kMaxGrooves], y[kMaxGrooves], a[kMaxGrooves];   // the grooves, um; their amplitudes (their squares sum to 1)
  float th = 0, len = 0, wid = 3, bend = 0;     // a groove: its direction (rad, from t1), length and width, um (len 0: a pit); how bent it is
  float depth = 0.5f;                           // um
  float share = 1;                              // the mark's own strength
  float off = 0;                                // a groove's stripe: how far (rad) the wall's own tilt there moves it off the mirror's place
  float soft = 0;                               // the disc's edge, mm at the iris (0: a pixel sharp)
  float haze = 0.35f;                           // the part of its light from grain too fine to show cells: an even, white disc
};
// one mark's disc: a grid over the directions that reach the sensor from it, where each lands (mm on the sensor), what the glass
// lets through, and how far inside the iris and the rims it passes (mm there; < 0 outside)
struct Disc { int K = 0; double u0 = 0, v0 = 0, h = 0, hv = 0; std::vector<float> X, Y, w, in; };
struct Hit { double X, Y, w, in; };

inline void norm3(double* v) { const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); if (l > 0) for (int i = 0; i < 3; ++i) v[i] /= l; }
inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// a ray from in front of the front glass to the sensor, NOT stopped at the iris or the rims (up to `slack` mm past them): how far
// inside it was comes back in Hit::in, so a disc's edge can be drawn between two rays. false: lost
inline bool through(glc::Tracer& T, const gll::Model& M, double lam, double fl, const double p0[3], const double d0[3], double slack, Hit& o) {
  const int l0 = std::min(int(fl), T.nL - 2); const double la = fl - l0;
  auto index = [&](int k) { return k < 0 ? 1.0 : (1 - la) * T.sN[k * glc::ML + l0] + la * T.sN[k * glc::ML + l0 + 1]; };
  double p[3] = {p0[0], p0[1], p0[2]}, d[3] = {d0[0], d0[1], d0[2]}; o.w = 1; o.in = 1e9;
  for (int k = 0; k < T.nS; ++k) {
    if (d[2] <= 1e-6) return false;
    float pf[3] = {float(p[0]), float(p[1]), float(p[2])}, df[3] = {float(d[0]), float(d[1]), float(d[2])}, h[3], n[3];
    if (T.isect(k, pf, df, h, n) == 0) return false;
    if ((h[0] - p[0]) * d[0] + (h[1] - p[1]) * d[1] + (h[2] - p[2]) * d[2] < -0.05) return false;
    const double in = k == T.stopIdx ? double(T.irisMargin(h[0], h[1])) : M.clear[k] - std::hypot(double(h[0]), double(h[1]));
    if (!(in > -slack)) return false;
    o.in = std::min(o.in, in);
    const double n1 = index(k - 1), n2 = index(k), ci = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]), e = n1 / n2, kk = 1 - e * e * (1 - ci * ci);
    if (kk < 0) return false;
    const double f = ci >= 0 ? e * ci - std::sqrt(kk) : e * ci + std::sqrt(kk);
    o.w *= 1 - T.surfaceR(k, float(std::fabs(ci)), float(n1), float(n2), float(lam));
    for (int i = 0; i < 3; ++i) { d[i] = e * d[i] + f * n[i]; p[i] = h[i]; }
    norm3(d);
  }
  if (d[2] <= 1e-6) return false;
  const double tx = (T.sensorDzX - p[2]) / d[2], ty = (T.sensorDz - p[2]) / d[2]; if (!(tx > 0 && ty > 0)) return false;
  o.X = p[0] + tx * d[0]; o.Y = p[1] + ty * d[1]; return true;
}

// the disc of a mark at P: first a coarse look over the directions (u, v = dx/dz, dy/dz) in the box u0 +- hu, v0 +- hv with the
// iris open, then the grid itself. T: the lens at its f-stop; Tw: wide open. false: none of its light reaches the frame
inline bool disc(glc::Tracer& Tw, glc::Tracer& T, const gll::Model& M, double lam, double fl, const double P[3], double u0, double v0, double hu, double hv, int K, int W, int H,
                 const std::function<bool(const double*)>& blocked, Disc& D) {
  double lo[2] = {1e9, 1e9}, hi[2] = {-1e9, -1e9}; int got = 0; Hit h;
  auto cast = [&](glc::Tracer& X, double u, double v, double slack) { double d[3] = {u, v, 1}; norm3(d); return !(blocked && blocked(d)) && through(X, M, lam, fl, P, d, slack, h); };
  for (int pass = 0, fine = 0, moved = 0; pass < 2; ++pass) {             // where any light gets through, then a closer look at the iris itself
    const int n = pass ? 20 : fine ? (std::max(hu, hv) > 0.7 ? 111 : 61) : 26; const double cu = pass ? 0.5 * (lo[0] + hi[0]) : u0, cv = pass ? 0.5 * (lo[1] + hi[1]) : v0;
    const double gu = pass ? 0.5 * (hi[0] - lo[0]) + 2 * hu / (fine ? 60 : 25) : hu, gv = pass ? 0.5 * (hi[1] - lo[1]) + 2 * hv / (fine ? 60 : 25) : hv;
    lo[0] = lo[1] = 1e9; hi[0] = hi[1] = -1e9; got = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
      const double u = cu + gu * (2.0 * i / (n - 1) - 1), v = cv + gv * (2.0 * j / (n - 1) - 1);
      if (!cast(pass ? T : Tw, u, v, 0.0)) continue;
      ++got; lo[0] = std::min(lo[0], u); hi[0] = std::max(hi[0], u); lo[1] = std::min(lo[1], v); hi[1] = std::max(hi[1], v);
    }
    if (!got && !pass && !fine) { fine = 1; --pass; continue; }      // (seen from the glass itself the opening is small among all the directions there are)
    if (!got) return false;
    const double eu = 0.6 * 2 * gu / (n - 1), ev = 0.6 * 2 * gv / (n - 1);
    if (!pass && moved < 3 && (lo[0] < cu - gu + eu || hi[0] > cu + gu - eu || lo[1] < cv - gv + ev || hi[1] > cv + gv - ev)) {     // it runs out of the box: look again round what was found
      ++moved; u0 = 0.5 * (lo[0] + hi[0]); v0 = 0.5 * (lo[1] + hi[1]); --pass; continue;
    }
    if (pass) { const double a = 2.2 * gu / (n - 1), b = 2.2 * gv / (n - 1); lo[0] -= a; hi[0] += a; lo[1] -= b; hi[1] += b; }
  }
  D.K = K; D.u0 = lo[0]; D.v0 = lo[1]; D.h = (hi[0] - lo[0]) / (K - 1); D.hv = (hi[1] - lo[1]) / (K - 1);
  D.X.assign(size_t(K) * K, 0); D.Y = D.w = D.X; D.in.assign(size_t(K) * K, -1e9f); bool seen = false;
  for (int j = 0; j < K; ++j) for (int i = 0; i < K; ++i) {
    if (!cast(T, D.u0 + i * D.h, D.v0 + j * D.hv, 4.0)) continue;
    const size_t q = size_t(j) * K + i; D.X[q] = T.toPxX(float(h.X)); D.Y[q] = T.toPxY(float(h.Y)); D.w[q] = float(h.w); D.in[q] = float(h.in);
    seen = seen || (h.in > 0 && D.X[q] > -2 && D.Y[q] > -2 && D.X[q] < W + 2 && D.Y[q] < H + 2);
  }
  return seen;
}

inline float cosTurns(float x) {                                // cos(2 pi x), to 1e-3: there are a few hundred million of them
  x -= std::floor(x + 0.5f); const float a = 0.25f - std::fabs(x), b = a * 6.2831853f, b2 = b * b; return b * (1 - b2 * (0.16666667f - b2 * (0.0083333f - b2 * 0.000198f)));
}

// the colours a mark sends: how strong at each wavelength for a ray turned by (d1, d2) along the surface. Neighbouring wavelengths
// and the light's own size blur the finest rings away, as they do for a real one. Averages to 1 over directions (an even spread)
struct Pattern {
  int np = 0; float rx[45], ry[45], r2[45], aa[45]; float s2 = 0;
  explicit Pattern(const Mark& m) {
    for (int i = 0; i < m.m; ++i) { s2 += m.a[i] * m.a[i]; for (int j = 0; j < i; ++j) { rx[np] = m.x[i] - m.x[j]; ry[np] = m.y[i] - m.y[j]; r2[np] = rx[np] * rx[np] + ry[np] * ry[np]; aa[np] = 2 * m.a[i] * m.a[j]; ++np; } }
  }
  float at(float d1, float d2, float lamUm, float bandUm, float sun) const {
    const float k = 1 / lamUm, c1 = 1.2337f * sun * sun * k * k, c2 = 1.6449f * bandUm * bandUm * k * k * k * k; float s = s2;
    for (int i = 0; i < np; ++i) { const float g = d1 * rx[i] + d2 * ry[i], q = c1 * r2[i] + c2 * g * g; if (q < 9) s += aa[i] * std::exp(-q) * cosTurns(g * k); }
    return std::max(0.0f, s);
  }
};

// a groove's light is one stripe across itself, through the mirror direction: how much of it goes d1, d2 off that, per radian along the
// groove. sun: the light's full width, rad
inline double stripe(const Mark& m, double d1, double d2, double lamUm, double sun) {
  const double ct = std::cos(m.th), st = std::sin(m.th), along = d1 * ct + d2 * st - m.off, across = -d1 * st + d2 * ct;
  const double s = std::hypot(lamUm / (M_PI * m.len), 0.25 * sun), z = (along - m.bend * across * across) / s; return std::fabs(z) > 6 ? 0.0 : std::exp(-0.5 * z * z) / (2.5066283 * s);
}
// ... and how wide (rad) a smooth surface's light is spread along that groove: stripe x this keeps the light's amount.
// flux(o, nm): the smooth surface's; thru: glass (light goes on through) or a wall
template <class Flux> inline double alongWidth(const Mark& m, const double dIn[3], const Flux& flux, double lamNm, bool thru) {
  static const double A[] = {-0.9, -0.6, -0.4, -0.25, -0.15, -0.09, -0.05, -0.025, -0.01, 0, 0.01, 0.025, 0.05, 0.09, 0.15, 0.25, 0.4, 0.6, 0.9}; constexpr int N = 19;
  const double i1 = dot3(dIn, m.t1), i2 = dot3(dIn, m.t2), in = dot3(dIn, m.n), ct = std::cos(m.th), st = std::sin(m.th); double f[N], s = 0;
  for (int i = 0; i < N; ++i) { const double a = i1 + A[i] * ct, b = i2 + A[i] * st, c2 = 1 - a * a - b * b; f[i] = 0; if (c2 <= 0) continue;
    const double c = (thru ? 1 : -1) * (in > 0 ? 1 : -1) * std::sqrt(c2); const double o[3] = {a * m.t1[0] + b * m.t2[0] + c * m.n[0], a * m.t1[1] + b * m.t2[1] + c * m.n[1], a * m.t1[2] + b * m.t2[2] + c * m.n[2]}; f[i] = std::max(0.0, flux(o, lamNm)); }
  for (int i = 1; i < N; ++i) s += 0.5 * (f[i] + f[i - 1]) * (A[i] - A[i - 1]);
  return f[N / 2] > 0 ? s / f[N / 2] : 0.0;
}

// one mark's disc into rgb (W x H, 3 floats). flux(o, lam): the light it sends into direction o, per steradian, at that wavelength
// (mm^2 of the light's own beam); colour(l): the frame's colour for wavelength l of lam[nl]
template <class Flux> inline void draw(const Mark& m, const Disc& D, const double dIn[3], const Flux& flux, const float* lam, const float* cmf, int nl, double sun, bool thru, int W, int H, std::vector<float>& rgb) {
  const int K = D.K; const Pattern pat(m); std::vector<float> c(size_t(K) * K * 3, 0.0f); const float band = nl > 1 ? (lam[nl - 1] - lam[0]) / (nl - 1) * 1e-3f : 0.02f;
  const double i1 = dot3(dIn, m.t1), i2 = dot3(dIn, m.t2), wide = m.len > 0 ? alongWidth(m, dIn, flux, 550.0, thru) : 0.0;
  auto ok = [&](int i, int j) { return i >= 0 && j >= 0 && i < K && j < K && D.in[size_t(j) * K + i] > -1e8f; };
  float peak = 0;
  for (int j = 0; j < K; ++j) for (int i = 0; i < K; ++i) {
    if (!ok(i, j)) continue;
    const size_t q = size_t(j) * K + i; const int il = ok(i - 1, j) ? i - 1 : i, ir = ok(i + 1, j) ? i + 1 : i, jl = ok(i, j - 1) ? j - 1 : j, jr = ok(i, j + 1) ? j + 1 : j;
    if (il == ir || jl == jr) continue;
    const double a = (D.X[size_t(j) * K + ir] - D.X[size_t(j) * K + il]) / ((ir - il) * D.h), b = (D.Y[size_t(j) * K + ir] - D.Y[size_t(j) * K + il]) / ((ir - il) * D.h);
    const double e = (D.X[size_t(jr) * K + i] - D.X[size_t(jl) * K + i]) / ((jr - jl) * D.hv), f = (D.Y[size_t(jr) * K + i] - D.Y[size_t(jl) * K + i]) / ((jr - jl) * D.hv);
    const double J = std::fabs(a * f - b * e), floor = 0.12 * std::hypot(a, b) * std::hypot(e, f); if (!(J > 0 || floor > 0)) continue;
    double o[3] = {D.u0 + i * D.h, D.v0 + j * D.hv, 1}; norm3(o);
    const double dens = o[2] * o[2] * o[2] / std::max(J, floor) * D.w[q] * m.share;       // sr a pixel
    const float d1 = float(dot3(o, m.t1) - i1), d2 = float(dot3(o, m.t2) - i2);
    for (int l = 0; l < nl; ++l) {
      const float L = lam[l] * 1e-3f; double w = flux(o, double(lam[l])); if (w <= 0) continue;
      const double even = m.haze * w * dens;
      if (m.len > 0) w *= wide * stripe(m, d1, d2, L, sun);
      const float v = float(even + (w > 0 ? (1 - m.haze) * w * dens * pat.at(d1, d2, L, band, float(sun)) : 0.0));
      for (int ch = 0; ch < 3; ++ch) c[q * 3 + ch] += v * cmf[l * 3 + ch];
    }
    peak = std::max(peak, c[q * 3 + 1]);
  }
  if (!(peak > 0)) return;
  auto tri = [&](size_t A, size_t B, size_t C) {
    if (std::max({D.in[A], D.in[B], D.in[C]}) < -0.5f * m.soft) return;
    const float x0 = D.X[A], y0 = D.Y[A], x1 = D.X[B], y1 = D.Y[B], x2 = D.X[C], y2 = D.Y[C], ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); if (std::fabs(ar) < 1e-9f) return;
    const int X0 = std::max(0, int(std::ceil(std::min({x0, x1, x2}) - 0.5f))), X1 = std::min(W - 1, int(std::floor(std::max({x0, x1, x2}) - 0.5f)));
    const int Y0 = std::max(0, int(std::ceil(std::min({y0, y1, y2}) - 0.5f))), Y1 = std::min(H - 1, int(std::floor(std::max({y0, y1, y2}) - 0.5f)));
    const float gx = ((D.in[B] - D.in[A]) * (y2 - y0) - (D.in[C] - D.in[A]) * (y1 - y0)) / ar, gy = ((D.in[C] - D.in[A]) * (x1 - x0) - (D.in[B] - D.in[A]) * (x2 - x0)) / ar, g = std::max(1e-6f, std::hypot(gx, gy));
    for (int y = Y0; y <= Y1; ++y) for (int x = X0; x <= X1; ++x) {
      const float px = x + 0.5f - x0, py = y + 0.5f - y0, s = (px * (y2 - y0) - (x2 - x0) * py) / ar, t = ((x1 - x0) * py - px * (y1 - y0)) / ar, r = 1 - s - t;
      if (s < 0 || t < 0 || r <= 0) continue;
      const float cov = std::min(1.0f, std::max(0.0f, (r * D.in[A] + s * D.in[B] + t * D.in[C]) / std::max(g, m.soft) + 0.5f)); if (cov <= 0) continue;
      float* oo = &rgb[(size_t(y) * W + x) * 3]; for (int ch = 0; ch < 3; ++ch) oo[ch] += cov * (r * c[A * 3 + ch] + s * c[B * 3 + ch] + t * c[C * 3 + ch]);
    }
  };
  for (int j = 0; j + 1 < K; ++j) for (int i = 0; i + 1 < K; ++i) {
    const size_t A = size_t(j) * K + i, B = A + 1, C = A + K, E = C + 1; const bool a = ok(i, j), b = ok(i + 1, j), cc = ok(i, j + 1), e = ok(i + 1, j + 1);
    if (a && b && e) tri(A, B, E); if (a && e && cc) tri(A, E, C);
  }
}

template <class F> inline void each(int n, int threads, const F& f) {     // jobs handed out one by one
  std::atomic<int> next{0}; std::vector<std::thread> p; for (int t = 0; t < threads; ++t) p.emplace_back([&, t]() { for (int i; (i = next.fetch_add(1)) < n;) f(i, t); });
  for (auto& t : p) t.join();
}

// a fixed set of grooves for one mark. rough 0: a clean cut or two (broad stripes), 1: many small ones (fine cells)
inline void grooves(Mark& m, gll::Rng& r, double rough, double spread, bool lines) {
  m.m = std::max(2, std::min(kMaxGrooves, int(2.5 + rough * 6 + 2 * r.u()))); double s = 0;
  for (int i = 0; i < m.m; ++i) {
    const double q = lines ? 0.25 : 1.0, a = spread * r.g(), b = q * spread * r.g();          // lines: side by side across themselves
    m.x[i] = float(lines ? -a * std::sin(m.th) + b * std::cos(m.th) : a); m.y[i] = float(lines ? a * std::cos(m.th) + b * std::sin(m.th) : b);
    m.a[i] = float(0.35 + r.u()); s += m.a[i] * m.a[i];
  }
  for (int i = 0; i < m.m; ++i) m.a[i] /= float(std::sqrt(s));
}

}  // namespace glt
