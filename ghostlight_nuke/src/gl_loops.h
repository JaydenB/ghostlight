// Metal loops: light that meets the lens's own barrel metal on its way through -- the bores between the elements and the
// ring in front of them -- and still reaches the sensor. No Nuke dependency (GhostLight.cpp's Body flare tab is the node).
//
// The light that misses the glass's clear aperture hits metal. Black metal met at a grazing angle still reflects, and a
// round wall throws what it reflects into a loop with the light on its edge. This traces it from the front ring to the
// sensor, surface by surface, through GhostLight's own tracer (the same lens, focus, iris, coatings, hood and units):
//   * the barrel, from the lens data alone (2026-12-21: shaped by the light of the lens's own picture, sight() below): between
//     the elements, a straight or tapered bore from each element's edge (kSeat outside its clear aperture) to the next one's
//     (behind a diverging front it is turned in steps), a bore around the iris, and a bezel in front of
//     the first element (nine narrow facets, each a loop of its own), as deep as the picture leaves room for, on a wide lens
//     a funnel. INFERRED: a lens's real metal is not in its patent. The elements' ground rims are taken as
//     perfectly blackened (they return nothing);
//   * each bounce: the part of the metal that is smooth at this angle and wavelength mirrors, exp(-(4 pi sigma cos i /
//     lambda)^2) of the light: the sharp LOOPS, split into rainbows by the tool marks (a blazed saw-tooth grating around
//     the axis); the rest scatters into a rough lobe: the soft GLOW. They are kept apart, as two images that add up.
//     Streaks along the axis (the drawing of a tube, hand polishing) are slopes fixed on the metal; they break the loops up;
//   * light that turns back toward the front is dropped, and so is a ray that met no metal (that is the picture itself).
// And the BEVEL RING: the first element's edge is ground to a narrow bevel (about 45 degrees, 0.6 mm wide). Light that enters there
// goes through a ring-shaped prism: bent by nearly one angle all round, it lands as a large ring that stays centred on the light,
// red inside (glass bends red least). How wide and soft the ring is, is the grind's: the bevel's fine share keeps the light
// together (the ring), its rough share scatters it (more soft glow). Marks on it spread or break the ring (a transmission
// grating, its orders by the marks' own profile). Fitted on a Helios 44-2:
// 44 degrees, 0.6 mm. The two parts are traced apart: the bevel's light as
// if the barrel were black and open in front, the metal's as if the front glass were polished to its edge.
// And the LIP RING: a turned mount lip just in front of one element cuts into the beam. A pixel sees
// the lit lip only through the part of its pupil the lip cuts off, so the flare lives outside the circle where that vignetting
// starts: centred on the lens, larger when stopped down, filling in as the iris opens, its edge pulled toward the light. The lip's
// lathe marks (25 um apart) split it into radial rainbow fibres. Fitted on the Vivitar Series 1
// 28-90: the lip at 0.83 of the clear aperture of the glass after the widest air gap in front of the iris. INFERRED: where the lip is on other lenses; ASSUMED: its finish.
// Units are GhostLight's, relative to the direct beam on axis (gl_frame.h). The light's disc is sampled, not blurred in.
#pragma once
#include "bf_core.h"
#include <cstdlib>

namespace gll {

enum Metal { kBezel = 0, kBores = 1, kBoth = 2 };            // the ring in front of the glass, the bores between the elements, or both

enum Bevel { kGround = 0, kAcross = 1 };                        // plain ground; with fine scratches running across it

struct Settings {
  bool loops = true, bevel = false, lip = false;   // which to trace (they add up)
  float lipFrac = 0.83f;                     // the lip's opening, a fraction of the clear aperture of the glass behind it
  int bevelMarks = kGround; float bevelDeg = 44.0f, bevelMm = 0.6f;   // the bevel's angle (from the plane square to the axis) and width
  bf::Settings b;                            // the light, lens, iris, coatings, hood, format and IR cut (its body is unused)
  int metal = kBezel;
  float satinUm = 0.4f;                      // the metal's micro-roughness, rms um: how light divides into loops and glow
  float markDepthUm = 1.8f;                  // tool marks, peak to valley, um (0 = none)
  float markPitchUm = 150.0f;                // ... their spacing
  float streakDeg = 1.5f;                    // streaks along the axis: rms slope, degrees (0 = none)
  int seed = 0;
  float focusMm = 0.0f;                      // where the lens is focused, mm (0: infinity), as GhostLight's
  float raysM = 2.0f;                        // rays into the front of the barrel, millions (each at three wavelengths)
  // the metal's finish beyond the knobs above: the loops' values here; render() sets the lip's own (lipFinish)
  int markOrders = 8; float markNose = 2.5f; // grating orders traced either side, and how fast they fade (exp(-(m / nose)^2))
  float lobeDeg = 6.0f, lobeTDeg = 6.0f;     // the rough share's spread: up the wall's profile, and round it (along the marks)
  float roughDeg = 0.04f, roughTDeg = 0.04f; // ... and the smooth share's
  float streakMinMm = 0.5f, streakMaxMm = 3.0f;   // the streaks' lengths
  float stripes = 0.0f;                      // the paint's reflectance streaking along the axis: contrast (0 = none), lengths as the streaks
  float jitter = 0.0f;                       // the marks' pitch wandering along the axis, rms fraction
  float chatter = 0.0f; int chatterN = 0;    // the marks' depth beating round the wall: amplitude, beats a turn
  float smoothPx = 1.3f;                     // sampling noise, Gaussian sigma in pixels: the loops; the glow takes kGlowSmooth as much
  // the soft white as glints (2026-12-17: the soft white is many tiny rainbows, each
  // pointing at the light): the rough share comes from facets, each a few grooves wide, with its own fixed tilt and its own
  // groove spacing; each mirrors the light to one spot and its grooves spread that spot into a short spectrum. Off: every
  // ray of the rough share takes its own random tilt and no grooves (a smooth white glow).
  // On, both are traced -- each rough hit, at random, one way or the other at twice the weight -- so that the node can dissolve
  // from one to the other without a new render (the user: "maybe even a dissolve between the two types of glows"):
  // Result::glow stays the smooth soft white, Result::marks is tool marks less smooth.
  bool glints = false;
  float glintDisp = 0.15f;                   // the share of a facet's tilt that goes with the wavelength (1: all of it, diffractive;
                                             // less: shorter rainbows round a white glint; 0.15 by eye, 2026-12-17)
  float glintSmoothPx = 0.5f;                // the glints' own Gaussian sigma, pixels (0: smoothPx)
  float facetUm = 30.0f;                     // a facet's size along the marks (round the wall), um. 200 (about a lamp's coherence width)
                                             // gave a few hundred big streaks; 30 gives thousands of fine flecks (2026-12-17)
  float facetAcrossUm = 30.0f;               // ... and across them (up the wall's profile)
  float facetJitter = 0.15f;                 // the groove spacing's spread from facet to facet, rms fraction
  bool glintMarks = false;                   // the grooves split the glints too, into orders (off: rows of dots)
  float glintBand = 0.0f;                    // the share of the spectrum one facet lights (rms; 0: all of it -- 0.15 made every glint one
                                             // saturated colour)
  float grindFacetUm = 30.0f;                // the ground bevel's facets (its soft white as tool marks), um
};
struct Result {
  int W = 0, H = 0;
  std::vector<float> loops, glow;            // H x W x 3 each, row 0 = Nuke y 0: the sharp part (the loops, or the bevel's ring; both
                                             // when both are traced) and the soft white (what rough metal and ground glass scatter)
  std::vector<float> marks;                  // (Settings::glints) the soft white as tool marks less the smooth one: glow + m x marks
                                             // dissolves from smooth (m 0) to tool marks (m 1); empty when glints is off
  double loopShare = 0, glowShare = 0;       // of the direct beam on axis
  double seconds = 0;
};

constexpr double kSeat = 0.3;                // the metal starts this far outside the clear aperture, mm
constexpr double kGlowSmooth = 3.0;
constexpr int kMaxOrder = 16;

struct Cone {
  double z0, r0, z1, r1, spec; int seed; std::vector<float> st; double hv = 0;   // st: the streaks' slope round the wall
  std::vector<float> rf; double hr = 0;      // the paint's reflectance round the wall (empty: 1)
  std::vector<double> jk, jp; double chat = 0;   // the marks' pitch wander along the axis (waves), their depth beat's phase
};
struct Rng {
  uint64_t s;
  double u() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return double((z ^ (z >> 31)) >> 11) / 9007199254740992.0; }
  double g() { const double a = u(), b = u(); return std::sqrt(-2 * std::log(1 - a)) * std::cos(2 * M_PI * b); }
};

// a sum of waves round the wall, lmin - lmax mm long (the loops: 0.5 - 3): streaks along the axis
inline void streaks(Cone& c, double deg, int seed, double lmin = 0.5, double lmax = 3.0) {
  const double rm = 0.5 * (c.r0 + c.r1), len = 2 * M_PI * rm; const int nv = std::max(64, int(len / std::min(0.04, lmin / 4))), nw = 72;
  c.st.assign(nv, 0.0f); c.hv = len / nv;
  Rng q{uint64_t(7919 * (c.seed + 1) + 104729 * (seed + 1))};
  const double sg = std::tan(std::min(20.0, deg) * M_PI / 180) * std::sqrt(2.0 / nw);
  for (int w = 0; w < nw; ++w) {
    const double l = lmin * std::pow(lmax / lmin, q.u()), ph = 2 * M_PI * q.u(); const int m = std::max(1, int(std::lround(len / l)));
    for (int i = 0; i < nv; ++i) c.st[i] += float(sg * std::cos(2 * M_PI * double(m) * i / nv + ph));
  }
}
// the paint's reflectance round the wall, streaked along the axis: 1 + contrast x a unit-rms sum of 48 waves (at least 0.03)
inline void stripes(Cone& c, double contrast, int seed, double lmin, double lmax) {
  const double len = M_PI * (c.r0 + c.r1); const int nv = std::max(64, int(len / std::min(0.04, lmin / 4))), nw = 48;
  std::vector<double> f(nv, 0.0); c.hr = len / nv;
  Rng q{uint64_t(15485863 * (c.seed + 1) + 32452843 * (seed + 1))};
  for (int w = 0; w < nw; ++w) {
    const double l = lmin * std::pow(lmax / lmin, q.u()), ph = 2 * M_PI * q.u(); const int m = std::max(1, int(std::lround(len / l)));
    for (int i = 0; i < nv; ++i) f[i] += std::cos(2 * M_PI * double(m) * i / nv + ph);
  }
  c.rf.resize(nv); for (int i = 0; i < nv; ++i) c.rf[i] = float(std::max(0.03, 1 + contrast * f[i] * std::sqrt(2.0 / nw)));
}
inline double reflAt(const Cone& c, double x, double y) {
  if (c.rf.empty()) return 1;
  const int nv = int(c.rf.size()); double b = std::atan2(y, x) / (2 * M_PI) * nv; if (b < 0) b += nv;
  const int i = std::min(nv - 1, int(b)); b -= i; return (1 - b) * c.rf[i] + b * c.rf[(i + 1) % nv];
}
inline double streakAt(const Cone& c, double x, double y) {
  if (c.st.empty()) return 0;
  const int nv = int(c.st.size()); double b = std::atan2(y, x) / (2 * M_PI) * nv; if (b < 0) b += nv;
  const int i = std::min(nv - 1, int(b)); b -= i; return (1 - b) * c.st[i] + b * c.st[(i + 1) % nv];
}

struct Model {
  std::vector<std::vector<Cone>> gap;        // gap[k]: the metal in the air before surface k; gap[nS]: behind the last one
  std::vector<double> clear;                 // how far from the axis surface k passes light, mm
  double z0 = 0, r0 = 0;                     // the plane the rays start on, and its opening
  double base = 0;                           // where the bezel ends, at the front glass
};

// surface k's height (z) at r mm from the axis, averaged round it (a cylinder's differs)
inline double edgeZ(glc::Tracer& T, int k, double r) {
  double s = 0; int n = 0;
  for (int i = 0; i < 8; ++i) {
    const double a = M_PI * (i + 0.5) / 4;
    float p[3] = {float(r * std::cos(a)), float(r * std::sin(a)), T.sZ[k] - 12.0f}, d[3] = {0, 0, 1}, h[3], nn[3];
    if (T.isect(k, p, d, h, nn) != 0) { s += h[2]; ++n; }
  }
  return n ? s / n : double(T.sZ[k]);
}

// the distance along a ray to a cone, or false
inline bool meets(const Cone& c, const double p[3], const double d[3], double& tb) {
  const double k = (c.r1 - c.r0) / (c.z1 - c.z0), c0 = c.r0 + (p[2] - c.z0) * k, c1 = d[2] * k;
  const double A = d[0] * d[0] + d[1] * d[1] - c1 * c1, B = p[0] * d[0] + p[1] * d[1] - c0 * c1, C = p[0] * p[0] + p[1] * p[1] - c0 * c0;
  double t[2]; int n = 0;
  if (std::fabs(A) < 1e-14) { if (std::fabs(B) < 1e-14) return false; t[n++] = -C / (2 * B); }
  else { double q = B * B - A * C; if (q < 0) return false; q = std::sqrt(q); t[0] = (-B - q) / A; t[1] = (-B + q) / A; if (t[0] > t[1]) std::swap(t[0], t[1]); n = 2; }
  for (int i = 0; i < n; ++i) {
    if (t[i] <= 1e-6 || t[i] >= tb) continue;
    const double z = p[2] + t[i] * d[2];
    if (z < c.z0 || z > c.z1 || c0 + t[i] * c1 < 0) continue;
    tb = t[i]; return true;
  }
  return false;
}

// What the lens's own picture leaves room for (2026-12-21): the light that makes the outer edge of the picture, wide open, as
// straight lines in the air before every surface. No metal can stand in much of it, or the picture's corners would be black.
struct Sight {
  struct Line { double p[3], d[3], len; };
  std::vector<std::vector<Line>> gap;        // gap[k][i]: ray i on its way to surface k (the last: to the sensor)
};
constexpr double kFullFrame = 21.63;         // the 35 mm frame's half-diagonal, mm: a lens is built to cover it, or what it reaches
constexpr double kEdgeBand = 0.86;           // "the edge": from here to the end of the field
constexpr double kCut = 0.36;                // how much of the edge's light a part may cut: what the Helios's own front ring does (0.35)

inline Sight sight(glc::Tracer& T) {
  const int N = T.nS, ml = glc::ML, nm = T.nL / 2; auto index = [&](int k) { return k < 0 ? 1.0 : double(T.sN[k * ml + nm]); };
  Sight V; V.gap.resize(N + 1); std::vector<Sight::Line> path(N + 1);
  // one ray at the front glass's plane (x, y), direction d0: where it lands, or -1
  auto land = [&](double x, double y, const double d0[3]) {
    double p[3] = {x, y, double(T.sZ[0])}, d[3] = {d0[0], d0[1], d0[2]}; const double back = 4 * T.sSA[0] / d[2]; for (int i = 0; i < 3; ++i) p[i] -= back * d[i];
    for (int k = 0; k < N; ++k) {
      float pf[3] = {float(p[0]), float(p[1]), float(p[2])}, df[3] = {float(d[0]), float(d[1]), float(d[2])}, h[3], n[3];
      if (T.isect(k, pf, df, h, n) == 0 || std::hypot(h[0], h[1]) > T.sSA[k]) return -1.0;
      Sight::Line& q = path[k]; q.len = 0; for (int i = 0; i < 3; ++i) { q.p[i] = p[i]; q.d[i] = d[i]; q.len += (h[i] - p[i]) * d[i]; }
      const double n1 = index(k - 1), n2 = index(k), ci = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]), e = n1 / n2, kk = 1 - e * e * (1 - ci * ci); if (kk < 0) return -1.0;
      const double f = ci >= 0 ? e * ci - std::sqrt(kk) : e * ci + std::sqrt(kk); double l = 0;
      for (int i = 0; i < 3; ++i) { d[i] = e * d[i] + f * n[i]; l += d[i] * d[i]; p[i] = h[i]; } l = 1 / std::sqrt(l); for (double& v : d) v *= l;
      if (d[2] < 1e-3) return -1.0;
    }
    const double tx = (T.sensorDzX - p[2]) / d[2], ty = (T.sensorDz - p[2]) / d[2];
    Sight::Line& q = path[N]; for (int i = 0; i < 3; ++i) { q.p[i] = p[i]; q.d[i] = d[i]; } q.len = std::min(tx, ty);
    return std::hypot(p[0] + tx * d[0], p[1] + ty * d[1]);
  };
  for (int az = 0; az < 2; ++az) {                               // across and up (a cylinder's differ)
    // the light from deg off the axis: an n x n grid over a box of the front glass's plane (which a steep ray crosses well to
    // one side of where it meets the glass); the box of what gets through, and how far out it lands
    struct Box { double x0, x1, y0, y1, far; };
    auto fan = [&](double deg, const Box& in, int n, bool keep, double lo, double hi) {
      const double t = deg * M_PI / 180, d[3] = {az ? 0 : std::sin(t), az ? std::sin(t) : 0, std::cos(t)}; Box o{1e9, -1e9, 1e9, -1e9, -1};
      for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        const double u = in.x0 + (i + 0.5) / n * (in.x1 - in.x0), v = in.y0 + (j + 0.5) / n * (in.y1 - in.y0), r = land(az ? v : u, az ? u : v, d); if (r < 0) continue;
        o.x0 = std::min(o.x0, u); o.x1 = std::max(o.x1, u); o.y0 = std::min(o.y0, v); o.y1 = std::max(o.y1, v); o.far = std::max(o.far, r);
        if (keep && r >= lo && r <= hi) for (int k = 0; k <= N; ++k) V.gap[k].push_back(path[k]);
      }
      return o;
    };
    const double R = T.sSA[0]; double reach = 0; std::vector<Box> at;
    for (int i = 0; i < 38; ++i) {
      Box q = fan(2 * i, {-4 * R, 1.5 * R, -R, R, 0}, 40, false, 0, 0); if (q.far >= 0) { const double mx = 5.5 * R / 40, my = 2 * R / 40; q = {q.x0 - mx, q.x1 + mx, q.y0 - my, q.y1 + my, q.far}; reach = std::max(reach, std::min(q.far, kFullFrame)); }
      at.push_back(q);
    }
    for (int i = 0; i < 38; ++i) if (at[i].far >= 0.8 * reach) for (int h = 0; h < 4; ++h) fan(2 * i - 0.75 + 0.5 * h, at[i], 32, true, kEdgeBand * reach, reach);
  }
  return V;
}
// does the glass in front of surface k spread the light (a retrofocus's front)? across and up both
inline bool spreads(glc::Tracer& T, int k) {
  for (int az = 0; az < 2; ++az) {
    const double h0 = 0.02 * T.sSA[0]; double p[3] = {az ? 0 : h0, az ? h0 : 0, T.sZ[0] - 1.0}, d[3] = {0, 0, 1};
    for (int i = 0; i < k; ++i) {
      float pf[3] = {float(p[0]), float(p[1]), float(p[2])}, df[3] = {float(d[0]), float(d[1]), float(d[2])}, h[3], n[3]; if (T.isect(i, pf, df, h, n) == 0) return false;
      const int nm = T.nL / 2; const double n1 = i ? T.sN[(i - 1) * glc::ML + nm] : 1.0, n2 = T.sN[i * glc::ML + nm], ci = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]), e = n1 / n2, f = e * ci - (ci >= 0 ? 1 : -1) * std::sqrt(std::max(0.0, 1 - e * e * (1 - ci * ci)));
      double l = 0; for (int j = 0; j < 3; ++j) { d[j] = e * d[j] + f * n[j]; l += d[j] * d[j]; p[j] = h[j]; } l = 1 / std::sqrt(l); for (double& v : d) v *= l;
    }
    if (!(d[az] > 1e-6)) return false;
  }
  return true;
}
// the share of the edge's light these parts of gap k cut: the metal is solid from its face outward, so whatever is further from
// the axis than the face, anywhere along it
inline double cuts(const Sight& V, int k, const std::vector<Cone>& parts) {
  if (V.gap[k].empty()) return 0; long n = 0;
  for (const Sight::Line& q : V.gap[k]) {
    bool cut = false; const double za = q.p[2], zb = q.p[2] + q.len * q.d[2];
    for (const Cone& c : parts) for (int e = 0; e < 2 && !cut; ++e) {   // (a straight line is furthest out at one end or the other)
      const double z = std::min(zb, std::max(za, e ? c.z1 : c.z0)); if (z < c.z0 || z > c.z1) continue;
      const double t = (z - za) / q.d[2]; cut = std::hypot(q.p[0] + t * q.d[0], q.p[1] + t * q.d[1]) > c.r0 + (z - c.z0) * (c.r1 - c.r0) / (c.z1 - c.z0);
    }
    n += cut;
  }
  return double(n) / double(V.gap[k].size());
}
// the largest x in 0 .. 1 whose parts cut no more than kCut
template <class Make> inline double fits(const Sight& V, int k, const Make& make) {
  if (cuts(V, k, make(1.0)) <= kCut) return 1.0;
  double lo = 0, hi = 1; for (int i = 0; i < 12; ++i) { const double m = 0.5 * (lo + hi); (cuts(V, k, make(m)) <= kCut ? lo : hi) = m; } return lo;
}

inline Model model(const Settings& S, glc::Tracer& T) {
  const int N = T.nS, st = T.stopIdx, ml = glc::ML;
  auto glass = [&](int k) { return k >= 0 && k < N && T.sN[k * ml + T.nL / 2] > 1.01f; };     // after surface k
  // what the light can get through: each element kSeat past its clear aperture (its seat), twice that inside a cemented
  // group and at the very front (the glass itself reaches further than its seat)
  Model M; M.gap.resize(N + 1); M.clear.resize(N);
  for (int k = 0; k < N; ++k) M.clear[k] = T.sSA[k] + (k == st ? 0.0 : k == 0 || (glass(k) && glass(k - 1)) ? 2 * kSeat : kSeat);
  auto add = [&](int k, double z0, double r0, double z1, double r1, double spec, int seed) { if (z1 > z0 + 0.02) M.gap[k].push_back({z0, r0, z1, r1, spec, seed, {}, 0}); };
  const double in = S.metal == kBezel ? 0.0 : 0.5, out = S.metal == kBores ? 0.0 : 1.0;      // (a part left out is black: it absorbs)
  const double Rs = T.sSA[st] + 1.5; const Sight V = sight(T);
  for (int k = 1; k < N; ++k) {
    if (glass(k - 1)) continue;                                // air before surface k
    const bool a = k - 1 == st, b = k == st;
    const double ra = a ? Rs : M.clear[k - 1], rb = b ? Rs : M.clear[k];
    const double za = a ? T.sZ[k - 1] + 0.3 : edgeZ(T, k - 1, ra) + 0.02, zb = b ? T.sZ[k] - 0.3 : edgeZ(T, k, rb) - 0.02;
    const double r0 = a ? std::min(Rs, rb) : b ? std::min(Rs, ra) : ra, r1 = a ? std::min(Rs, rb) : b ? Rs : rb;
    // behind a diverging front (a retrofocus wide's) and ahead of the iris, turned in steps as real wides' cross-sections
    // show: straight at the smaller glass's edge, as far as the picture's light leaves room for, then the
    // taper out to the other glass. Its lathe marks throw the light into fibres that point back at it, round a dark disc from
    // the light to just past the lens's middle. INFERRED: the straight part's length. Every other
    // gap keeps the taper from edge to edge (a Helios's elements nest; a step there would take light from its fan)
    const double rs = std::min(r0, r1), w = zb - za; const bool front = r0 < r1;   // (the smaller end is the front one)
    auto step = [&](double x) { std::vector<Cone> o; const double l = x * w; if (l > 0.02) o.push_back(front ? Cone{za, rs, za + l, rs, in, 10 + k, {}, 0} : Cone{zb - l, rs, zb, rs, in, 10 + k, {}, 0}); return o; };
    const double x = w > 0.02 && std::fabs(r1 - r0) > 0.02 * w && k <= st && spreads(T, k) ? fits(V, k, step) : 0;
    if (x * w > 0.02) for (Cone& c : step(x)) M.gap[k].push_back(c);
    if (front) add(k, za + x * w, r0, zb, r1, in, 10 + k); else add(k, za, r0, zb - x * w, r1, in, 10 + k);
  }
  const double rl = M.clear[N - 1], zl = edgeZ(T, N - 1, rl) + 0.02;
  if (zl + 2.5 < -1.0) add(N, zl, rl, zl + 2.5, rl + 0.4, in, 10 + N);
  // the bezel in front of the first element: a short bore, a step, then nine facets that open toward the glass (their slope
  // -0.007 to 0.075); the research's, on a Helios (clear radius 14.6 mm), scaled to this front element
  const double q = T.sSA[0] / 14.599, zv = std::min(double(T.sZ[0]), edgeZ(T, 0, T.sSA[0]) + 0.0); const int n = 9; const double len = 8.1 * q, L = len / n;
  // (2026-12-21) shaped to the lens: the Helios's front glass sits deep in its barrel, a wide lens's almost at the mouth. Copied
  // whole, this ring stood in all the light of a 24 mm's corners. So: as deep as the lens's own picture leaves room for; where
  // not even a shallow one fits, a funnel from the glass's edge to just ahead of its middle, opened until it does (a real
  // eight-element wide's is 55 degrees, its mouth a tenth of the glass's radius ahead). INFERRED
  const double ze = edgeZ(T, 0, T.sSA[0]), shallow = 0.1;
  auto ring = [&](double deep, double open, double base) {          // the bore, the step and the nine facets, tilted open
    std::vector<Cone> o; double r = 15.2 * q; const double tn = std::tan(open * M_PI / 180); auto at = [&](double r0, double z) { return r0 + (base - z) * tn; };
    const double zm = base - 14.6 * q * deep, zs = base - 8.6 * q * deep; o.push_back({zm, at(16.4 * q, zm), zs, at(16.4 * q, zs), 0.5 * out, 1, {}, 0});
    for (int i = 0; i < n; ++i) { const double z = base - (len - i * L) * deep, z1 = z + L * deep, r1 = r + (-0.007 + 0.082 * i / (n - 1)) * L * deep; o.push_back({z, at(r, z), z1, at(r1, z1), 0.35 * out, 2 + i, {}, 0}); r = r1; }
    return o;
  };
  double deep = 1, open = 0, base = zv;
  if (cuts(V, 0, ring(1, 0, zv)) > kCut) {
    deep = shallow + (1 - shallow) * fits(V, 0, [&](double x) { return ring(shallow + (1 - shallow) * x, 0, zv); });
    if (cuts(V, 0, ring(deep, 0, zv)) > kCut) { base = std::max(ze, zv); deep = (base - T.sZ[0]) / (14.6 * q) + 0.1; open = 75 * (1 - fits(V, 0, [&](double x) { return ring(deep, 75 * (1 - x), base); })); }
  }
  const std::vector<Cone> bezel = ring(deep, open, base); for (const Cone& c : bezel) if (c.z1 > c.z0 + 0.02) M.gap[0].push_back(c);
  M.base = base; M.z0 = bezel[0].z0 - 0.1 * q; M.r0 = bezel[0].r0 + 0.1 * q * std::tan(open * M_PI / 180) - 0.01 * q;
  if (S.streakDeg > 0) for (auto& g : M.gap) for (Cone& c : g) streaks(c, S.streakDeg, S.seed);
  if (S.stripes > 0) for (auto& g : M.gap) for (Cone& c : g) stripes(c, S.stripes, S.seed, S.streakMinMm, S.streakMaxMm);
  return M;
}

// the lip: a short bore (the last 40% of the air gap) at lipFrac of the clear aperture of the glass after the widest air gap in
// front of the iris where a lip fits (behind the iris if none does), that glass cut down to it; nothing else of the barrel
// reflects. Where the glass edges nearly touch in every gap (nested menisci), the lip takes a gap's whole edge clearance; failing
// that, it is the front retaining ring's lip, 1 mm deep, just in front of the first glass. k: that glass (-1: nowhere)
inline Model lipModel(const Settings& S, glc::Tracer& T, int& k) {
  const int N = T.nS, st = T.stopIdx, ml = glc::ML;
  auto glass = [&](int i) { return i >= 0 && i < N && T.sN[i * ml + T.nL / 2] > 1.01f; };
  Model M; M.gap.resize(N + 1); M.clear.resize(N);
  for (int i = 0; i < N; ++i) M.clear[i] = T.sSA[i];
  const double zv = std::min(double(T.sZ[0]), edgeZ(T, 0, T.sSA[0]));
  M.z0 = zv - 1.0; M.r0 = T.sSA[0] + 0.5;
  const double frac = std::max(0.3f, std::min(1.0f, S.lipFrac));
  auto span = [&](int i, bool whole, double& z0, double& z1) {   // where a lip in front of surface i fits, along the axis
    const double R = frac * T.sSA[i], e0 = edgeZ(T, i - 1, std::min(R, double(T.sSA[i - 1]))) + 0.02;
    z0 = whole ? e0 : std::max(T.sZ[i - 1] + 0.6 * (T.sZ[i] - T.sZ[i - 1]), e0);
    z1 = std::min(whole ? 1e9 : double(T.sZ[i]), edgeZ(T, i, R) - 0.02);
    return z1 > z0 + 0.05;
  };
  k = -1; double best = 0, z0 = 0, z1 = 0;
  for (int pass = 0; pass < 4 && k < 0; ++pass)                  // the rule, front then behind; then the whole edge gap, the same
    for (int i = 1; i < N; ++i) {
      const bool front = pass % 2 == 0, whole = pass >= 2;
      if (glass(i - 1) || !glass(i) || i == st || i - 1 == st || (front ? i > st : i < st)) continue;
      double a0, a1; const double g = T.sZ[i] - T.sZ[i - 1];
      if (g > best && span(i, whole, a0, a1)) { best = g; k = i; z0 = a0; z1 = a1; }
    }
  if (k < 0 && glass(0)) {                                       // the front retaining ring
    k = 0; z1 = edgeZ(T, 0, frac * T.sSA[0]) - 0.02; z0 = z1 - 1.0; M.z0 = std::min(M.z0, z0 - 1.0);
  }
  if (k < 0) return M;
  const double R = frac * T.sSA[k];
  Cone c{z0, R, z1, R, 0.35, 900 + k, {}, 0};
  if (S.streakDeg > 0) streaks(c, S.streakDeg, S.seed, S.streakMinMm, S.streakMaxMm);
  if (S.stripes > 0) stripes(c, S.stripes, S.seed, S.streakMinMm, S.streakMaxMm);
  Rng q{uint64_t(49979687 * (k + 1) + 86028121 * (S.seed + 1))};
  for (int w = 0; w < 12; ++w) { const double l = 0.05 * std::pow(20.0, q.u()); c.jk.push_back(2 * M_PI / l); c.jp.push_back(2 * M_PI * q.u()); }
  c.chat = 2 * M_PI * q.u();
  M.gap[k].push_back(c); M.clear[k] = std::min(M.clear[k], R);
  return M;
}
// the lip's finish (ASSUMED, the Cooke fit's "fine fibre"): satin black paint over fine lathe marks
inline Settings lipFinish(Settings S) {
  S.satinUm = 0.1f; S.markDepthUm = 0.9f; S.markPitchUm = 25.0f; S.markOrders = 16; S.markNose = 5.0f;
  S.lobeDeg = 5.0f; S.lobeTDeg = 0.4f; S.roughDeg = 0.4f; S.roughTDeg = 0.1f;
  S.streakDeg = 1.0f; S.streakMinMm = 0.04f; S.streakMaxMm = 0.4f; S.stripes = 0.8f; S.jitter = 0.3f; S.chatter = 0.8f; S.chatterN = 431;
  S.glints = false;                          // (the Lip Ring as released)
  return S;
}

struct Ray { double p[3], d[3], w; int k; bool met, soft; int nb; int gl = 0; };   // gl: 1 a glint (tool marks), 2 its smooth twin

// a facet of the bezel (Settings::glints), ia up the wall's profile and ib round it (counted at radius q): its normal mm, fixed
// for the facet. Its roughness is a few um across, so it diffracts: the tilt goes with the wavelength (glintDisp of it), each
// glint a short spectrum pointing back at its mirror spot; and rough on the wavelength's own scale, its pattern holds only over
// a stretch of the spectrum (glintBand: w is multiplied by its share at fpos, 0..1). fpitch: its grooves' spacing, a fraction
inline void facetNormal(const Cone& c, const Settings& S, int64_t ia, int64_t ib, double q, double lam, double fpos, double& w, double mm[3], double& fpitch) {
  const double dz = c.z1 - c.z0, dr = c.r1 - c.r0, l = std::hypot(dz, dr);
  const double sg = std::tan(S.lobeDeg * M_PI / 180), sgt = std::tan(S.lobeTDeg * M_PI / 180);
  Rng f{uint64_t(c.seed + 1) * 0x9E3779B97F4A7C15ull ^ uint64_t(ia) * 0xD6E8FEB86659FD93ull ^ uint64_t(ib) * 0xA0761D6478BD642Full ^ uint64_t(S.seed + 1) * 0xE7037ED1A0B428DBull};
  f.u(); const double wl = 1 + S.glintDisp * (lam / 550.0 - 1), a = sg * f.g() * wl, b = sgt * f.g() * wl; fpitch = std::max(0.3, 1 + S.facetJitter * f.g());
  if (S.glintBand > 0) { const double bw = std::max(0.02, double(S.glintBand)), c0 = -0.3 + 1.6 * f.u(), z = (fpos - c0) / bw; w *= std::exp(-0.5 * z * z) * 1.6 / (std::sqrt(2 * M_PI) * bw); }
  // flat: the wall's normal at the facet's middle (a facet that curved with the wall would smear its spot round the loop)
  const double ph = (double(ib) + 0.5) * S.facetUm * 1e-3 / q, cx = std::cos(ph), cy = std::sin(ph);
  const double Nc[3] = {-cx * dz / l, -cy * dz / l, dr / l}, t1c[3] = {cx * dr / l, cy * dr / l, dz / l}, t2c[3] = {-cy, cx, 0};
  const double gc = streakAt(c, q * cx, q * cy); double s = 0;
  for (int i = 0; i < 3; ++i) { mm[i] = Nc[i] + gc * t2c[i] + a * t1c[i] + b * t2c[i]; s += mm[i] * mm[i]; } s = 1 / std::sqrt(s); for (int i = 0; i < 3; ++i) mm[i] *= s;
}

// one ray from in front of surface r.k to the sensor. false: lost. splits: how many ways its first bounce goes
template <class Deposit>
inline void walk(glc::Tracer& T, const Model& M, const Settings& S, double lam, double fl, Ray r0, Rng& rng, int split, const Deposit& put) {
  const int l0 = std::min(int(fl), T.nL - 2); const double la = fl - l0;
  auto index = [&](int k) { return k < 0 ? 1.0 : (1 - la) * T.sN[k * glc::ML + l0] + la * T.sN[k * glc::ML + l0 + 1]; };
  Ray st[24]; int ns = 0; st[ns++] = r0;
  while (ns) {
    Ray r = st[--ns];
    for (;;) {
      if (r.d[2] <= 1e-6 || r.w < 1e-9) break;
      // the next surface, and the metal before it
      double ts = 1e30; float h[3] = {0, 0, 0}, n[3] = {0, 0, 1};
      if (r.k < T.nS) {
        float p[3] = {float(r.p[0]), float(r.p[1]), float(r.p[2])}, d[3] = {float(r.d[0]), float(r.d[1]), float(r.d[2])};
        if (T.isect(r.k, p, d, h, n) != 0) { ts = (h[0] - r.p[0]) * r.d[0] + (h[1] - r.p[1]) * r.d[1] + (h[2] - r.p[2]) * r.d[2]; if (ts < -0.05) ts = 1e30; }
      }
      const Cone* hit = nullptr; double tm = std::min(ts + 1e-4, 1e29);
      for (const Cone& c : M.gap[r.k]) if (meets(c, r.p, r.d, tm)) hit = &c;
      if (!hit) {
        if (r.k == T.nS) {                                      // out of the back: to the sensor
          if (!r.met) break;
          const double tx = (T.sensorDzX - r.p[2]) / r.d[2], ty = (T.sensorDz - r.p[2]) / r.d[2]; if (!(tx > 0 && ty > 0)) break;   // (the sensor, where the focus puts it)
          put(r.p[0] + tx * r.d[0], r.p[1] + ty * r.d[1], r.w, r.d[2], r.soft ? (r.gl == 1 ? 2 : r.gl == 2 ? 3 : 1) : 0); break;   // 0 sharp, 1 soft, 2 a glint, 3 its twin
        }
        if (ts > 1e29) break;
        const double rr = double(h[0]) * h[0] + double(h[1]) * h[1];
        if (r.k == T.stopIdx ? T.irisOK(h[0], h[1]) == 0 : rr > M.clear[r.k] * M.clear[r.k]) break;      // a rim, a seat, the iris
        const double n1 = index(r.k - 1), n2 = index(r.k), ci = -(n[0] * r.d[0] + n[1] * r.d[1] + n[2] * r.d[2]), e = n1 / n2, kk = 1 - e * e * (1 - ci * ci);
        if (kk < 0) break;
        const double f = ci >= 0 ? e * ci - std::sqrt(kk) : e * ci + std::sqrt(kk); double L = 0;
        r.w *= 1 - T.surfaceR(r.k, float(std::fabs(ci)), float(n1), float(n2), float(lam));
        for (int i = 0; i < 3; ++i) { r.d[i] = e * r.d[i] + f * n[i]; L += r.d[i] * r.d[i]; r.p[i] = h[i]; }
        L = 1 / std::sqrt(L); for (double& v : r.d) v *= L;
        ++r.k; continue;
      }
      if (++r.nb > 8 || hit->spec <= 0) break;
      // the metal: its normal (toward the axis), along the profile, round it
      for (int i = 0; i < 3; ++i) r.p[i] += tm * r.d[i];
      const double q = std::hypot(r.p[0], r.p[1]), ex = r.p[0] / q, ey = r.p[1] / q, dz = hit->z1 - hit->z0, dr = hit->r1 - hit->r0, l = std::hypot(dz, dr);
      const double N[3] = {-ex * dz / l, -ey * dz / l, dr / l}, t1[3] = {ex * dr / l, ey * dr / l, dz / l}, t2[3] = {-ey, ex, 0};
      const double g2 = streakAt(*hit, r.p[0], r.p[1]);
      double m0[3], L = 0; for (int i = 0; i < 3; ++i) { m0[i] = N[i] + g2 * t2[i]; L += m0[i] * m0[i]; } L = 1 / std::sqrt(L); for (double& v : m0) v *= L;
      const int K = r.met ? 1 : split; r.met = true; bool go = false; Ray keep = r;
      for (int c = 0; c < K; ++c) {
        Ray x = r; x.w /= K; double m[3] = {m0[0], m0[1], m0[2]}; double ci = -(m[0] * r.d[0] + m[1] * r.d[1] + m[2] * r.d[2]);
        if (ci < 1e-5) continue;
        const double y = 4 * M_PI * S.satinUm * 1e-3 * ci / (lam * 1e-6); const bool lobe = rng.u() >= std::exp(-y * y);
        const double sg = std::tan((lobe ? S.lobeDeg : S.roughDeg) * M_PI / 180), sgt = std::tan((lobe ? S.lobeTDeg : S.roughTDeg) * M_PI / 180);
        bool ok = false; double mm[3], fpitch = 1.0;
        // glints only on the metal in front of the glass: there a flat facet mirrors the light still in focus (a sharp spot); a
        // bore's facet takes a beam the glass has already bent and throws an out-of-focus patch, and thousands of those overlap
        // into the same smooth glow (traced, it is only noise until it converges: 2026-12-17)
        // (glints: the random rays trace the smooth soft white only, as released; the light's first rough bounce off the bezel
        // is marked as what the facets replace (2), and the facets' own rays (1, render()) keep to their facets)
        int tw = 0;
        if (lobe && S.glints && r.k == 0) tw = r.gl ? r.gl : r.nb == 1 ? 2 : 0;
        if (tw == 1) {                                          // the facet this point is on: its tilt and groove spacing are fixed
          const double up = (r.p[2] - hit->z0) * l / (std::fabs(dz) > 1e-9 ? dz : 1.0), round = std::atan2(r.p[1], r.p[0]) * q;
          const int64_t ia = int64_t(std::floor(up / std::max(1e-3, S.facetAcrossUm * 1e-3))), ib = int64_t(std::floor(round / std::max(1e-3, S.facetUm * 1e-3)));
          facetNormal(*hit, S, ia, ib, q, lam, fl / std::max(1.0, double(T.nL - 1)), x.w, mm, fpitch);
          ci = -(mm[0] * r.d[0] + mm[1] * r.d[1] + mm[2] * r.d[2]); ok = ci > 1e-5;   // (facing away: in its own shadow)
        }
        else for (int tr = 0; tr < 40 && !ok; ++tr) {
          const double a = sg * rng.g(), b = sgt * rng.g(); double s = 0;
          for (int i = 0; i < 3; ++i) { mm[i] = m[i] + a * t1[i] + b * t2[i]; s += mm[i] * mm[i]; } s = 1 / std::sqrt(s); for (double& v : mm) v *= s;
          ci = -(mm[0] * r.d[0] + mm[1] * r.d[1] + mm[2] * r.d[2]); ok = ci > 1e-5;
        }
        if (!ok) continue;
        for (int i = 0; i < 3; ++i) x.d[i] = r.d[i] + 2 * ci * mm[i];
        x.w *= (0.045 + 0.955 * std::pow(1 - ci, 5)) * hit->spec; if (lobe) x.soft = true; if (tw) x.gl = tw;
        if (!hit->rf.empty()) x.w *= reflAt(*hit, r.p[0], r.p[1]);
        if (x.d[0] * N[0] + x.d[1] * N[1] + x.d[2] * N[2] <= 0) continue;
        if ((!lobe || (tw == 1 && S.glintMarks)) && S.markDepthUm > 0) {         // the marks: a saw tooth, its orders by its blaze (gratings round the axis)
          double a1[3], s = 0; const double dt = t1[0] * mm[0] + t1[1] * mm[1] + t1[2] * mm[2];
          for (int i = 0; i < 3; ++i) { a1[i] = t1[i] - dt * mm[i]; s += a1[i] * a1[i]; } s = 1 / std::sqrt(s); for (double& v : a1) v *= s;
          const double a2[3] = {mm[1] * a1[2] - mm[2] * a1[1], mm[2] * a1[0] - mm[0] * a1[2], mm[0] * a1[1] - mm[1] * a1[0]};
          double pitch = S.markPitchUm * fpitch, depth = S.markDepthUm;
          if (S.jitter > 0 && !hit->jk.empty()) {                // the pitch wanders along the axis, the depth beats round the wall
            double xi = 0; for (size_t w = 0; w < hit->jk.size(); ++w) xi += std::cos(hit->jk[w] * r.p[2] + hit->jp[w]);
            pitch *= std::max(0.2, 1 + S.jitter * xi * std::sqrt(2.0 / double(hit->jk.size())));
          }
          if (S.chatter > 0) depth *= std::max(0.0, 1 + S.chatter * std::cos(S.chatterN * std::atan2(r.p[1], r.p[0]) + hit->chat));
          const int M = std::max(1, std::min(kMaxOrder, S.markOrders)); const double nose = std::max(0.5f, S.markNose);
          const double gr = lam * 1e-3 / std::max(2.0, pitch), U = x.d[0] * a1[0] + x.d[1] * a1[1] + x.d[2] * a1[2], V = x.d[0] * a2[0] + x.d[1] * a2[1] + x.d[2] * a2[2];
          double e[2 * kMaxOrder + 1], tot = 0; const double ph = 2 * depth * 1e-3 * ci / (lam * 1e-6);
          for (int o = -M; o <= M; ++o) {
            double E = 0; const double a = U + o * gr;
            if (1 - a * a - V * V > 0) { const double z = o - ph, sc = std::fabs(z) < 1e-9 ? 1 : std::sin(M_PI * z) / (M_PI * z); E = sc * sc * std::exp(-(o / nose) * (o / nose)); if (o) { const double g = std::min(1.0, ci / 0.04); E *= g * g; } }
            e[o + kMaxOrder] = E; tot += E;
          }
          if (!(tot > 1e-12)) continue;
          double z = rng.u() * tot; int o = -M; for (; o < M; ++o) { z -= e[o + kMaxOrder]; if (z < 0) break; }
          const double a = U + o * gr, w2 = 1 - a * a - V * V; if (w2 <= 0) continue; const double cz = std::sqrt(w2);
          for (int i = 0; i < 3; ++i) x.d[i] = a1[i] * a + a2[i] * V + mm[i] * cz;
          x.w *= tot;
          if (x.d[0] * N[0] + x.d[1] * N[1] + x.d[2] * N[2] <= 0) continue;
        }
        if (!go) { keep = x; go = true; } else if (ns < 23) st[ns++] = x;
      }
      if (!go) break;
      r = keep;
    }
  }
}

// ---- the front bevel
// Order strengths of a scalloped groove (a round grinding grain's mark) that shifts the phase by `ph` from its floor to its
// crest: |1/2 integral exp(i (ph x^2 - pi m x))|^2 over one groove, x from -1 to 1. Tabulated.
constexpr int kGlassOrder = 8;
inline const float* scallop(double ph, double& f) {
  constexpr int NP = 400; constexpr double st = 0.1;
  static const std::vector<float> T = [] {
    std::vector<float> t(size_t(NP) * (2 * kGlassOrder + 1)); const int N = 512;
    for (int i = 0; i < NP; ++i) for (int m = -kGlassOrder; m <= kGlassOrder; ++m) {
      double a = 0, b = 0; for (int k = 0; k < N; ++k) { const double x = (k + 0.5) / N * 2 - 1, q = i * st * x * x - M_PI * m * x; a += std::cos(q); b += std::sin(q); }
      t[size_t(i) * (2 * kGlassOrder + 1) + m + kGlassOrder] = float((a * a + b * b) / N / N);
    }
    return t;
  }();
  const double x = std::min(std::max(ph, 0.0) / st, NP - 1.001); const int i = int(x); f = x - i;
  return &T[size_t(i) * (2 * kGlassOrder + 1) + kGlassOrder];
}
struct Grind { double satinUm, microDeg, slopeDeg; double pitchUm, depthUm, angDeg; };
inline Grind grind(int marks) {              // how fine the bevel's smooth share is, its rough share's slopes, its marks
  if (marks == kAcross) return {0.06, 0.25, 3.0, 20.0, 0.9, 90.0};
  return {0.10, 0.40, 3.0, 0.0, 0.0, 0.0};
}
// light d meets the bevel at p (unit normal n toward the light, t1 up its slope, t2 round it): into the glass of index n2. false: lost
// gs (glints on): the rough share marked as what the grind's facets replace (Settings::glints); fpos: where lam sits in the
// spectrum, 0 to 1; det: a facet's own ray (render()) -- the rough share at its weight, through the facet at r.p
inline bool enterBevel(const Grind& G, const Cone& c, double lam, double n2, const double n[3], const double t1[3], const double t2[3], Rng& rng, Ray& r,
                       const Settings* gs = nullptr, double fpos = 0.0, bool det = false) {
  const double ci0 = -(n[0] * r.d[0] + n[1] * r.d[1] + n[2] * r.d[2]); if (ci0 < 1e-4) return false;
  const double ct0 = std::sqrt(1 - (1 - ci0 * ci0) / (n2 * n2)), x = 2 * M_PI * G.satinUm * 1e-3 * std::fabs(ci0 - n2 * ct0) / (lam * 1e-6);
  bool core; if (det) { core = false; r.w *= 1 - std::exp(-x * x); } else core = rng.u() < std::exp(-x * x);
  const double sg = std::tan((core ? G.microDeg : G.slopeDeg) * M_PI / 180), g2 = streakAt(c, r.p[0], r.p[1]);
  double m[3], ci = 0; bool ok = false; const int tw = !core && gs && gs->glints ? (det ? 1 : 2) : 0;
  if (tw == 1) {                            // the grind's facet this point is on: its tilt is fixed (a flat face, still in focus)
    const double q = std::max(1e-6, std::hypot(r.p[0], r.p[1])), ang = std::atan2(r.p[1], r.p[0]), sr = std::max(1e-6, std::hypot(t1[0], t1[1]));
    const double fm = std::max(1e-3, gs->grindFacetUm * 1e-3);
    const int64_t ia = int64_t(std::floor(q / sr / fm)), ib = int64_t(std::floor(ang * q / fm));
    Rng f{uint64_t(c.seed + 7) * 0x9E3779B97F4A7C15ull ^ uint64_t(ia) * 0xD6E8FEB86659FD93ull ^ uint64_t(ib) * 0xA0761D6478BD642Full ^ uint64_t(gs->seed + 1) * 0xE7037ED1A0B428DBull};
    f.u(); const double wl = 1 + gs->glintDisp * (lam / 550.0 - 1), a = sg * f.g() * wl, b = sg * f.g() * wl;      // (diffractive: turned by the wavelength)
    if (gs->glintBand > 0) { const double bw = std::max(0.02, double(gs->glintBand)), cc = -0.3 + 1.6 * f.u(), z = (fpos - cc) / bw;
      r.w *= std::exp(-0.5 * z * z) * 1.6 / (std::sqrt(2 * M_PI) * bw); }
    const double d = (double(ib) + 0.5) * fm / q - ang, cd = std::cos(d), sd = std::sin(d);   // the facet's middle
    auto rot = [&](const double v[3], double o[3]) { o[0] = v[0] * cd - v[1] * sd; o[1] = v[0] * sd + v[1] * cd; o[2] = v[2]; };
    double nc[3], u1[3], u2[3]; rot(n, nc); rot(t1, u1); rot(t2, u2);
    const double gc = streakAt(c, q * std::cos(ang + d), q * std::sin(ang + d)); double s = 0;
    for (int i = 0; i < 3; ++i) { m[i] = nc[i] + a * u1[i] + (gc + b) * u2[i]; s += m[i] * m[i]; }
    s = 1 / std::sqrt(s); for (double& v : m) v *= s; ci = -(m[0] * r.d[0] + m[1] * r.d[1] + m[2] * r.d[2]); ok = ci > 1e-4;
  }
  else for (int tr = 0; tr < 40 && !ok; ++tr) {
    const double a = sg * rng.g(), b = g2 + sg * rng.g(); double s = 0; for (int i = 0; i < 3; ++i) { m[i] = n[i] + a * t1[i] + b * t2[i]; s += m[i] * m[i]; }
    s = 1 / std::sqrt(s); for (double& v : m) v *= s; ci = -(m[0] * r.d[0] + m[1] * r.d[1] + m[2] * r.d[2]); ok = ci > 1e-4;
  }
  if (!ok) return false;
  const double e = 1 / n2, ct = std::sqrt(1 - e * e * (1 - ci * ci)); double o[3]; for (int i = 0; i < 3; ++i) o[i] = e * r.d[i] + (e * ci - ct) * m[i];
  r.w *= 1 - bf::fresnelUnpolarised(ci, 1.0, n2); r.soft = !core; if (tw) r.gl = tw;
  if (core && G.pitchUm > 0) {                                 // a transmission grating: the order adds to the part along the surface
    double a1[3], s = 0; const double dt = t1[0] * m[0] + t1[1] * m[1] + t1[2] * m[2]; for (int i = 0; i < 3; ++i) { a1[i] = t1[i] - dt * m[i]; s += a1[i] * a1[i]; } s = 1 / std::sqrt(s); for (double& v : a1) v *= s;
    const double a2[3] = {m[1] * a1[2] - m[2] * a1[1], m[2] * a1[0] - m[0] * a1[2], m[0] * a1[1] - m[1] * a1[0]};
    const double U = o[0] * a1[0] + o[1] * a1[1] + o[2] * a1[2], V = o[0] * a2[0] + o[1] * a2[1] + o[2] * a2[2], gr = lam * 1e-3 / G.pitchUm / n2, ca = std::cos(G.angDeg * M_PI / 180), sa = std::sin(G.angDeg * M_PI / 180);
    double f; const float* A = scallop(2 * M_PI * G.depthUm * 1e-3 * std::fabs(ci - n2 * ct) / (lam * 1e-6), f); const float* B = A + 2 * kGlassOrder + 1;
    double w[2 * kGlassOrder + 1], tot = 0;
    for (int k = -kGlassOrder; k <= kGlassOrder; ++k) { const double a = U + k * gr * ca, b = V + k * gr * sa; tot += w[k + kGlassOrder] = a * a + b * b < 1 ? A[k] * (1 - f) + B[k] * f : 0; }
    if (!(tot > 1e-9)) return false;
    double z = rng.u() * tot; int k = -kGlassOrder; for (; k < kGlassOrder; ++k) { z -= w[k + kGlassOrder]; if (z < 0) break; }
    const double a = U + k * gr * ca, b = V + k * gr * sa, q = 1 - a * a - b * b; if (q <= 0) return false;
    for (int i = 0; i < 3; ++i) o[i] = a1[i] * a + a2[i] * b - m[i] * std::sqrt(q);
  }
  if (o[0] * n[0] + o[1] * n[1] + o[2] * n[2] >= 0) return false;
  for (int i = 0; i < 3; ++i) r.d[i] = o[i];
  r.k = 1; r.met = true; return true;
}

inline bool render(const glc::LensData& L, const Settings& S, Result& R, std::string& err, const std::function<bool()>& aborted = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  const bf::Settings& B = S.b;
  if (B.W < 2 || B.H < 2) { err = "empty format"; return false; }
  const int threads = B.threads > 0 ? B.threads : int(std::max(1u, std::thread::hardware_concurrency()));
  const glc::SpectralTable& sp = glc::spectralTable(B.space, std::max(3, std::min(B.nL, glc::ML)));
  glc::Settings G;                                             // the tracer as BodyFlare fills it
  G.W = B.W; G.H = B.H; G.halfX = B.halfX; G.lightX = B.lightX; G.lightY = B.lightY;
  G.fno = B.fno; G.blades = B.blades; G.irisRotDeg = B.rotDeg; G.clearStop = B.clearStop;
  G.bladeCurve = std::max(0.0f, std::min(1.0f, B.bladeCurve)); G.bladeWear = std::max(0.0f, std::min(1.0f, B.bladeWear));
  G.bladeSeed = std::max(0, std::min(10, B.bladeSeed)); G.nL = sp.n; G.space = B.space; G.maxGhosts = 1; G.focusMm = S.focusMm;
  G.coat.preset = std::max(0, std::min(8, B.coatPreset)); G.coat.seed = std::max(0, std::min(10, B.coatSeed));
  glc::Tracer T; glc::fillCommon(T, L, sp, G); T.init();
  R = Result(); R.W = B.W; R.H = B.H; const size_t np = size_t(B.W) * B.H * 3; R.loops.assign(np, 0.0f); R.glow.assign(np, 0.0f);
  double eAxis = 0;
  { glc::Tracer A = T; A.lightX = 0.5f * B.W; A.lightY = 0.5f * B.H; A.init(); for (int l = 0; l < A.nL; ++l) eAxis += double(A.directEnergy(l)) * A.cmf[l * 3 + 1]; }
  if (!(eAxis > 1e-12)) { err = "no light gets through this lens on axis"; return false; }
  double wb[3] = {1, 1, 1};
  if (B.ircut != bf::kNoFilter) {
    double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    for (int l = 0; l < sp.n; ++l) for (int c = 0; c < 3; ++c) { a[c] += sp.cmf[l * 3 + c]; b[c] += sp.cmf[l * 3 + c] * bf::irCut(B.ircut, sp.lam[l], 1.0); }
    for (int c = 0; c < 3; ++c) wb[c] = std::fabs(b[c]) > 1e-12 ? a[c] / b[c] : 1.0;
  }
  // the passes: the metal's light, the bevel's (with the metal black), the lip's (nothing else of the barrel reflects)
  const int passes = (S.loops ? 1 : 0) | (S.bevel ? 2 : 0) | (S.lip ? 4 : 0);
  if (!passes) return true;
  Settings Sb = S; Sb.metal = kBezel; Sb.streakDeg = 0;
  Model M = model(S, T), Mb = model(Sb, T); for (Cone& c : Mb.gap[0]) c.spec = 0;
  const Settings Sl = lipFinish(S); int kLip = -1; const Model Ml = lipModel(Sl, T, kLip);
  if ((passes & 4) && kLip < 0) { err = "this lens has no air gap between two elements for a lip"; return false; }
  const Grind G1 = grind(S.bevelMarks); const double ra = T.sSA[0], rb = ra + std::max(0.05f, S.bevelMm), za = edgeZ(T, 0, ra), zr = za + (rb - ra) * std::tan(std::min(80.0f, std::max(5.0f, S.bevelDeg)) * M_PI / 180);
  // the glass's edge, round the bevel: flat on a round lens, rising and falling on a cylinder (the bevel follows it)
  constexpr int NE = 256; std::vector<double> zEdge(NE, za);
  for (int i = 0; i < NE; ++i) { const double a = 2 * M_PI * (i + 0.5) / NE; float p[3] = {float(ra * std::cos(a)), float(ra * std::sin(a)), T.sZ[0] - 12.0f}, d[3] = {0, 0, 1}, h[3], nn[3]; if (T.isect(0, p, d, h, nn) != 0) zEdge[i] = h[2]; }
  auto edgeAt = [&](double ph) { double b = ph / (2 * M_PI) * NE - 0.5; b -= std::floor(b / NE) * NE; const int i = int(b) % NE; b -= std::floor(b); return (1 - b) * zEdge[i] + b * zEdge[(i + 1) % NE]; };
  Cone bev{za, ra, zr, rb, 1.0, 77, {}, 0};
  const double bl = std::hypot(zr - za, rb - ra), bn = (zr - za) / bl, bt = (rb - ra) / bl;   // its length up the slope; its normal's part away from the axis (and bt toward the light)
  const bf::Hood hood = bf::makeHood(B, T);
  // the bevel's shade (2026-12-18; always on, the user's call): the front glass sits behind its retaining ring and the filter thread, the
  // bezel just outside the bevel. Seen from a bevel point, the light can be behind that metal: the half of the bevel nearest
  // the light is in its shade, so only the arc facing the frame's centre lights, swinging round the light as it moves, and
  // less of it as the light goes further off axis. A point's light, traced back toward the light: lost on the bezel, the bore
  // in front of it, or the cell the glass sits in (the bezel's last radius, from the vertex's plane to behind the bevel).
  // INFERRED: the metal's shape is the barrel model's (model(): a Helios's, scaled to the front glass), not the lens's own.
  std::vector<Cone> shadeBy(M.gap[0]);
  if (!shadeBy.empty()) { double zb = zr; for (double z : zEdge) zb = std::max(zb, z + (zr - za)); shadeBy.push_back({M.base, std::max(rb + 1e-3, shadeBy.back().r1), zb + 0.5, std::max(rb + 1e-3, shadeBy.back().r1), 0.0, 0, {}, 0}); }
  // And the retaining ring sits ON the bevel: only a hair at the bevel's inner edge is uncovered, and the ring's bore is a wall in
  // front of it. A degree off axis that wall hides the hair from the light on the light's side, so the ring is a sharp half, a C
  // facing the frame's centre whose ends sit square to the line from the light to the axis; passing near the centre, the C swings
  // round the light. The whole bevel's light is kept (on axis the ring is as before); each point takes the shade of its place on
  // the hair. INFERRED: the hair is 0.035 mm and the wall 3 mm high (at the Helios's size), so the half forms by about 1 degree.
  constexpr double kHair = 0.035, kWall = 3.0;
  const double qh = T.sSA[0] / 14.599, rl = ra + kHair * qh, tanB = (zr - za) / (rb - ra);
  { double zEmin = 1e9, zb = zr; for (double z : zEdge) { zEmin = std::min(zEmin, z); zb = std::max(zb, z + (zr - za)); } shadeBy.push_back({std::min(M.base, zEmin - kWall * qh), rl, zb + 0.5, rl, 0.0, 0, {}, 0}); }
  auto shaded = [&](const double p[3], const double d[3]) {
    double pm[3] = {p[0], p[1], p[2]};
    { const double r = std::hypot(p[0], p[1]), u = std::min(1.0, std::max(0.0, (r - ra) / (rb - ra))), rr = ra + u * (rl - ra) - 1e-6; pm[0] *= rr / r; pm[1] *= rr / r; pm[2] -= (r - rr) * tanB; }
    const double b[3] = {-d[0], -d[1], -d[2]}; for (const Cone& c : shadeBy) { double tb = 1e9; if (meets(c, pm, b, tb)) return true; }
    return false;
  };
  // the direction of the light, and its disc
  const double tx = T.tX, ty = T.tY, tz = std::sqrt(std::max(1e-9, 1 - tx * tx - ty * ty)), sun = 0.5 * std::max(0.0f, B.lightSizeDeg) * M_PI / 180;
  const double D[3] = {tx, ty, tz}; double e1[3] = {tz, 0, -tx}; { const double l = std::hypot(tz, tx); e1[0] /= l; e1[2] /= l; }
  const double e2[3] = {D[1] * e1[2] - D[2] * e1[1], D[2] * e1[0] - D[0] * e1[2], D[0] * e1[1] - D[1] * e1[0]};
  // wavelengths: three a ray, anywhere in the band; a band's colour is the table's, linear between its samples
  const double nL = sp.n, span = nL;
  auto kl = [&](double f, double o[3]) { f = std::min(std::max(f, 0.0), nL - 1.0); const int i = std::min(int(f), sp.n - 2); const double a = f - i; for (int c = 0; c < 3; ++c) o[c] = (1 - a) * sp.cmf[i * 3 + c] + a * sp.cmf[(i + 1) * 3 + c]; };
  double fix[3];
  { double a[3] = {0, 0, 0}, b[3] = {0, 0, 0}; for (int i = 0; i < 600; ++i) { double o[3]; kl((i + 0.5) / 600 * span - 0.5, o); for (int c = 0; c < 3; ++c) a[c] += o[c] * span / 600; } for (int l = 0; l < sp.n; ++l) for (int c = 0; c < 3; ++c) b[c] += sp.cmf[l * 3 + c]; for (int c = 0; c < 3; ++c) fix[c] = std::fabs(a[c]) > 1e-12 ? b[c] / a[c] : 1; }
  const double band = sp.n > 1 ? double(sp.lam[sp.n - 1] - sp.lam[0]) / (sp.n - 1) : 0.0;
  const double front = 1.0 / (M_PI * double(T.R0) * T.R0) / eAxis;
  struct Dep { float x, y, c[3]; int soft; };
  std::vector<float> glint(S.glints ? np : 0, 0.0f), twin(S.glints ? np : 0, 0.0f);   // the glints and their smooth twins, apart
  std::mutex lock; std::atomic<bool> stop{false};
  const double big = bf::pictureScale(B.W);                    // above HD: more rays and a wider smoothing, so 4K is as clean as HD
  const long n0 = long(std::max(0.05f, std::min(200.0f, S.raysM)) * big * 1e6);
  for (int pass = 1; pass <= 4 && !stop; pass <<= 1) if (passes & pass) {
  const bool bevel = pass == 2, lip = pass == 4; const Model& m = lip ? Ml : bevel ? Mb : M; const Settings& Sw = lip ? Sl : S;
  // where a ray starts: a cell of the barrel's opening (the front glass's, for the lip), or of the bevel (round it x up its slope)
  const int NC = bevel ? 32 : 96; const double Re = m.r0, cw = 2 * Re / NC;
  auto inside = [&](int c) { return bevel || std::hypot((c % NC + 0.5) * cw - Re, (c / NC + 0.5) * cw - Re) < Re + cw; };
  std::vector<double> pdf(NC * NC, 0.0); { int n = 0; for (int c = 0; c < NC * NC; ++c) n += inside(c); for (int c = 0; c < NC * NC; ++c) pdf[c] = inside(c) ? 1.0 / n : 0; }
  // Every cell has its own list of rays, the same every frame; pdf only says how many of them are used, the last one by a fraction.
  // (Dealt out by the running sum of pdf, as before 2026-12-21, a hair's move of the light sent every ray to another cell: the
  // grain was new each frame and the loops and the Lip Ring shimmered.)
  auto shoot = [&](long n, int seed, bool pilot, std::vector<double>* cells) {
    double all = 0; for (double v : pdf) all += v;
    std::atomic<int> next{0}; std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&]() {
      glc::Tracer Tt = T; std::vector<Dep> dep; dep.reserve(1 << 16); std::vector<double> ce(pilot ? NC * NC : 0, 0.0); double lum[2] = {0, 0};
      auto flush = [&]() {
        std::lock_guard<std::mutex> lk(lock);
        for (const Dep& q : dep) {
          const float px = q.x - 0.5f, py = q.y - 0.5f; const int ix = int(std::floor(px)), iy = int(std::floor(py)); const float fx = px - ix, fy = py - iy;
          std::vector<float>& I = q.soft == 2 ? glint : q.soft == 3 ? twin : q.soft ? R.glow : R.loops;
          for (int k = 0; k < 4; ++k) {
            const int X = ix + (k & 1), Y = iy + (k >> 1); if (X < 0 || Y < 0 || X >= B.W || Y >= B.H) continue;
            const float wt = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy); float* o = &I[(size_t(Y) * B.W + X) * 3];
            for (int c = 0; c < 3; ++c) o[c] += wt * q.c[c];
          }
        }
        dep.clear();
      };
      for (int c; !stop && (c = next.fetch_add(1)) < NC * NC;) {
        if (aborted && c % 16 == 0 && aborted()) { stop = true; break; }
        const double nc = double(n) * pdf[c] / all; if (!(nc > 0)) continue;
        for (long i = 0; double(i) < nc; ++i) {
          Rng rng{uint64_t(seed) * 0x100000001B3ull + ((uint64_t(c) << 32) + uint64_t(i)) * 0xD1342543DE82EF95ull}; rng.u();
          Ray r; r.w = 1; r.k = 0; r.met = r.soft = false; r.nb = 0; double cell = cw * cw, n3[3], t1[3], t2[3];
          if (bevel) {
            const double ph = 2 * M_PI * (c + rng.u()) / (NC * NC), u = rng.u(), q = ra + u * (rb - ra), ex = std::cos(ph), ey = std::sin(ph);
            r.p[0] = q * ex; r.p[1] = q * ey; r.p[2] = edgeAt(ph) + u * (zr - za); cell = 2 * M_PI * q / (NC * NC) * bl;
            n3[0] = ex * bn; n3[1] = ey * bn; n3[2] = -bt; t1[0] = ex * bt; t1[1] = ey * bt; t1[2] = bn; t2[0] = -ey; t2[1] = ex; t2[2] = 0;
          } else {
            r.p[0] = (c % NC + rng.u()) * cw - Re; r.p[1] = (c / NC + rng.u()) * cw - Re; r.p[2] = m.z0;
            if (r.p[0] * r.p[0] + r.p[1] * r.p[1] > Re * Re) continue;
          }
          const double lead = r.p[2] - T.sZ[0];                // to the front vertex's plane (the hood's)
          if (B.hood > 0 && !hood.passes(r.p[0] - tx / tz * lead, r.p[1] - ty / tz * lead, tx, ty)) continue;
          const double sa = sun * std::sqrt(rng.u()), sb = 2 * M_PI * rng.u(), ca = sa * std::cos(sb), cb = sa * std::sin(sb); double l = 0;
          for (int k = 0; k < 3; ++k) { r.d[k] = D[k] + ca * e1[k] + cb * e2[k]; l += r.d[k] * r.d[k]; } l = 1 / std::sqrt(l); for (double& v : r.d) v *= l;
          if (bevel) { const double ci = -(n3[0] * r.d[0] + n3[1] * r.d[1] + n3[2] * r.d[2]); if (ci < 1e-4 || shaded(r.p, r.d)) continue; cell *= ci / r.d[2]; }   // (the light's share that meets a slanted face, per area of the front's plane)
          const double area = cell / nc * std::min(1.0, nc - double(i)) * front * span / 3; const double l0 = rng.u(); const uint64_t keep = rng.s;
          for (int k = 0; k < 3; ++k) {
            const double f = (l0 + k) / 3 * span - 0.5, fc = std::min(std::max(f, 0.0), nL - 1.0), lam = sp.lam[0] + fc * band; double o[3]; kl(f, o);
            Rng r2{keep}; Ray rk = r;
            if (bevel) { const int i0 = std::min(int(fc), T.nL - 2); const double a = fc - i0; if (!enterBevel(G1, bev, lam, (1 - a) * T.sN[i0] + a * T.sN[i0 + 1], n3, t1, t2, r2, rk, &Sw, fc / std::max(1.0, double(T.nL - 1)))) continue; }
            walk(Tt, m, Sw, lam, fc, rk, r2, 6, [&](double X, double Y, double w, double cz, int soft) {
              const float px = Tt.toPxX(float(X)), py = Tt.toPxY(float(Y)); if (!(px > -1 && py > -1 && px < B.W + 1 && py < B.H + 1)) return;
              w *= bf::irCut(B.ircut, lam, cz) * area; const double y = w * o[1] * fix[1]; if (soft != 2) lum[soft ? 1 : 0] += y;   // (the shares: smooth)
              if (pilot) { ce[c] += std::max(0.0, double(w)); return; }
              Dep q{px, py, {0, 0, 0}, soft}; for (int h = 0; h < 3; ++h) q.c[h] = float(w * o[h] * fix[h] * wb[h] * B.light[h]); dep.push_back(q); if (dep.size() >= (1u << 16)) flush();
            });
          }
        }
      }
      if (!pilot) flush();
      std::lock_guard<std::mutex> lk(lock); if (pilot) for (int c = 0; c < NC * NC; ++c) (*cells)[c] += ce[c] * pdf[c]; else { R.loopShare += lum[0]; R.glowShare += lum[1]; }
    });
    for (auto& t : pool) t.join();
  };
  const long n = bevel ? n0 / 2 : n0; std::vector<double> cells(NC * NC, 0.0);
  shoot(std::max(200000L, n / 8), 7001 + S.seed, true, &cells);
  if (stop) break;
  double tot = 0; std::vector<double> c2(NC * NC, 0.0);       // where the light that arrives came in, with a cell's margin
  for (double& v : cells) v = std::sqrt(v);
  for (int y = 0; y < NC; ++y) for (int x = 0; x < NC; ++x) { double& o = c2[y * NC + x]; for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) if (y + j >= 0 && y + j < NC && x + i >= 0 && x + i < NC) o = std::max(o, cells[(y + j) * NC + x + i]); tot += o; }
  if (tot > 0) {
    int ni = 0; for (int c = 0; c < NC * NC; ++c) ni += inside(c);
    double s = 0; for (int c = 0; c < NC * NC; ++c) s += pdf[c] = inside(c) ? 0.12 / ni + 0.88 * c2[c] / tot : 0; for (double& v : pdf) v /= s;
    shoot(n, 1 + S.seed, false, nullptr);
  }
  }
  // ---- the soft white as tool marks (Settings::glints): every facet of the bezel and of the bevel, one ray from the light each
  // at a few wavelengths, at the light it catches. Counted from random rays (2026-12-17) a facet's glint was as bright as the
  // rays that happened to land on it, and they changed as the light moved: the texture kept 0.14-0.43 of itself over 0.4 % of
  // the frame and flickered. These are the same facets every frame, each glint sliding with the light as a real one does.
  if (S.glints && !stop && (passes & 3)) {
    struct Row { bool bevel; int cone; int64_t ia; };
    const double fu = std::max(1e-3, S.facetUm * 1e-3), fa = std::max(1e-3, S.facetAcrossUm * 1e-3), fg = std::max(1e-3, S.grindFacetUm * 1e-3);
    std::vector<Row> rows;
    if (passes & 1) for (int c = 0; c < int(M.gap[0].size()); ++c) {
      const Cone& k = M.gap[0][c]; if (k.spec <= 0) continue;
      const double l = std::hypot(k.z1 - k.z0, k.r1 - k.r0); for (int64_t ia = 0; double(ia) * fa < l; ++ia) rows.push_back({false, c, ia});
    }
    if ((passes & 2) && bt > 1e-3) for (int64_t ia = int64_t(std::floor(ra / bt / fg)); ia <= int64_t(std::floor(rb / bt / fg)); ++ia) rows.push_back({true, 0, ia});
    constexpr int nW = 3;                                      // wavelengths a facet (anywhere in the band, its own offset)
    std::atomic<size_t> nextRow{0}; std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&]() {
      glc::Tracer Tt = T; std::vector<Dep> dep; dep.reserve(1 << 15);
      auto flush = [&]() {
        std::lock_guard<std::mutex> lk(lock);
        for (const Dep& q : dep) {
          const float px = q.x - 0.5f, py = q.y - 0.5f; const int ix = int(std::floor(px)), iy = int(std::floor(py)); const float fx = px - ix, fy = py - iy;
          for (int k = 0; k < 4; ++k) {
            const int X = ix + (k & 1), Y = iy + (k >> 1); if (X < 0 || Y < 0 || X >= B.W || Y >= B.H) continue;
            const float wt = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy); float* o = &glint[(size_t(Y) * B.W + X) * 3];
            for (int c = 0; c < 3; ++c) o[c] += wt * q.c[c];
          }
        }
        dep.clear();
      };
      for (size_t ri; !stop && (ri = nextRow.fetch_add(1)) < rows.size();) {
        if (aborted && aborted()) { stop = true; break; }
        const Row& w0 = rows[ri]; const Cone& cn = w0.bevel ? bev : M.gap[0][w0.cone]; const Model& mdl = w0.bevel ? Mb : M;
        const double dz = cn.z1 - cn.z0, dr = cn.r1 - cn.r0, l = std::hypot(dz, dr), fm = w0.bevel ? fg : fu;
        double q, zc = 0, u = 0;
        if (w0.bevel) { q = (double(w0.ia) + 0.5) * fm * bt; if (q < ra || q > rb) continue; u = (q - ra) / (rb - ra); }
        else { const double up = (double(w0.ia) + 0.5) * fa; if (up > l) continue; q = cn.r0 + up * dr / l; zc = cn.z0 + up * dz / l; }
        if (q < 1e-3) continue;
        const int64_t i0 = int64_t(std::floor(-M_PI * q / fm)), i1 = int64_t(std::floor(M_PI * q / fm));
        for (int64_t ib = i0; ib <= i1; ++ib) {
          const double ph = (double(ib) + 0.5) * fm / q, ex = std::cos(ph), ey = std::sin(ph);
          const double P[3] = {q * ex, q * ey, w0.bevel ? edgeAt(ph) + u * (zr - za) : zc};
          Rng h{uint64_t(w0.bevel ? 7 : cn.seed + 1) * 0x9E3779B97F4A7C15ull ^ uint64_t(w0.ia) * 0xC2B2AE3D27D4EB4Full ^ uint64_t(ib) * 0x165667B19E3779F9ull ^ uint64_t(S.seed + 3) * 0xD6E8FEB86659FD93ull};
          for (int k = 0; k < nW; ++k) {
            double d[3]; { const double sa = sun * std::sqrt(h.u()), sb = 2 * M_PI * h.u(), ca = sa * std::cos(sb), cb = sa * std::sin(sb); double ll = 0;
              for (int i = 0; i < 3; ++i) { d[i] = D[i] + ca * e1[i] + cb * e2[i]; ll += d[i] * d[i]; } ll = 1 / std::sqrt(ll); for (double& v : d) v *= ll; }
            if (d[2] < 1e-6) continue;
            const double f = (k + h.u()) / nW * span - 0.5, fc = std::min(std::max(f, 0.0), nL - 1.0), lam = sp.lam[0] + fc * band, fpos = fc / std::max(1.0, nL - 1.0);
            double o[3]; kl(f, o);
            Ray rk; rk.k = 0; rk.met = false; rk.soft = false; rk.nb = 0; rk.gl = 0; rk.w = 1; double area;
            if (w0.bevel) {                                    // the grind's facet: lit unless the hood is in the way (as the random rays)
              const double lead = P[2] - T.sZ[0];
              if (B.hood > 0 && !hood.passes(P[0] - tx / tz * lead, P[1] - ty / tz * lead, tx, ty)) continue;
              const double n3[3] = {ex * bn, ey * bn, -bt}, t1[3] = {ex * bt, ey * bt, bn}, t2[3] = {-ey, ex, 0};
              const double ci = -(n3[0] * d[0] + n3[1] * d[1] + n3[2] * d[2]); if (ci < 1e-4 || shaded(P, d)) continue;
              area = fm * fm * ci / d[2];
              for (int i = 0; i < 3; ++i) { rk.p[i] = P[i]; rk.d[i] = d[i]; }
              const int i0l = std::min(int(fc), T.nL - 2); const double al = fc - i0l;
              if (!enterBevel(G1, bev, lam, (1 - al) * T.sN[i0l] + al * T.sN[i0l + 1], n3, t1, t2, h, rk, &S, fpos, true)) continue;
            } else {                                           // the bezel's facet: in through the barrel's opening, nothing in the way
              const double t0 = (P[2] - M.z0) / d[2]; if (t0 <= 0) continue;
              const double p0[3] = {P[0] - t0 * d[0], P[1] - t0 * d[1], M.z0};
              if (p0[0] * p0[0] + p0[1] * p0[1] > M.r0 * M.r0) continue;
              const double lead = p0[2] - T.sZ[0];
              if (B.hood > 0 && !hood.passes(p0[0] - tx / tz * lead, p0[1] - ty / tz * lead, tx, ty)) continue;
              double tb = t0 * (1 - 1e-7); bool hidden = false; for (const Cone& c2 : M.gap[0]) if (meets(c2, p0, d, tb)) { hidden = true; break; }
              if (hidden) continue;
              const double N[3] = {-ex * dz / l, -ey * dz / l, dr / l}, t2[3] = {-ey, ex, 0}, g2 = streakAt(cn, P[0], P[1]);
              double m0[3], ml = 0; for (int i = 0; i < 3; ++i) { m0[i] = N[i] + g2 * t2[i]; ml += m0[i] * m0[i]; } ml = 1 / std::sqrt(ml); for (double& v : m0) v *= ml;
              const double ci0 = -(m0[0] * d[0] + m0[1] * d[1] + m0[2] * d[2]); if (ci0 < 1e-5) continue;
              const double y = 4 * M_PI * S.satinUm * 1e-3 * ci0 / (lam * 1e-6);
              double w = 1 - std::exp(-y * y), mm[3], fp; facetNormal(cn, S, w0.ia, ib, q, lam, fpos, w, mm, fp);
              const double ci = -(mm[0] * d[0] + mm[1] * d[1] + mm[2] * d[2]); if (ci <= 1e-5) continue;
              for (int i = 0; i < 3; ++i) rk.d[i] = d[i] + 2 * ci * mm[i];
              if (rk.d[0] * N[0] + rk.d[1] * N[1] + rk.d[2] * N[2] <= 0) continue;
              w *= (0.045 + 0.955 * std::pow(1 - ci, 5)) * cn.spec; if (!cn.rf.empty()) w *= reflAt(cn, P[0], P[1]);
              for (int i = 0; i < 3; ++i) rk.p[i] = P[i] + 1e-4 * rk.d[i];
              rk.w = w; rk.met = true; rk.soft = true; rk.nb = 1; rk.gl = 1; area = fu * fa * ci0 / d[2];
            }
            area *= front * span / nW;
            walk(Tt, mdl, S, lam, fc, rk, h, 6, [&](double X, double Y, double w, double cz, int) {
              const float px = Tt.toPxX(float(X)), py = Tt.toPxY(float(Y)); if (!(px > -1 && py > -1 && px < B.W + 1 && py < B.H + 1)) return;
              w *= bf::irCut(B.ircut, lam, cz) * area;
              Dep q{px, py, {0, 0, 0}, 2}; for (int c = 0; c < 3; ++c) q.c[c] = float(w * o[c] * fix[c] * wb[c] * B.light[c]); dep.push_back(q);
            });
          }
          if (dep.size() >= (1u << 15)) flush();
        }
      }
      flush();
    });
    for (auto& t : pool) t.join();
  }
  if (stop) { err = "aborted"; return false; }
  const float sharpPx = float(S.smoothPx * std::sqrt(big)), softPx = float(S.smoothPx * kGlowSmooth * big);
  bf::gaussBlur(R.loops, B.W, B.H, sharpPx, threads); bf::gaussBlur(R.glow, B.W, B.H, softPx, threads);
  if (S.glints) {                                               // the glints keep their own size (not smeared as the glow)
    bf::gaussBlur(twin, B.W, B.H, softPx, threads); bf::gaussBlur(glint, B.W, B.H, S.glintSmoothPx > 0 ? S.glintSmoothPx : sharpPx, threads);
    R.marks.resize(np); for (size_t i = 0; i < np; ++i) { R.glow[i] += twin[i]; R.marks[i] = glint[i] - twin[i]; }
  }
  R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace gll
