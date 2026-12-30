// GhostLight's matte box / barn door flare: flat walls IN FRONT of the lens -- a matte box and its flags, barn doors, top and bottom
// flags -- lit by the light and seen by the lens out of focus, in the band of the frame where they cut part of each pixel's
// beam: rectangles of rainbow at the frame's sides that move
// with the light, and bright out-of-focus bars at the edges (barn doors).
//
//  * The walls are placed from the lens's own beams, so a preset fits any lens: `reach` says how far into the frame they
//    cut -- the wall's front edge sits where the beam of the pixel (1 - reach) of the way from the centre to the frame's
//    edge passes. A matte box's front plate has the same opening; its flags run on from its front edges, opened out along
//    the frame edge's rays (they keep steep light off the inside: without them a light past ~55 deg leaves a bright strip
//    by the box's front edge). Barn doors: the box just clears the frame and the
//    doors' tips reach in; flags: the same, top and bottom.
//  * Each wall reflects as a black finish does (gl_loops.h's metal): the part that is smooth at this angle and wavelength
//    mirrors (Schlick, black paint R0 0.045), machining marks split it into grating orders (the moving rainbows); the rest
//    scatters into a rough lobe round the mirror direction; a matte share scatters as Lambert (flocking: 0.5 %).
//  * `streaks` rules the soft share with long grooves, as a cutter leaves them, the same all over a wall. Their pattern is one of
//    directions, and a lens focused far away turns a direction into a place: so the wall is a blur but its rainbows are sharp,
//    running right across it: thin lines at the light's own height (its place across, on the top and bottom walls), hairlines and
//    broad colours filling the rest. Its light is only moved about, not added to.
//  * `marks` gathers the soft share into tool marks (gl_glints.h): a few hundred small cuts, each an out-of-focus disc with its
//    own rainbow cells sliding through it. Same light, same walls; 0 keeps the smooth glow.
//  * Rays start on the walls (by area) from the light, bounce up to 4 times inside the box, then go through the real lens
//    with gl_loops.h's walk() (the same glass, iris, focus, coatings and units as the ghosts). The same rays every frame
//    (coherent): the noise stays put on the walls instead of boiling in a pan.
#pragma once
#include "gl_glints.h"
#include "gl_loops.h"
#include <array>

namespace glw {

enum Kind { kMatteBox = 0, kBarnDoors = 1, kFlags = 2 };
enum FinishId { kFlocked = 0, kSatin = 1, kGloss = 2, kMachined = 3, kMachinedAcross = 4 };
static const char* const kWallKinds[] = {"matte box", "barn doors (left and right, swung in)", "flags (top and bottom, swung in)", nullptr};
static const char* const kWallFinishes[] = {"flocked black", "satin black", "gloss black", "machined: marks along the walls",
                                            "machined: marks across the walls", nullptr};

// a black finish: satin (rms um) and its lobes (deg, up the wall / across it), the smooth share's spread (deg), machining
// marks (depth, pitch um; 0 none), which way they run (0 along the wall toward the lens: they spread light across it; 1
// across it), orders kept, their fall-off, the Lambert share, the mirror's strength, the marks' pitch spread
struct Finish { double satin, lobe, lobeT, rough, roughT, mDepth, mPitch; int mDir, orders; double nose, albedo, spec, irreg = 0.35; };
inline Finish finish(int id) {
  switch (id) {
    case kSatin: return {0.30, 6.0, 6.0, 0.05, 0.05, 0.0, 150, 1, 8, 2.5, 0.03, 1.0};              // flat black paint / anodising
    case kGloss: return {0.05, 3.0, 3.0, 0.02, 0.02, 0.0, 150, 1, 8, 2.5, 0.02, 1.0};              // gloss paint: sharper copies
    case kMachined: return {0.15, 4.0, 1.0, 0.05, 0.05, 1.0, 25, 0, 16, 5.0, 0.005, 1.0};           // anodised, milled along the wall
    case kMachinedAcross: return {0.15, 4.0, 1.0, 0.05, 0.05, 1.0, 25, 1, 16, 5.0, 0.005, 1.0};     // ... across it (a fly cutter)
    default: return {0.30, 6.0, 6.0, 0.05, 0.05, 0.0, 150, 1, 8, 2.5, 0.005, 1.0};                  // flocked: satin black, 0.5 % matte
  }
}

// what the knobs set
struct Shape {
  int kind = kMatteBox;
  float depth = 150.0f;        // the box: from the front glass to its front, mm
  float reach = 0.3f;          // how far into the frame the walls (barn doors: their tips) cut: 0 just clear, 0.5 half way in
  float flags = 100.0f;        // a matte box's flags / the doors' length, mm (0: a bare box)
  int finish = kFlocked;
  float open = 8.0f;           // a matte box's walls opening outward, away from the lens, deg (0 parallel, < 0 leaning in). A light at x lands its copy
                               // on the far wall at -x (plus 2 x open): parallel walls show it only with the light near the frame's
                               // edge, opened ones with the light near the middle (and fade as it leaves), ones leaning in with it outside
};

// generic presets, not tied to a lens (the user, 2026-12-17: "generic presets for barn doors and mattebox for multiple
// focal lengths ... 24mm to 150mm"): the walls are placed from whatever lens is loaded
struct Preset { const char* name; Shape s; };
static const Preset kPresets[] = {
    {"matte box, wide lens (24-35 mm)", {kMatteBox, 100.0f, 0.20f, 60.0f, kFlocked, 9.0f}},
    {"matte box, normal lens (40-65 mm)", {kMatteBox, 150.0f, 0.30f, 100.0f, kFlocked, 8.0f}},
    {"matte box, long lens (75-150 mm)", {kMatteBox, 200.0f, 0.40f, 150.0f, kFlocked, 5.0f}},
    {"barn doors, wide lens, opened out (24-35 mm)", {kBarnDoors, 150.0f, 0.25f, 120.0f, kSatin}},
    {"barn doors, normal lens (40-65 mm)", {kBarnDoors, 150.0f, 0.35f, 120.0f, kSatin}},
    {"barn doors, long lens, closed in (75-150 mm)", {kBarnDoors, 150.0f, 0.45f, 120.0f, kSatin}},
    {"flags, top and bottom", {kFlags, 150.0f, 0.25f, 120.0f, kSatin}},
    {"matte box, machined walls (rainbows)", {kMatteBox, 150.0f, 0.30f, 100.0f, kMachined, 8.0f}},
    {"matte box, lathe-cut walls (rainbow copies)", {kMatteBox, 150.0f, 0.30f, 100.0f, kMachinedAcross, 8.0f}},
    {"matte box, gloss black walls", {kMatteBox, 150.0f, 0.30f, 100.0f, kGloss, 8.0f}},
    {"matte box, opened walls, side streaks", {kMatteBox, 100.0f, 0.36f, 60.0f, kMachinedAcross, 9.0f}},
    {"matte box, opened walls, soft sides", {kMatteBox, 150.0f, 0.38f, 100.0f, kSatin, 6.0f}},
    {"matte box, opened walls, narrow bands (wide lens)", {kMatteBox, 100.0f, 0.14f, 60.0f, kFlocked, 10.0f}},
    {"matte box, walls leaning in (lit from outside the frame)", {kMatteBox, 150.0f, 0.38f, 100.0f, kSatin, -7.0f}},
};
constexpr int kNumPresets = int(sizeof(kPresets) / sizeof(kPresets[0]));
inline const char* const* presetMenu() {
  static const char* m[kNumPresets + 2] = {"custom"};
  for (int i = 0; i < kNumPresets; ++i) m[i + 1] = kPresets[i].name;
  m[kNumPresets + 1] = nullptr;
  return m;
}

struct Quad { double c[4][3], n[3], t1[3], t2[3]; };
struct Box { std::vector<Quad> q; double zLens = 0; bool plate = false; double pz = 0, pX = 0, pY = 0; Finish fin = finish(kFlocked); };

inline void norm3(double* v) { const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); if (l > 0) for (int i = 0; i < 3; ++i) v[i] /= l; }
inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// a quad from its corners, its normal turned to `inward`; t1 along the wall toward the lens (its profile), t2 = n x t1
inline Quad makeQuad(const std::array<std::array<double, 3>, 4>& c, const double inward[3]) {
  Quad q; for (int k = 0; k < 4; ++k) for (int i = 0; i < 3; ++i) q.c[k][i] = c[k][i];
  const double u[3] = {c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]}, w[3] = {c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]};
  q.n[0] = u[1] * w[2] - u[2] * w[1]; q.n[1] = u[2] * w[0] - u[0] * w[2]; q.n[2] = u[0] * w[1] - u[1] * w[0]; norm3(q.n);
  if (dot3(q.n, inward) < 0) for (double& v : q.n) v = -v;
  const double z[3] = {0, 0, 1}, a = dot3(z, q.n);
  for (int i = 0; i < 3; ++i) q.t1[i] = z[i] - a * q.n[i];
  if (dot3(q.t1, q.t1) < 1e-8) { q.t1[0] = 1; q.t1[1] = 0; q.t1[2] = 0; }
  norm3(q.t1);
  q.t2[0] = q.n[1] * q.t1[2] - q.n[2] * q.t1[1]; q.t2[1] = q.n[2] * q.t1[0] - q.n[0] * q.t1[2]; q.t2[2] = q.n[0] * q.t1[1] - q.n[1] * q.t1[0];
  return q;
}

// the nearest quad along a ray (t < tb), or -1; front: met on its lit side
inline int hitQuad(const Box& B, const double* p, const double* d, double& tb, bool& front) {
  int best = -1;
  for (size_t i = 0; i < B.q.size(); ++i) {
    const Quad& q = B.q[i]; const double dn = dot3(d, q.n); if (std::fabs(dn) < 1e-12) continue;
    const double w[3] = {q.c[0][0] - p[0], q.c[0][1] - p[1], q.c[0][2] - p[2]}; const double t = dot3(w, q.n) / dn;
    if (t <= 1e-6 || t >= tb) continue;
    const double h[3] = {p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]};
    bool in = true;
    for (int e = 0; e < 4 && in; ++e) {             // convex: h on the inner side of every edge
      const double* a = q.c[e]; const double* b = q.c[(e + 1) % 4]; const double* a2 = q.c[(e + 2) % 4];
      const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ah[3] = {h[0] - a[0], h[1] - a[1], h[2] - a[2]}, ac[3] = {a2[0] - a[0], a2[1] - a[1], a2[2] - a[2]};
      const double cr[3] = {ab[1] * ah[2] - ab[2] * ah[1], ab[2] * ah[0] - ab[0] * ah[2], ab[0] * ah[1] - ab[1] * ah[0]};
      const double cr2[3] = {ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]};
      if (dot3(cr, cr2) < -1e-12) in = false;
    }
    if (!in) continue;
    tb = t; best = int(i); front = dn < 0;
  }
  return best;
}

// one bounce off quad q at P: the new direction and weight; kind 0 the mirror (order 0), 1 a rainbow order, 2 soft. The
// Lambert share is aimed at the front glass (zG, radius rG), weighted (cosine sampling finds almost none of the rays a
// barn door's tip sends into the frame: a tiny solid angle)
inline bool bounce(const Quad& q, const Finish& F, double lam, gll::Rng& rng, double* d, double& w, int& kind, const double* P, double zG, double rG) {
  const double ci0 = -dot3(d, q.n); if (ci0 < 1e-6) return false;
  const double fr = (0.045 + 0.955 * std::pow(1 - ci0, 5)) * F.spec, wd = F.albedo * (1 - fr);
  if (rng.u() * (fr + wd) < wd) {
    const double rr = rG * std::sqrt(rng.u()), aa = 2 * M_PI * rng.u();
    double v[3] = {rr * std::cos(aa) - P[0], rr * std::sin(aa) - P[1], zG - P[2]}; const double L2 = dot3(v, v); norm3(v);
    const double cw = dot3(v, q.n), cg = v[2]; if (cw <= 0 || cg <= 0) return false;
    for (int i = 0; i < 3; ++i) d[i] = v[i];
    w *= (fr + wd) * cw * cg * (M_PI * rG * rG) / (M_PI * L2); kind = 2; return true;
  }
  w *= fr + wd;
  const double y = 4 * M_PI * F.satin * 1e-3 * ci0 / (lam * 1e-6); const bool lobe = rng.u() >= std::exp(-y * y);
  const double sg = std::tan((lobe ? F.lobe : F.rough) * M_PI / 180), sgt = std::tan((lobe ? F.lobeT : F.roughT) * M_PI / 180);
  double mm[3], ci = 0; bool ok = false;
  for (int tr = 0; tr < 40 && !ok; ++tr) {
    const double a = sg * rng.g(), b = sgt * rng.g();
    for (int i = 0; i < 3; ++i) mm[i] = q.n[i] + a * q.t1[i] + b * q.t2[i];
    norm3(mm); ci = -dot3(mm, d); ok = ci > 1e-6;
  }
  if (!ok) return false;
  double o[3]; for (int i = 0; i < 3; ++i) o[i] = d[i] + 2 * ci * mm[i];
  if (dot3(o, q.n) <= 0) return false;
  kind = lobe ? 2 : 0;
  if (!lobe && F.mDepth > 0) {                     // the marks: a saw tooth, its orders by its blaze (gl_loops.h's)
    const double* g = F.mDir == 0 ? q.t2 : q.t1;
    double a1[3]; const double dt = dot3(g, mm); for (int i = 0; i < 3; ++i) a1[i] = g[i] - dt * mm[i]; norm3(a1);
    const double a2[3] = {mm[1] * a1[2] - mm[2] * a1[1], mm[2] * a1[0] - mm[0] * a1[2], mm[0] * a1[1] - mm[1] * a1[0]};
    const int M = std::max(1, std::min(gll::kMaxOrder, F.orders)); const double nose = std::max(0.5, F.nose);
    const double pitch = F.mPitch * std::exp(F.irreg * rng.g()), gr = lam * 1e-3 / std::max(2.0, pitch), U = dot3(o, a1), V = dot3(o, a2);
    double e[2 * gll::kMaxOrder + 1], tot = 0; const double ph = 2 * F.mDepth * 1e-3 * ci / (lam * 1e-6);
    for (int k = -M; k <= M; ++k) {
      double E = 0; const double a = U + k * gr;
      if (1 - a * a - V * V > 0) { const double z = k - ph, sc = std::fabs(z) < 1e-9 ? 1 : std::sin(M_PI * z) / (M_PI * z); E = sc * sc * std::exp(-(k / nose) * (k / nose)); if (k) { const double gg = std::min(1.0, ci / 0.04); E *= gg * gg; } }
      e[k + gll::kMaxOrder] = E; tot += E;
    }
    if (!(tot > 1e-12)) return false;
    double z = rng.u() * tot; int k = -M; for (; k < M; ++k) { z -= e[k + gll::kMaxOrder]; if (z < 0) break; }
    const double a = U + k * gr, w2 = 1 - a * a - V * V; if (w2 <= 0) return false;
    for (int i = 0; i < 3; ++i) o[i] = a1[i] * a + a2[i] * V + mm[i] * std::sqrt(w2);
    w *= tot; if (k) kind = 1;
    if (dot3(o, q.n) <= 0) return false;
  }
  for (int i = 0; i < 3; ++i) d[i] = o[i];
  return true;
}

// ---- placing the walls from the lens's beams

// the front glass's most forward point over its clear aperture: where the walls end and rays are handed to the lens (a
// front cylinder bulges ahead of its rim along one axis: handing over at the rim's depth lost the frame's outer tenth)
inline double frontZ(glc::Tracer& T) {
  double zv = std::min(double(T.sZ[0]), gll::edgeZ(T, 0, T.sSA[0]));
  for (int i = 0; i <= 40; ++i) for (int j = 0; j <= 40; ++j) {
    const float x = (2.0f * i / 40 - 1) * T.sSA[0], y = (2.0f * j / 40 - 1) * T.sSA[0]; if (x * x + y * y > T.sSA[0] * T.sSA[0]) continue;
    float pp[3] = {x, y, T.sZ[0] - 300.0f}, dd[3] = {0, 0, 1}, hh[3], nn[3];
    if (T.isect(0, pp, dd, hh, nn) != 0) zv = std::min(zv, double(hh[2]));
  }
  return zv;
}

// how far out (frame fraction from the centre, 0.5 .. 1) the lens lands any light, across and up: a lens whose own rims
// cut the frame's edge (40B: 0.89 across) has no beam there to place a wall by
inline std::array<double, 2> visibleEdge(glc::Tracer& T, double zv, int W, int H, float halfX) {
  gll::Settings S1; S1.metal = gll::kBezel; S1.streakDeg = 0; gll::Model M1 = gll::model(S1, T); for (auto& gp : M1.gap) gp.clear();
  std::array<double, 2> best{0.5, 0.5}; const int G = 24; const auto sl1 = glc::hoodEdgeSlopes(T, halfX, halfX * H / W);
  for (int ax = 0; ax < 2; ++ax) for (int si = 0; si <= 60; ++si) {
    const double sl = si / 50.0 * 1.6 * (ax ? std::max(0.05, double(sl1[1])) : std::max(0.05, double(sl1[0])));
    for (int i = 0; i < G; ++i) for (int j = 0; j < G; ++j) {
      const double u = (2 * (i + 0.5) / G - 1) * T.R0, v = (2 * (j + 0.5) / G - 1) * T.R0; if (u * u + v * v > double(T.R0) * T.R0) continue;
      double d[3] = {ax ? 0.0 : sl, ax ? sl : 0.0, 1}; norm3(d);
      gll::Ray r; r.p[0] = u; r.p[1] = v; r.p[2] = zv - 0.05; for (int c = 0; c < 3; ++c) r.d[c] = d[c]; r.w = 1; r.k = 0; r.met = true; r.soft = false; r.nb = 0; gll::Rng rg{5};
      gll::walk(T, M1, S1, 550, double(T.nL / 2), r, rg, 1, [&](double X, double Y, double, double, int) {
        const double fx = T.toPxX(float(X)) / W, fy = T.toPxY(float(Y)) / H;
        if (fx >= 0 && fx <= 1 && fy >= 0 && fy <= 1) { best[0] = std::max(best[0], std::fabs(fx - 0.5) + 0.5); best[1] = std::max(best[1], std::fabs(fy - 0.5) + 0.5); } });
    }
  }
  return best;
}

// the direct beam of the pixel u of the way from the centre to the visible edge, across (axis 0) or up (1): its direction
// and its box on the front glass {tX, tY, x0, y0, x1, y1}
inline std::array<double, 6> pixelBeam(const glc::Tracer& T0, double u, int axis, const std::array<double, 2>& vis, int W, int H) {
  glc::Tracer A = T0; const double f = 0.5 + u * (vis[axis] - 0.5);
  A.lightX = float(axis == 0 ? f * W : 0.5 * W); A.lightY = float(axis == 0 ? 0.5 * H : f * H); A.init();
  return {A.tX, A.tY, A.pbox[0], A.pbox[1], A.pbox[2], A.pbox[3]};
}
// how far from the axis that beam gets D mm in front of the front glass (toward the light)
inline double beamReach(const std::array<double, 6>& b, double D, int axis) {
  const double tz = std::sqrt(std::max(1e-9, 1 - b[0] * b[0] - b[1] * b[1]));
  if (axis == 0) return std::max(std::fabs(b[2] - D * b[0] / tz), std::fabs(b[4] - D * b[0] / tz));
  return std::max(std::fabs(b[3] - D * b[1] / tz), std::fabs(b[5] - D * b[1] / tz));
}

// the walls in tracer coordinates (z toward the sensor), for the lens in T0 WIDE OPEN, focused far (its frame W x H, film back
// half width halfX): a matte box doesn't move with the iris -- stopping down narrows the beams and the band slides out
inline Box build(const glc::Tracer& T0, const Shape& s, int W, int H, float halfX) {
  glc::Tracer T = T0; T.lightX = 0.5f * W; T.lightY = 0.5f * H; T.init();
  Box B; B.fin = finish(s.finish);
  const double zv = frontZ(T), R0 = T.R0, D = std::max(10.0, double(s.depth)), zL = zv - 0.05, zF = zL - D;
  const auto sl = glc::hoodEdgeSlopes(T, halfX, halfX * H / W); const double sx = sl[0], sy = sl[1];
  const auto vis = visibleEdge(T, zv, W, H, halfX);
  const double reach = std::max(0.0, std::min(0.8, double(s.reach))), clear = 0.05;     // (a wall that must stay out of the frame: 0.05 rad clear)
  const bool box = s.kind == kMatteBox;
  // the box's front opening: where the beam of the pixel (1 - reach) of the way out passes D in front (or just clear)
  auto opening = [&](double u, int ax) { return u >= 0.999 ? R0 + D * std::tan(std::atan(ax ? sy : sx) + clear) : beamReach(pixelBeam(T, u, ax, vis, W, H), D, ax); };
  const double Af = box || s.kind == kFlags ? opening(box ? 1 - reach : 1.0, 0) : opening(0.95, 0);
  const double Bf = box || s.kind == kBarnDoors ? opening(box ? 1 - reach : 1.0, 1) : opening(0.95, 1);
  const char* sides = box ? "rltb" : s.kind == kBarnDoors ? "rl" : "tb";
  // the walls' opening angle, kept under the slope of the beam that meets their front edge (past it no beam would touch them)
  double ta[2] = {0, 0};
  if (box && s.open < 0) ta[0] = ta[1] = std::tan(std::max(-20.0, double(s.open)) * M_PI / 180);      // leaning in toward the front
  if (box && s.open > 0) for (int ax = 0; ax < 2; ++ax) {
    const auto b = pixelBeam(T, std::min(0.999, 1 - reach), ax, vis, W, H); const double sl = std::fabs(b[ax]) / std::sqrt(std::max(1e-9, 1 - b[0] * b[0] - b[1] * b[1]));
    ta[ax] = std::tan(std::min(double(s.open) * M_PI / 180, 0.9 * std::atan(sl)));
  }
  // half widths z away from the lens; an opened wall starts where it clears the front glass
  auto wide = [&](int ax, double z) { return (ax ? Bf : Af) - (z - zF) * ta[ax]; };
  auto start = [&](int ax) { const double A0 = ax ? Bf : Af, lo = std::min(A0, R0); return ta[ax] > 1e-9 ? std::min(zL, zF + (A0 - lo) / ta[ax]) : zL; };
  for (const char* p = sides; *p; ++p) {
    const bool rl = *p == 'r' || *p == 'l'; const double sg = (*p == 'r' || *p == 't') ? 1 : -1;
    const double in[3] = {rl ? -sg : 0.0, rl ? 0.0 : -sg, 0.0};
    // the wall itself, from the lens to the box's front
    const double zS = start(rl ? 0 : 1), a = wide(0, zS), b = wide(1, zS);
    if (zS > zF + 1) {
      if (rl) B.q.push_back(makeQuad({{{sg * a, -b, zS}, {sg * a, b, zS}, {sg * Af, Bf, zF}, {sg * Af, -Bf, zF}}}, in));
      else B.q.push_back(makeQuad({{{-a, sg * b, zS}, {a, sg * b, zS}, {Af, sg * Bf, zF}, {-Af, sg * Bf, zF}}}, in));
    }
    // its flag / door, from the box's front edge on
    double ext = std::max(0.0, double(s.flags)), tilt = 0;
    if (ext <= 0) continue;
    const double A0 = rl ? Af : Bf;
    if (box) tilt = -std::atan(1.05 * (rl ? sx : sy));                  // a matte box's flags: opened out along the frame edge's rays
    else {                                                               // doors: their tips where the beam of the pixel (1 - reach) of the way out passes
      const double ez = ext * 0.98, tip = beamReach(pixelBeam(T, 1 - reach, rl ? 0 : 1, vis, W, H), D + ez, rl ? 0 : 1);
      tilt = -std::atan2(tip - A0, ez); ext = std::hypot(tip - A0, ez);
    }
    const double a2 = A0 - ext * std::sin(tilt), z2 = zF - ext * std::cos(tilt);
    if (rl) B.q.push_back(makeQuad({{{sg * Af, -Bf, zF}, {sg * Af, Bf, zF}, {sg * a2, Bf, z2}, {sg * a2, -Bf, z2}}}, in));
    else B.q.push_back(makeQuad({{{-Af, sg * Bf, zF}, {Af, sg * Bf, zF}, {Af, sg * a2, z2}, {-Af, sg * a2, z2}}}, in));
  }
  B.zLens = zL;
  if (box) { B.plate = true; B.pz = zF; B.pX = Af; B.pY = Bf; }
  return B;
}

// ---- the render

struct Settings {
  bf::Settings b;              // the light, lens, iris, coatings, format and IR cut (as gl_loops.h's)
  float focusMm = 0.0f;        // where the lens is focused, mm (0: infinity)
  float lightDistMm = 0.0f;    // the light's distance from the front vertex, mm (0: infinity, as the node's)
  Shape shape;
  float raysM = 16.0f;         // rays on the walls, millions (each at three wavelengths)
  float smoothPx = 2.5f;       // sampling noise, Gaussian sigma in pixels (the soft share takes 3x)
  int seed = 0;
  float streaks = 0.0f;        // 0: the walls' soft light plain, 1: ruled with rainbows that run right across the walls
  float marks = 0.0f;          // 0: the walls' soft light smooth, 1: gathered into tool marks
  int markCount = 1500;        // marks on all the walls together
  float markSize = 25.0f;      // how far a mark's grooves spread, um (smaller: broader, softer rainbows)
  int markSeed = 0;            // (the streaks' too)
};
struct Result { int W = 0, H = 0; std::vector<float> rgb; double share = 0; };   // share: of the direct beam, the green channel's

// the lens's tracer, as gl_loops.h fills it
inline void tracer(const glc::LensData& L, const Settings& S, const glc::SpectralTable& sp, glc::Tracer& T) {
  const bf::Settings& B = S.b; glc::Settings G;
  G.W = B.W; G.H = B.H; G.halfX = B.halfX; G.lightX = B.lightX; G.lightY = B.lightY;
  G.fno = B.fno; G.blades = B.blades; G.irisRotDeg = B.rotDeg; G.clearStop = B.clearStop;
  G.bladeCurve = std::max(0.0f, std::min(1.0f, B.bladeCurve)); G.bladeWear = std::max(0.0f, std::min(1.0f, B.bladeWear));
  G.bladeSeed = std::max(0, std::min(10, B.bladeSeed)); G.nL = sp.n; G.space = B.space; G.maxGhosts = 1; G.focusMm = S.focusMm; G.lightDistMm = S.lightDistMm;
  G.coat.preset = std::max(0, std::min(8, B.coatPreset)); G.coat.seed = std::max(0, std::min(10, B.coatSeed));
  glc::fillCommon(T, L, sp, G); T.init();
}
// the lens the walls are placed by: wide open and focused far (the box stays put when the iris or the focus moves)
inline Box place(const glc::LensData& L, const Settings& S, const glc::SpectralTable& sp) {
  Settings Q = S; Q.b.fno = 0; Q.focusMm = 0; Q.lightDistMm = 0; Q.b.bladeCurve = Q.b.bladeWear = 0;
  glc::Tracer T; tracer(L, Q, sp, T); return build(T, S.shape, S.b.W, S.b.H, S.b.halfX);
}
// the walls for these settings (tests)
inline Box boxFor(const glc::LensData& L, const Settings& S) {
  const glc::SpectralTable& sp = glc::spectralTable(S.b.space, std::max(3, std::min(S.b.nL, glc::ML)));
  return place(L, S, sp);
}

// the light one soft bounce sends into direction o, per steradian, of what falls on the wall along d (the satin's lobe + the matte share)
inline double softLight(const Quad& q, const Finish& F, const double* d, const double* o, double lam) {
  double m[3] = {o[0] - d[0], o[1] - d[1], o[2] - d[2]}; norm3(m); const double cn = -dot3(d, q.n), cm2 = dot3(m, q.n), ci = -dot3(m, d), co = dot3(o, q.n); if (cn <= 0 || cm2 <= 0 || ci <= 0 || co <= 0) return 0.0;
  const double sg = std::tan(F.lobe * M_PI / 180), sgt = std::tan(F.lobeT * M_PI / 180), fr = (0.045 + 0.955 * std::pow(1 - cn, 5)) * F.spec, wd = F.albedo * (1 - fr);
  const double a = dot3(m, q.t1) / cm2, b = dot3(m, q.t2) / cm2, y = 4 * M_PI * F.satin * 1e-3 * cn / (lam * 1e-6);
  return fr * (1 - std::exp(-y * y)) * std::exp(-0.5 * (a * a / (sg * sg) + b * b / (sgt * sgt))) / (2 * M_PI * sg * sgt) / (cm2 * cm2 * cm2) / (4 * ci) + wd * co / M_PI;
}

// the direction a light at each place of the frame shines in (its x and y parts), on a grid: smooth, so 33 across is within 0.1 px.
// Kept while the lens, the focus and the format stay: solving for it takes a second
struct Directions { int nx = 0, ny = 0; std::vector<double> d; };
inline std::shared_ptr<const Directions> directions(const glc::LensData& L, const Settings& S, const glc::Tracer& T, int threads) {
  static std::mutex lock; static std::vector<double> key; static std::shared_ptr<const Directions> kept; const bf::Settings& B = S.b;
  std::vector<double> k{double(B.W), double(B.H), double(B.halfX), double(S.focusMm), double(S.lightDistMm)}; for (const auto& s : L.s) for (size_t v = 0; v < s.size(); ++v) k.push_back(double(s[v]));
  std::lock_guard<std::mutex> lk(lock); if (kept && k == key) return kept;
  auto R = std::make_shared<Directions>(); R->nx = 33; R->ny = std::max(9, std::min(65, int(std::lround(33.0 * B.H / B.W)))); R->d.resize(size_t(R->nx) * R->ny * 2); std::vector<glc::Tracer> Ts(size_t(threads), T);
  glt::each(R->ny, threads, [&](int j, int t) { for (int i = 0; i < R->nx; ++i) { glc::Tracer& A = Ts[size_t(t)]; A.lightX = float(double(B.W) * i / (R->nx - 1)); A.lightY = float(double(B.H) * j / (R->ny - 1)); A.init(); R->d[(size_t(j) * R->nx + i) * 2] = A.tX; R->d[(size_t(j) * R->nx + i) * 2 + 1] = A.tY; } });
  key = k; kept = R; return R;
}

// a wall's long grooves: a few fine lines (grooves along the wall's edge), hairlines and broad colours. How much of its smooth light
// each direction gets: 1 on average
struct Ruled {
  std::vector<glt::Mark> m; std::vector<glt::Pattern> p; std::vector<float> c; std::vector<double> wide;
  Ruled(const Quad& q, int seed, uint64_t wall) {
    gll::Rng r{uint64_t(seed + 1) * 0x9E3779B97F4A7C15ull + (wall + 7) * 0xA24BAED4963EE407ull}; r.u();
    // the grooves' direction: along the frame's edge, i.e. across the lens's axis
    const double edge = std::fabs(q.t1[2]) < std::fabs(q.t2[2]) ? 0.0 : 0.5 * M_PI;
    auto add = [&](float share, double th, double len, double off, double spread, double rough, bool lines) {
      glt::Mark x; for (int k = 0; k < 3; ++k) { x.n[k] = q.n[k]; x.t1[k] = q.t1[k]; x.t2[k] = q.t2[k]; } x.th = float(th); x.len = float(len); x.off = float(off); glt::grooves(x, r, rough, spread, lines);
      m.push_back(x); p.emplace_back(x); c.push_back(share);
    };
    for (int i = 0; i < 6; ++i) add(i ? 0.035f : 0.055f, edge + (i ? 0.07 * r.g() : 0.0), 45 + 60 * r.u(), i ? 0.02 * r.g() : 0.0, 8 + 14 * r.u(), 0.5 * r.u(), true);
    for (int i = 0; i < 2; ++i) { add(0.19f, edge + (i ? -0.35 : 0.35) + 0.2 * r.g(), 0, 0, 60 + 50 * r.u(), 0.8, true); }
    add(0.39f, edge, 0, 0, 7 + 4 * r.u(), 0.5, false);
  }
  template <class Flux> void light(const double* d, const Flux& flux) { wide.assign(m.size(), 0.0); for (size_t i = 0; i < m.size(); ++i) if (m[i].len > 0) wide[i] = glt::alongWidth(m[i], d, flux, 550.0, false); }
  double at(const double* o, const double* d, double lam, double sun) const {
    const double e[3] = {o[0] - d[0], o[1] - d[1], o[2] - d[2]}, L = lam * 1e-3; double s = 0;
    for (size_t i = 0; i < m.size(); ++i) { const double d1 = dot3(e, m[i].t1), d2 = dot3(e, m[i].t2); double w = c[i]; if (m[i].len > 0) { w *= wide[i] * glt::stripe(m[i], d1, d2, L, sun); if (w < 1e-6) continue; } s += w * p[i].at(float(d1), float(d2), float(L), 0.012f, float(sun)); }
    return s;
  }
};

// the walls' tool marks, each with its disc through the lens: kept while the lens, the iris, the walls and the marks stay
struct MarkSet { std::vector<glt::Mark> m; std::vector<glt::Disc> d; std::vector<int> quad; std::vector<double> area; };
inline std::shared_ptr<const MarkSet> markSet(const glc::LensData& L, const Settings& S, const glc::SpectralTable& sp, const Box& Bx, int threads) {
  static std::mutex lock; static std::vector<double> key; static std::shared_ptr<const MarkSet> kept; const bf::Settings& B = S.b;
  std::vector<double> k{double(B.W), double(B.H), double(B.halfX), double(B.fno), double(B.blades), double(B.rotDeg), double(B.clearStop), double(B.bladeCurve), double(B.bladeWear), double(B.bladeSeed),
                        double(S.focusMm), double(B.coatPreset), double(B.coatSeed), double(S.markCount), double(S.markSize), double(S.markSeed), double(S.shape.finish), double(sp.n)};
  for (const auto& s : L.s) for (size_t v = 0; v < s.size(); ++v) k.push_back(double(s[v]));
  for (const Quad& q : Bx.q) for (const auto& c : q.c) for (double v : c) k.push_back(v);
  std::lock_guard<std::mutex> lk(lock); if (kept && k == key) return kept;
  auto R = std::make_shared<MarkSet>(); glc::Tracer T; tracer(L, S, sp, T); T.lightX = 0.5f * B.W; T.lightY = 0.5f * B.H; T.init();
  Settings Q = S; Q.b.fno = 0; Q.b.bladeCurve = Q.b.bladeWear = 0; glc::Tracer Tw; tracer(L, Q, sp, Tw); Tw.lightX = T.lightX; Tw.lightY = T.lightY; Tw.init();
  gll::Settings S0; S0.metal = gll::kBezel; S0.streakDeg = 0; const gll::Model M = gll::model(S0, T);
  std::vector<double> A(Bx.q.size()), split(Bx.q.size()); double tot = 0;
  for (size_t i = 0; i < Bx.q.size(); ++i) for (int t = 1; t < 3; ++t) {
    double u[3], v[3]; for (int c = 0; c < 3; ++c) { u[c] = Bx.q[i].c[t][c] - Bx.q[i].c[0][c]; v[c] = Bx.q[i].c[t + 1][c] - Bx.q[i].c[0][c]; }
    const double c[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}, a = 0.5 * std::sqrt(dot3(c, c)); A[i] += a; if (t == 1) split[i] = a; tot += a;
  }
  std::vector<glt::Mark> m; std::vector<int> qi; std::vector<double> ar; const int n = std::max(0, std::min(20000, S.markCount));
  for (size_t i = 0; i < Bx.q.size(); ++i) {
    const Quad& q = Bx.q[i]; const int ni = int(std::lround(n * A[i] / std::max(1e-9, tot)));
    for (int j = 0; j < ni; ++j) {
      gll::Rng r{uint64_t(S.markSeed + 1) * 0x9E3779B97F4A7C15ull + uint64_t(i) * 0xA24BAED4963EE407ull + uint64_t(j) * 0xD1342543DE82EF95ull}; r.u();
      glt::Mark x; double u = r.u(), v = r.u(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const int tri = r.u() * A[i] < split[i] ? 1 : 2;
      for (int c = 0; c < 3; ++c) { x.P[c] = q.c[0][c] + u * (q.c[tri][c] - q.c[0][c]) + v * (q.c[tri + 1][c] - q.c[0][c]); x.n[c] = q.n[c]; x.t1[c] = q.t1[c]; x.t2[c] = q.t2[c]; }
      const bool cut = r.u() < 0.55;                                          // a cutter's grooves (stripes), or the grain between them (cells)
      x.th = float((S.shape.finish == kMachined ? 0.0 : 0.5 * M_PI) + 0.7 * r.g()); x.len = cut ? float(S.markSize * (0.5 + 0.9 * r.u())) : 0.0f; x.bend = float(1.5 * r.g());
      x.share = float(std::exp(0.6 * r.g() - 0.18)); glt::grooves(x, r, r.u(), S.markSize * (0.5 + 0.8 * r.u()), cut);
      m.push_back(x); qi.push_back(int(i)); ar.push_back(A[i] / ni);
    }
  }
  std::vector<glt::Disc> d(m.size()); std::vector<char> on(m.size(), 0); const int l = sp.n / 2; const double R0 = T.R0;
  std::vector<glc::Tracer> Ts(size_t(threads), T), Tws(size_t(threads), Tw);
  glt::each(int(m.size()), threads, [&](int i, int t) {
    const double* P = m[size_t(i)].P; const double z = Bx.zLens - P[2]; if (!(z > 1)) return;
    const Quad& q = Bx.q[size_t(qi[size_t(i)])];
    const auto blocked = [&](const double* dd) { if (dot3(dd, q.n) <= 0) return true; const double P1[3] = {P[0] + 1e-4 * dd[0], P[1] + 1e-4 * dd[1], P[2] + 1e-4 * dd[2]}; double tb = z / dd[2]; bool fr; return hitQuad(Bx, P1, dd, tb, fr) >= 0; };
    on[size_t(i)] = glt::disc(Tws[size_t(t)], Ts[size_t(t)], M, sp.lam[l], l, P, -P[0] / z, -P[1] / z, R0 / z, R0 / z, 36, B.W, B.H, blocked, d[size_t(i)]);
  });
  for (size_t i = 0; i < m.size(); ++i) if (on[i]) { R->m.push_back(m[i]); R->d.push_back(std::move(d[i])); R->quad.push_back(qi[i]); R->area.push_back(ar[i]); }
  key = k; kept = R; return R;
}

inline bool render(const glc::LensData& L, const Settings& S, Result& R, std::string& err, const std::function<bool()>& aborted = nullptr) {
  const bf::Settings& B = S.b;
  if (B.W < 2 || B.H < 2) { err = "empty format"; return false; }
  const int W = B.W, H = B.H, threads = B.threads > 0 ? B.threads : int(std::max(1u, std::thread::hardware_concurrency()));
  const glc::SpectralTable& sp = glc::spectralTable(B.space, std::max(3, std::min(B.nL, glc::ML)));
  glc::Tracer T; tracer(L, S, sp, T);
  R = Result(); R.W = W; R.H = H; R.rgb.assign(size_t(W) * H * 3, 0.0f);
  double eAxis = 0;
  { glc::Tracer A = T; A.lightX = 0.5f * W; A.lightY = 0.5f * H; A.init(); for (int l = 0; l < A.nL; ++l) eAxis += double(A.directEnergy(l)) * A.cmf[l * 3 + 1]; }
  if (!(eAxis > 1e-12)) { err = "no light gets through this lens on axis"; return false; }
  const Box Bx = place(L, S, sp);
  // the empty barrel: the glass only (its clear apertures, as gl_loops.h's)
  gll::Settings S0; S0.metal = gll::kBezel; S0.streakDeg = 0; gll::Model M = gll::model(S0, T); for (auto& gp : M.gap) gp.clear();
  double wb[3] = {1, 1, 1};
  if (B.ircut != bf::kNoFilter) {
    double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    for (int l = 0; l < sp.n; ++l) for (int c = 0; c < 3; ++c) { a[c] += sp.cmf[l * 3 + c]; b[c] += sp.cmf[l * 3 + c] * bf::irCut(B.ircut, sp.lam[l], 1.0); }
    for (int c = 0; c < 3; ++c) wb[c] = std::fabs(b[c]) > 1e-12 ? a[c] / b[c] : 1.0;
  }
  const double front = 1.0 / (M_PI * double(T.R0) * T.R0) / eAxis;
  const double nL = sp.n, span = nL, band = sp.n > 1 ? double(sp.lam[sp.n - 1] - sp.lam[0]) / (sp.n - 1) : 0.0;
  auto kl = [&](double f, double o[3]) { f = std::min(std::max(f, 0.0), nL - 1.0); const int i = std::min(int(f), sp.n - 2); const double t = f - i; for (int c = 0; c < 3; ++c) o[c] = (1 - t) * sp.cmf[i * 3 + c] + t * sp.cmf[(i + 1) * 3 + c]; };
  double fix[3]; { double A[3] = {0, 0, 0}, Bb[3] = {0, 0, 0}; for (int i = 0; i < 600; ++i) { double o[3]; kl((i + 0.5) / 600 * span - 0.5, o); for (int c = 0; c < 3; ++c) A[c] += o[c] * span / 600; } for (int l = 0; l < sp.n; ++l) for (int c = 0; c < 3; ++c) Bb[c] += sp.cmf[l * 3 + c]; for (int c = 0; c < 3; ++c) fix[c] = std::fabs(A[c]) > 1e-12 ? Bb[c] / A[c] : 1; }
  // walls by area
  std::vector<double> cdf(Bx.q.size()), split(Bx.q.size());
  for (size_t i = 0; i < Bx.q.size(); ++i) {
    const Quad& q = Bx.q[i]; double s = 0, t0a = 0;
    for (int t = 1; t < 3; ++t) { double u[3], v[3]; for (int k = 0; k < 3; ++k) { u[k] = q.c[t][k] - q.c[0][k]; v[k] = q.c[t + 1][k] - q.c[0][k]; } const double c[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}; s += 0.5 * std::sqrt(dot3(c, c)); if (t == 1) t0a = s; }
    cdf[i] = (i ? cdf[i - 1] : 0) + s; split[i] = s > 0 ? t0a / s : 0.5;
  }
  if (Bx.q.empty() || !(cdf.back() > 0)) return true;
  // the light: at its distance (or far), its disc
  const double tx = T.tX, ty = T.tY, tz = std::sqrt(std::max(1e-9, 1 - tx * tx - ty * ty)), dist = T.lightDist > 0 ? double(T.lightDist) : 1e7;
  const double Sx = -dist * tx, Sy = -dist * ty, Sz = Bx.zLens - dist * tz, sun = 0.5 * std::max(0.0f, B.lightSizeDeg) * M_PI / 180;
  const double big = bf::pictureScale(W);                      // above HD: more rays and a wider smoothing, so 4K is as clean as HD
  const long nRays = long(std::max(0.25f, std::min(256.0f, S.raysM)) * big * 1e6);
  std::vector<std::vector<float>> img(3, std::vector<float>(size_t(W) * H * 3, 0.0f)); std::mutex lock; std::atomic<bool> stop{false}; double share = 0;
  // each wall has its own rays, the same ones every frame. First a few for each, then the rest where they count: most walls
  // send nothing to the picture for a given light
  const float st = std::max(0.0f, std::min(1.0f, S.streaks)); std::vector<Ruled> ruled;       // each wall's grooves, for the light at the wall's middle
  if (st > 0) for (size_t i = 0; i < Bx.q.size(); ++i) { const Quad& q = Bx.q[i]; ruled.emplace_back(q, S.markSeed, uint64_t(i)); double c[3] = {-Sx, -Sy, -Sz}; for (const auto& v : q.c) for (int k = 0; k < 3; ++k) c[k] += 0.25 * v[k]; norm3(c); ruled.back().light(c, [&](const double* o, double lam) { return softLight(q, Bx.fin, c, o, lam); }); }
  // the ruled light: each wall's own glow on a coarse grid (it is a blur anyway); the grooves' pattern is laid over it at full size below
  const int GW = std::min(W, 480), GH = std::max(2, int(std::lround(double(H) * GW / W))); const double gx = double(GW) / W, gy = double(GH) / H;
  std::vector<std::vector<float>> glow(st > 0 ? Bx.q.size() : 0, std::vector<float>(size_t(GW) * GH * 3, 0.0f));
  const size_t nq = Bx.q.size(); const long first = std::max(20000L, nRays / 32);
  std::vector<long> num(nq, first), from(nq, 0); std::vector<double> sent(nq, 0.0);
  for (int pass = 0; pass < 2 && !stop; ++pass) {
  const bool trial = pass == 0; long total = 0; for (size_t q = 0; q < nq; ++q) { from[q] = total; total += num[q]; }
  std::atomic<long> next{0};
  std::vector<std::thread> pool;
  for (int th = 0; th < threads; ++th) pool.emplace_back([&]() {
    glc::Tracer Tt = T; std::vector<std::vector<float>> loc(3, std::vector<float>(trial ? 0 : size_t(W) * H * 3, 0.0f)); double sh = 0; std::vector<double> ls(nq, 0.0); std::vector<std::vector<float>> lg(trial ? 0 : glow.size(), std::vector<float>(size_t(GW) * GH * 3, 0.0f));
    const long block = 4096;
    for (long b0; !stop && (b0 = next.fetch_add(block)) < total;) {
      if (aborted && aborted()) { stop = true; break; }
      for (long i0 = b0; i0 < std::min(total, b0 + block); ++i0) {
        const size_t qi = size_t(std::upper_bound(from.begin(), from.end(), i0) - from.begin()) - 1; const long i = i0 - from[qi];
        gll::Rng rng{uint64_t(S.seed + 1) * 0x9E3779B97F4A7C15ull + uint64_t(qi) * 0xA24BAED4963EE407ull + uint64_t(i) * 0xD1342543DE82EF95ull}; rng.u();   // (the same rays every frame)
        const Quad& q = Bx.q[qi]; double u = rng.u(), v = rng.u(); if (u + v > 1) { u = 1 - u; v = 1 - v; }
        const int tri = rng.u() < split[qi] ? 1 : 2; double P[3];
        for (int k = 0; k < 3; ++k) P[k] = q.c[0][k] + u * (q.c[tri][k] - q.c[0][k]) + v * (q.c[tri + 1][k] - q.c[0][k]);
        double d[3] = {P[0] - Sx, P[1] - Sy, P[2] - Sz}; norm3(d);
        { double e1[3] = {d[2], 0, -d[0]}; norm3(e1); const double e2[3] = {d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0]};
          const double sa = sun * std::sqrt(rng.u()), sb = 2 * M_PI * rng.u(); for (int k = 0; k < 3; ++k) d[k] += sa * std::cos(sb) * e1[k] + sa * std::sin(sb) * e2[k]; norm3(d); }
        const double cn = -dot3(d, q.n); if (cn <= 1e-6) continue;          // the light is behind this face
        { double tb = 1e9; bool fr; const double back[3] = {-d[0], -d[1], -d[2]}; const double P1[3] = {P[0] + 1e-4 * back[0], P[1] + 1e-4 * back[1], P[2] + 1e-4 * back[2]};
          if (hitQuad(Bx, P1, back, tb, fr) >= 0) continue;                // another wall shadows P
          if (Bx.plate && P[2] > Bx.pz && back[2] < 0) { const double t = (Bx.pz - P[2]) / back[2], X = P[0] + t * back[0], Y = P[1] + t * back[1]; if (std::fabs(X) > Bx.pX || std::fabs(Y) > Bx.pY) continue; } }
        const double w0 = front * (cn / d[2]) * (cdf[qi] - (qi ? cdf[qi - 1] : 0.0)) / double(num[qi]);
        const double l0 = rng.u(); const uint64_t keep = rng.s;
        for (int k = 0; k < 3; ++k) {
          const double f = (l0 + k) / 3 * span - 0.5, fc = std::min(std::max(f, 0.0), nL - 1.0), lam = sp.lam[0] + fc * band; double o[3]; kl(f, o);
          gll::Rng r2{keep}; double p[3] = {P[0], P[1], P[2]}, dd[3] = {d[0], d[1], d[2]}; double w = w0 * span / 3; int kind = 0, worst = 0; const Quad* at = &q;
          bool alive = true; int hits = 0;
          for (int nb = 0; nb < 4 && alive; ++nb) {
            if (!bounce(*at, Bx.fin, lam, r2, dd, w, kind, p, Bx.zLens, double(T.R0))) { alive = false; break; }
            worst = std::max(worst, kind); ++hits;
            double tb = 1e9; bool fr; const int nq = hitQuad(Bx, p, dd, tb, fr);
            const double tl = dd[2] > 1e-9 ? (Bx.zLens - p[2]) / dd[2] : 1e9;
            if (nq < 0 || tl < tb) {
              if (!(tl < 1e8) || tl < 0) { alive = false; break; }
              for (int c = 0; c < 3; ++c) p[c] += tl * dd[c];
              break;
            }
            if (!fr) { alive = false; break; }
            for (int c = 0; c < 3; ++c) p[c] += tb * dd[c]; at = &Bx.q[size_t(nq)];
            if (nb == 3) alive = false;
          }
          if (!alive || dd[2] <= 1e-6) continue;
          gll::Ray r; for (int c = 0; c < 3; ++c) { r.p[c] = p[c]; r.d[c] = dd[c]; } r.w = w; r.k = 0; r.met = true; r.soft = false; r.nb = 0;
          gll::walk(Tt, M, S0, lam, fc, r, r2, 1, [&](double X, double Y, double ww, double cz, int) {
            const float px = Tt.toPxX(float(X)), py = Tt.toPxY(float(Y)); if (!(px > -1 && py > -1 && px < W + 1 && py < H + 1)) return;
            ww *= bf::irCut(B.ircut, lam, cz);
            const float qx = px - 0.5f, qy = py - 0.5f; const int ix = int(std::floor(qx)), iy = int(std::floor(qy)); const float fx = qx - ix, fy = qy - iy;
            if (trial) { ls[qi] += ww; return; }
            std::vector<float>& I = loc[size_t(worst)]; sh += ww * o[1] * fix[1];
            if (st > 0 && worst == 2 && hits == 1) {
              const double u = px * gx - 0.5, v = py * gy - 0.5; const int iu = int(std::floor(u)), iv = int(std::floor(v)); const float fu = float(u - iu), fv = float(v - iv); std::vector<float>& G = lg[qi];
              for (int c4 = 0; c4 < 4; ++c4) { const int X2 = iu + (c4 & 1), Y2 = iv + (c4 >> 1); if (X2 < 0 || Y2 < 0 || X2 >= GW || Y2 >= GH) continue;
                const float wt = st * float(gx * gy) * ((c4 & 1) ? fu : 1 - fu) * ((c4 >> 1) ? fv : 1 - fv); for (int c = 0; c < 3; ++c) G[(size_t(Y2) * GW + X2) * 3 + c] += float(wt * ww * o[c] * fix[c] * wb[c] * B.light[c]); }
              ww *= 1 - st; if (!(ww > 0)) return;
            }
            for (int c4 = 0; c4 < 4; ++c4) {
              const int X2 = ix + (c4 & 1), Y2 = iy + (c4 >> 1); if (X2 < 0 || Y2 < 0 || X2 >= W || Y2 >= H) continue;
              const float wt = ((c4 & 1) ? fx : 1 - fx) * ((c4 >> 1) ? fy : 1 - fy); float* oo = &I[(size_t(Y2) * W + X2) * 3];
              for (int c = 0; c < 3; ++c) oo[c] += float(wt * ww * o[c] * fix[c] * wb[c] * B.light[c]);
            }
          });
        }
      }
    }
    std::lock_guard<std::mutex> lk(lock);
    for (size_t q = 0; q < nq; ++q) sent[q] += ls[q];
    if (!trial) for (int m = 0; m < 3; ++m) for (size_t j = 0; j < img[m].size(); ++j) img[m][j] += loc[m][j];
    for (size_t q = 0; q < lg.size(); ++q) for (size_t j = 0; j < lg[q].size(); ++j) glow[q][j] += lg[q][j];
    share += sh;
  });
  for (auto& t : pool) t.join();
  if (trial) {
    double sum = 0; for (double& v : sent) { v = std::sqrt(v); sum += v; }          // (the root: a wall's bright mirror spot mustn't starve the soft bands)
    for (size_t q = 0; q < nq; ++q) num[q] = std::max(first, long(nRays * (sum > 0 ? sent[q] / sum : 1.0 / double(nq))));
  }
  }
  if (stop) { err = "aborted"; return false; }
  const float sharpPx = float(S.smoothPx * std::sqrt(big));
  bf::gaussBlur(img[0], W, H, sharpPx, threads); bf::gaussBlur(img[1], W, H, sharpPx, threads); bf::gaussBlur(img[2], W, H, float(S.smoothPx * 3 * big), threads);
  if (st > 0) {                                                  // the walls' rainbows: each pixel is one direction outside the lens (focused far away), so the pattern is worked out there, exactly
    const glc::SpectralTable& s2 = glc::spectralTable(B.space, 16); std::vector<float> cm(size_t(s2.n) * 3);
    for (int c = 0; c < 3; ++c) { double f = 0; for (int l = 0; l < s2.n; ++l) f += cm[size_t(l) * 3 + c] = float(s2.cmf[l * 3 + c] * bf::irCut(B.ircut, s2.lam[l], 1.0)); for (int l = 0; l < s2.n; ++l) cm[size_t(l) * 3 + c] = float(std::fabs(f) > 1e-12 ? cm[size_t(l) * 3 + c] / f : 0.0); }
    const auto map = directions(L, S, T, threads); const std::vector<double>& dir = map->d; const int DX = map->nx, DY = map->ny;
    auto blur = [&](std::vector<float>& I, double sx, double sy) {                      // a Gaussian on the coarse grid, its light kept inside the frame
      for (int pass = 0; pass < 2; ++pass) { const double s = pass ? sy : sx; if (s < 0.3) continue; const int R2 = int(std::ceil(3 * s)), n = pass ? GH : GW, m = pass ? GW : GH; std::vector<double> k(size_t(R2) + 1); for (int i = 0; i <= R2; ++i) k[size_t(i)] = std::exp(-0.5 * i * i / (s * s)); std::vector<double> ln(size_t(n) * 3);
        for (int a = 0; a < m; ++a) { auto at = [&](int b) { return (pass ? size_t(b) * GW + a : size_t(a) * GW + b) * 3; };
          for (int b = 0; b < n; ++b) { double w = 0, o[3] = {0, 0, 0}; for (int e = -R2; e <= R2; ++e) { const int q = b + e; if (q < 0 || q >= n) continue; const double g = k[size_t(std::abs(e))]; w += g; for (int c = 0; c < 3; ++c) o[c] += g * I[at(q) + c]; } for (int c = 0; c < 3; ++c) ln[size_t(b) * 3 + c] = o[c] / w; }
          for (int b = 0; b < n; ++b) for (int c = 0; c < 3; ++c) I[at(b) + c] = float(ln[size_t(b) * 3 + c]); } }
    };
    for (size_t q = 0; q < glow.size(); ++q) {
      double most = 0; for (float v : glow[q]) most = std::max(most, double(v)); if (!(most > 0)) continue;
      double far = 0; for (const auto& v : Bx.q[q].c) far += 0.25 * (Bx.zLens - v[2]);                       // how far out of focus the wall is: the glow is smooth on that scale
      const double pupil = L.efl / std::max(0.5, double(B.fno > 0 ? std::max(double(B.fno), L.fnoOpen) : L.fnoOpen)), px = L.efl * pupil / (std::max(5.0, far) + 40) / (2 * B.halfX) * GW, sg = std::max(0.8, std::min(6.0, 0.14 * px));
      std::vector<float> I = glow[q], C = glow[q]; blur(I, sg, sg * gy / gx); blur(C, 4 * sg, 4 * sg * gy / gx); most = 0;               // its brightness from the fine blur, its tint from a wide one: no coloured grain
      for (size_t j = 0; j + 2 < I.size(); j += 3) { const float a = std::max(0.0f, (I[j] + I[j + 1] + I[j + 2]) / 3), b = (C[j] + C[j + 1] + C[j + 2]) / 3; for (int c = 0; c < 3; ++c) I[j + c] = b > 0 ? a * C[j + c] / b : 0.0f; most = std::max(most, double(a)); }
      const Quad& Qd = Bx.q[q]; double mid[3] = {-Sx, -Sy, -Sz}; for (const auto& v : Qd.c) for (int k = 0; k < 3; ++k) mid[k] += 0.25 * v[k]; norm3(mid);
      glt::each(H, threads, [&](int y, int) {
        const double gv = std::max(0.0, std::min(GH - 1.0, (y + 0.5) * gy - 0.5)), ev = (y + 0.5) / H * (DY - 1); const int v0 = std::min(GH - 2, int(gv)), e0 = std::min(DY - 2, int(ev)); const float fv = float(gv - v0); const double fe = ev - e0;
        for (int x = 0; x < W; ++x) {
          const double gu = std::max(0.0, std::min(GW - 1.0, (x + 0.5) * gx - 0.5)); const int u0 = std::min(GW - 2, int(gu)); const float fu = float(gu - u0); float g[3]; const size_t a = (size_t(v0) * GW + u0) * 3, b = a + size_t(GW) * 3;
          for (int c = 0; c < 3; ++c) g[c] = (1 - fv) * ((1 - fu) * I[a + c] + fu * I[a + 3 + c]) + fv * ((1 - fu) * I[b + c] + fu * I[b + 3 + c]);
          if (g[0] + g[1] + g[2] < 3e-4 * most) continue;
          const double eu = (x + 0.5) / W * (DX - 1); const int d0 = std::min(DX - 2, int(eu)); const double fd = eu - d0; double o[3];
          for (int c = 0; c < 2; ++c) { const double *A = &dir[(size_t(e0) * DX + d0) * 2 + c], *A2 = A + size_t(DX) * 2; o[c] = (1 - fe) * ((1 - fd) * A[0] + fd * A[2]) + fe * ((1 - fd) * A2[0] + fd * A2[2]); }
          o[2] = std::sqrt(std::max(1e-9, 1 - o[0] * o[0] - o[1] * o[1])); double rgb[3] = {0, 0, 0};
          for (int l = 0; l < s2.n; ++l) { const double P = ruled[q].at(o, mid, s2.lam[l], 2 * sun); for (int c = 0; c < 3; ++c) rgb[c] += P * cm[size_t(l) * 3 + c]; }
          float* oo = &R.rgb[(size_t(y) * W + x) * 3]; for (int c = 0; c < 3; ++c) oo[c] += float(g[c] * rgb[c]);
        }
      });
    }
  }
  const float mk = std::max(0.0f, std::min(1.0f, S.marks)); std::vector<float> marks;
  if (mk > 0) {                                                  // the soft share again, from the marks: the light one bounce sends, times each mark's own pattern
    const glc::SpectralTable& s2 = glc::spectralTable(B.space, 16); const auto set = markSet(L, S, sp, Bx, threads);
    std::vector<float> cm(size_t(s2.n) * 3); for (int c = 0; c < 3; ++c) { double a = 0, b = 0; for (int l = 0; l < sp.n; ++l) a += sp.cmf[l * 3 + c]; for (int l = 0; l < s2.n; ++l) b += s2.cmf[l * 3 + c];
      for (int l = 0; l < s2.n; ++l) cm[size_t(l) * 3 + c] = float(s2.cmf[l * 3 + c] * (std::fabs(b) > 1e-12 ? a / b : 1.0) * bf::irCut(B.ircut, s2.lam[l], 1.0) * wb[c] * B.light[c]); }
    const Finish& F = Bx.fin; std::vector<std::vector<float>> loc; loc.resize(size_t(threads));
    glt::each(int(set->m.size()), threads, [&](int i, int t) {
      if (stop || (aborted && aborted())) { stop = true; return; }
      const glt::Mark& x = set->m[size_t(i)]; const Quad& q = Bx.q[size_t(set->quad[size_t(i)])]; const double* P = x.P;
      double d[3] = {P[0] - Sx, P[1] - Sy, P[2] - Sz}; norm3(d); const double cn = -dot3(d, q.n); if (cn <= 1e-4) return;
      { double tb = 1e9; bool fr; const double back[3] = {-d[0], -d[1], -d[2]}, P1[3] = {P[0] - 1e-4 * d[0], P[1] - 1e-4 * d[1], P[2] - 1e-4 * d[2]}; if (hitQuad(Bx, P1, back, tb, fr) >= 0) return;
        if (Bx.plate && P[2] > Bx.pz && back[2] < 0) { const double tt = (Bx.pz - P[2]) / back[2]; if (std::fabs(P[0] + tt * back[0]) > Bx.pX || std::fabs(P[1] + tt * back[1]) > Bx.pY) return; } }
      const double w0 = front * (cn / d[2]) * set->area[size_t(i)];
      auto& I = loc[size_t(t)]; if (I.empty()) I.assign(size_t(W) * H * 3, 0.0f);
      glt::draw(x, set->d[size_t(i)], d, [&](const double* o, double lam) { return w0 * softLight(q, F, d, o, lam);
      }, s2.lam, cm.data(), s2.n, 2 * sun, false, W, H, I);
    });
    if (stop) { err = "aborted"; return false; }
    marks.assign(size_t(W) * H * 3, 0.0f); for (const auto& I : loc) if (!I.empty()) for (size_t j = 0; j < marks.size(); ++j) marks[j] += I[j];
  }
  for (size_t j = 0; j < R.rgb.size(); ++j) R.rgb[j] = img[0][j] + img[1][j] + (1 - mk) * (img[2][j] + R.rgb[j]) + (mk > 0 ? mk * marks[j] : 0.0f);
  R.share = share;
  return true;
}

}  // namespace glw
