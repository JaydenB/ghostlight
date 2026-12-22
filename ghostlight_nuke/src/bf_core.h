// BodyFlare core: the light a lens lets into the camera body, bounced off the body's inner walls onto the sensor.
// No Nuke dependency (BodyFlare.cpp is the node).
//
// A light just outside the frame sends most of its direct beam past the sensor, into the walls of the body: the adapter's
// bore, the throat behind the mount and the shutter frame just in front of the sensor. Those walls are black but meet the
// light at grazing angles, where even black reflects, so they throw a plume of light into the frame. This traces it:
//   * the lens: GhostLight's own tracer (src/gl, synced from ../nuke_cpp), the direct path through every surface, rims and
//     iris, at each wavelength -- so the beam, its aim and its colour are exactly GhostLight's;
//   * the body, three sections of wall parallel to the axis: the adapter bore (a tube from the rear element to the mount),
//     the throat (a box from the mount to the shutter frame) and the shutter frame (a box just outside the frame, ending
//     0.3 mm before the sensor). A ray outside a section's opening when it gets there is absorbed (it hit the step).
//   * each bounce off a wall: the wall's own texture fixed on it (waviness, a sum of plane waves in wall coordinates),
//     its finish (satin: a Beckmann-Kirchhoff mirror share exp(-(4 pi sigma_h cos i / lambda)^2) at this angle and
//     wavelength, the rest in a rough lobe; matte paint: the rough lobe only; flocked: Lambertian, 1 % albedo), and the
//     Fresnel reflectance of black paint (n 1.5), strong at grazing incidence;
//   * tool marks (optional, satin only): the walls' machining marks -- the lathe's or the mill's feed, grooves around
//     the axis -- are a diffraction grating. Met at grazing angles, its orders fan out by wavelength: rainbows. Each
//     coherent (mirror) bounce goes into order m by the grating equation, with Beckmann's Kirchhoff efficiency for a
//     sinusoidal surface, J_m(k a (cos i + cos i_m))^2 over the propagating orders (renormalised).
//   * the sensor: only light that bounced is kept. The IR-cut filter passes it by its angle there: a dichroic's edge
//     moves blue off normal incidence, so steep wall light loses red and turns cyan (white-balanced on axis).
// Rays are sampled over the lens's direct pupil, only where a coarse pass found they reach a wall (with a cell's margin).
// Units are GhostLight's (gl_frame.h): relative to the direct beam ON AXIS, so a node with the same light, lens and
// exposure lines up with GhostLight's ghosts. The light's size spreads the image over its disc (an image-space
// approximation), then a small Gaussian takes the sampling noise out.
// Body geometry and finishes are INFERRED (a full-frame mirrorless body, ~/Documents/Ghostlight/out/research_paradigms P14).
#pragma once
#if __has_include("gl_core.h")          // inside GhostLight's own source (nuke_cpp/src), synced there by tools/sync_to_ghostlight.sh
#include "gl_core.h"
#else                                    // BodyFlare's own build: its synced copy of GhostLight's core
#include "gl/gl_core.h"
#endif
#include "bf_presets.inc"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace bf {

// the lens menu: GhostLight's lenses and its "Custom lens file" (index glc::kPresetCount), then BodyFlare's own, so a lens
// knob linked to a GhostLight node's means the same lens for every lens they share
inline const char* const* lensMenu() {
  static const std::vector<const char*> m = [] {
    std::vector<const char*> v;
    for (int i = 0; glc::kLensMenu[i]; ++i) v.push_back(glc::kLensMenu[i]);
    for (int i = 0; i < kExtraCount; ++i) v.push_back(kExtraMenu[i]);
    v.push_back(nullptr);
    return v;
  }();
  return m.data();
}
inline const char* presetText(int i) {                 // nullptr: the custom lens
  if (i >= 0 && i < glc::kPresetCount) return glc::kPresetData[i];
  const int e = i - glc::kPresetCount - 1;
  return e >= 0 && e < kExtraCount ? kExtraData[e] : nullptr;
}

enum Finish { kSatin = 0, kMatte = 1, kFlocked = 2 };
enum IRCut { kDichroic = 0, kHybrid = 1, kNoFilter = 2 };

struct Settings {
  int W = 1920, H = 1080;                    // the format
  float halfX = 18.0f;                       // half the film back width, mm (the height follows the format)
  float lightX = 960.0f, lightY = 1400.0f;   // Nuke pixels (y up); may be far outside the frame
  float fno = 0.0f;                          // 0 = wide open
  int blades = 6; float rotDeg = 0.0f; int clearStop = 1;
  float bladeCurve = 0.0f, bladeWear = 0.0f; int bladeSeed = 0;   // GhostLight's curved / uneven blades (0: straight, even)
  float lightSizeDeg = 0.53f;                // angular diameter (the sun 0.53)
  float light[3] = {1e5f, 1e5f, 1e5f};       // GhostLight's units: 1e5 = exposure 0, x tint
  int nL = 8, space = 0;                     // wavelengths; 0 ACEScg, 1 Rec.709 linear
  int coatPreset = 0, coatSeed = 0;          // GhostLight's coatings (they set how much light the lens passes)
  // the body, mm (INFERRED: a full-frame mirrorless body with a lens adapter)
  float mountToSensor = 18.0f;               // the adapter's bore ends here, the throat begins
  float throatW = 41.0f, throatH = 30.0f;    // the throat's opening (the adapter's bore is as wide as the throat)
  float sensorH = 24.0f;                     // the whole sensor's height (its width is the film back's; the plate may
                                             // be a crop of it, centred)
  bool shutter = true;                       // the shutter frame's walls
  float shutterDepth = 6.0f;                 // from this far in front of the sensor (to 0.3 mm before it) ...
  float shutterMargin = 0.6f;                // ... this far outside the sensor's edges
  int finish = kSatin;
  float textureDeg = 3.0f;                   // rms slope of the walls' waviness (0.5 - 4 mm long)
  int textureSeed = 0;
  int ircut = kDichroic;
  float markDepthUm = 0.0f;                  // tool marks' depth, peak to valley, um (0 = none; satin walls only)
  float markPitchUm = 10.0f;                 // ... and their spacing (the lathe's feed), um
  float markAngleDeg = 0.0f;                 // ... their direction: 0 around the axis (turned), +-90 along it (drawn, brushed)
  float markJitter = 0.0f;                   // ... how irregular their spacing is (rms fraction: chatter, a varying feed)
  float microUm = 0.25f;                     // satin walls' micro-roughness, rms um: lower, a larger mirror share (more sheen)
  float dyeCast = 0.0f;                      // the walls' black: 0 paint (neutral); -1 .. 1 a dyed anodising whose dye thins
                                             // toward blue (cool) or red (warm), letting the metal beneath show there
  int hood = 0;                              // in front of the lens: 0 none, 1 a round hood, 2 a matte box (the frame's shape)
  float hoodDepth = 0.0f;                    // ... its depth from the front element, mm (its opening just clears the frame)
  float hoodMarginDeg = 0.0f;                // ... how far outside the frame its opening sits, degrees
  // quality
  int rays = 1536;                           // samples across the lens's pupil (each at every wavelength)
  int bounces = 6;                           // most bounces in one wall section (a ray that needs more is dropped)
  float smoothPx = 4.0f;                     // Gaussian sigma that takes the sampling noise out, pixels
  int threads = 0;                           // 0 = all cores
  // tests only (the research tracer's conventions): no clip at the front vertex plane; rays past the bounce limit go on
  bool launchDisc = true, passThrough = false;
  bool exactSpectral = false;                // tests: trace the lens at every wavelength (no interpolation)
  float rimScale = 1.0f;                     // tests: every rim's clear semi-aperture (not the stop's) times this
};

struct Result {
  int W = 0, H = 0;
  std::vector<float> rgb;                    // H x W x 3, row 0 = Nuke y 0
  double wallShare = 0;                      // of the direct beam's light, the share that reaches the frame off the walls
  double sectionShare[4] = {0, 0, 0, 0};     // ... of that, the share that bounced off each section (adapter, throat, shutter frame)
  long long rays = 0;                        // rays traced through the lens
  double seconds = 0;
  double hood[4] = {0, 0, 0, 0};             // the hood used: type, depth, half its opening across, up (mm; a round one's radius)
};

// ---------------------------------------------------------------- random numbers fixed per ray
// splitmix64 of the ray's index and a stream: a ray draws the same numbers at every wavelength (no colour noise),
// as the research tracer (nuke_cpp/dev/research/nsflare.py _hash_u)
inline double hashU(uint64_t ix, uint64_t k) {
  uint64_t z = ix * 0x9E3779B97F4A7C15ull + (k + 1) * 0xD1B54A32D192ED03ull;
  z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 27; z *= 0x94D049BB133111EBull; z ^= z >> 31;
  return (double(z >> 11) + 0.5) / 9007199254740992.0;
}

// ---------------------------------------------------------------- walls
struct Tex {                                 // waviness fixed on the wall: a sum of plane waves in wall coordinates
  std::vector<double> k1, k2, ph, a;         // wave vector (1/mm), phase, and the slope each wave adds along k1, k2
  bool on() const { return !k1.empty(); }
  // nw waves, wavelengths log-uniform in [lmin, lmax] mm, directions uniform, equal slope each: rms slope sigma (rad)
  void make(double sigma, int seed, double lmin = 0.5, double lmax = 4.0, int nw = 96) {
    k1.clear(); k2.clear(); ph.clear(); a.clear();
    if (sigma <= 0) return;
    for (int i = 0; i < nw; ++i) {
      const uint64_t id = uint64_t(seed) * 1000003ull + uint64_t(i);
      const double k = std::exp(std::log(1.0 / lmax) + (std::log(1.0 / lmin) - std::log(1.0 / lmax)) * hashU(id, 7001));
      const double th = M_PI * hashU(id, 7002);
      k1.push_back(k * std::cos(th)); k2.push_back(k * std::sin(th)); ph.push_back(2 * M_PI * hashU(id, 7003));
      a.push_back(sigma * std::sqrt(2.0 / nw) / k);        // (2 pi amp) with amp = sigma sqrt(2/nw) / (2 pi k)
    }
  }
};

// The texture's slopes baked on a fine grid over each face of a box section (0.04 mm: 12 samples along its shortest
// wave), looked up bilinearly: the same field as summing the waves at every bounce, about 30x faster. Cached: it does
// not depend on the light.
struct TexGrid {
  double z0 = 0, h = 0.04; int nz = 0;
  struct Face { double s0 = 0; int ns = 0; std::vector<float> g; } f[4];   // g: (iz * ns + is) * 2 = slope along z, across
  void lookup(int face, double z, double s, double& g1, double& g2) const {
    const Face& F = f[face];
    double fz = (z - z0) / h, fs = (s - F.s0) / h;
    fz = std::min(std::max(fz, 0.0), double(nz - 1) - 1e-9); fs = std::min(std::max(fs, 0.0), double(F.ns - 1) - 1e-9);
    const int iz = int(fz), is = int(fs); const double az = fz - iz, as = fs - is;
    const float* a = &F.g[(size_t(iz) * F.ns + is) * 2]; const float* b = a + size_t(F.ns) * 2;
    g1 = (1 - az) * ((1 - as) * a[0] + as * a[2]) + az * ((1 - as) * b[0] + as * b[2]);
    g2 = (1 - az) * ((1 - as) * a[1] + as * a[3]) + az * ((1 - as) * b[1] + as * b[3]);
  }
};

struct Surface {                             // a wall's finish
  double rough = 0;                          // rms facet tilt of the rough lobe, radians (0 = glossy)
  double sigmaH = 0;                         // micro-roughness, mm (> 0: a mirror share at grazing angles)
  double lambert = 0;                        // > 0: Lambertian with this albedo (flocking)
  double nWall = 1.5;                        // black paint's index (Fresnel)
  double markA = 0;                          // tool marks: amplitude (half their depth), mm; they act on the mirror share
  double markPitch = 0.1;                    // ... their spacing, mm
  double markCos = 1, markSin = 0;           // ... the grating vector: cos (along the axis, in the facet) + sin (across);
                                             //     (1, 0): grooves around the axis
  double markJitter = 0;                     // ... rms fractional change of the spacing along the grating vector
  double xiK[12] = {}, xiPh[12] = {};        // ... its field (markXi)
  double dye = 0;                            // dyed anodising (0: paint): the dye's cast, -1 cool .. 1 warm
  // the spacing's irregularity at c mm along the grating vector: a smooth random field, unit rms (chatter and feed
  // changes, 0.05 - 1 mm long)
  void seedXi(int seed) {
    for (int i = 0; i < 12; ++i) {
      const uint64_t id = uint64_t(seed) * 7919ull + uint64_t(i);
      xiK[i] = 2 * M_PI * std::exp(std::log(20.0) * hashU(id, 9101));
      xiPh[i] = 2 * M_PI * hashU(id, 9102);
    }
  }
  double markXi(double c) const {
    double s = 0;
    for (int i = 0; i < 12; ++i) s += std::cos(xiK[i] * c + xiPh[i]);
    return s * std::sqrt(2.0 / 12);
  }
};

// the anodising's black dye: its double-pass optical depth at normal incidence (natural log), 7 (0.1 %) where it is
// black; with a cast it thins toward one end of the spectrum (a smooth edge 20 nm wide): above kDyeWarmNm (a
// brown-black) or below kDyeCoolNm (a blue-black), where it passes the cast's share of exp(-kDyeThin) (so the metal's
// share of the reflection grows with the cast). The aluminium beneath reflects 90 %.
#ifndef BF_DYE_WARM_NM
#define BF_DYE_WARM_NM 560
#endif
#ifndef BF_DYE_COOL_NM
#define BF_DYE_COOL_NM 500
#endif
#ifndef BF_DYE_THIN
#define BF_DYE_THIN 0.7
#endif
constexpr double kDyeDepth = 7.0, kDyeThin = BF_DYE_THIN, kDyeWarmNm = BF_DYE_WARM_NM, kDyeCoolNm = BF_DYE_COOL_NM, kDyeEdgeNm = 20.0, kMetalR = 0.9;
inline double dyeDepth(double cast, double lamNm) {
  if (cast == 0) return kDyeDepth;
  const double x = cast > 0 ? (lamNm - kDyeWarmNm) / kDyeEdgeNm : (kDyeCoolNm - lamNm) / kDyeEdgeNm;
  const double thin = -std::log(std::max(std::exp(-kDyeDepth), std::min(1.0, std::fabs(cast)) * std::exp(-kDyeThin)));
  return kDyeDepth * std::pow(thin / kDyeDepth, 1 / (1 + std::exp(-x)));
}

// a wall's specular reflectance at incidence cos ci and wavelength lamNm: the top surface (Fresnel, n = nWall), plus,
// under dyed anodising, the metal seen through the dye there and back (refracted into the layer: a longer path off normal)
inline double fresnelUnpolarised(double ci, double n1, double n2);
inline double wallR(const Surface& F, double ci, double lamNm) {
  const double top = fresnelUnpolarised(ci, 1.0, F.nWall);
  if (F.dye == 0) return top;
  const double A = dyeDepth(F.dye, lamNm);
  const double st2 = (1 - ci * ci) / (F.nWall * F.nWall), ct = std::sqrt(std::max(1e-6, 1 - st2));
  return top + (1 - top) * (1 - top) * kMetalR * std::exp(-A / ct);
}

// J_m(x)^2, m >= 0, 0 <= x <= kBesselX: a table (Miller's backward recurrence, normalised by J0 + 2 sum J2k = 1),
// interpolated linearly in J
constexpr int kBesselM = 72;
constexpr double kBesselX = 48.0, kBesselDx = 0.01;
inline double besselJ2(int m, double x) {
  static const std::vector<float> T = [] {
    const int nx = int(kBesselX / kBesselDx) + 2;
    std::vector<float> t(size_t(nx) * (kBesselM + 1), 0.0f);
    std::vector<double> j(400);
    for (int i = 0; i < nx; ++i) {
      const double x = i * kBesselDx;
      if (x < 1e-12) { t[size_t(i) * (kBesselM + 1)] = 1.0f; continue; }
      const int top = 2 * ((std::max(kBesselM, int(x)) + 40 + int(std::sqrt(40.0 * std::max(double(kBesselM), x)))) / 2);
      j.assign(top + 2, 0.0);
      j[top] = 1e-30;
      for (int k = top; k >= 1; --k) {
        j[k - 1] = 2.0 * k / x * j[k] - j[k + 1];
        if (std::fabs(j[k - 1]) > 1e200) for (int q = k - 1; q <= top; ++q) j[q] *= 1e-200;
      }
      double norm = j[0];
      for (int k = 2; k <= top; k += 2) norm += 2 * j[k];
      for (int m = 0; m <= kBesselM; ++m) t[size_t(i) * (kBesselM + 1) + m] = float(j[m] / norm);
    }
    return t;
  }();
  if (m > kBesselM) return 0.0;
  const double f = std::min(std::max(x, 0.0), kBesselX) / kBesselDx;
  const int i = int(f); const double a = f - i;
  const double v = (1 - a) * T[size_t(i) * (kBesselM + 1) + m] + a * T[size_t(i + 1) * (kBesselM + 1) + m];
  return v * v;
}

// the grating's order for a mirror bounce off facet normal nm (d.nm = dn > 0, d heading into the wall). The marks are a
// sinusoid of amplitude markA; each order's share is Beckmann's Kirchhoff efficiency J_m(k a (cos i + cos i_m))^2 over
// the propagating orders (renormalised). The grating vector lies in the facet: markCos along the axis (z in the facet:
// grooves around the axis) + markSin across. The tangential part of the ray gains m lambda / pitch along it (a grating
// vector across the plane of incidence fans the orders out sideways on a cone, without grazing incidence's
// magnification: they overlap); orders whose tangential part exceeds 1 are evanescent. c: the hit's position along the
// grating vector, mm (the spacing's irregularity there). u picks the order by its efficiency. dr: the new direction.
inline void gratingBounce(const Surface& F, double lamNm, const double d[3], const double nm[3], double dn, double u, double dr[3], double c = 0) {
  double pitch = F.markPitch;
  if (F.markJitter > 0) pitch *= std::max(0.2, 1 + F.markJitter * F.markXi(c));
  const double lam = lamNm * 1e-6, q = lam / pitch, ka = 2 * M_PI / lam * F.markA;
  double t1[3] = {-nm[2] * nm[0], -nm[2] * nm[1], 1 - nm[2] * nm[2]};
  const double l1 = std::sqrt(t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]);
  for (double& v : t1) v /= l1;
  const double t2[3] = {nm[1] * t1[2] - nm[2] * t1[1], nm[2] * t1[0] - nm[0] * t1[2], nm[0] * t1[1] - nm[1] * t1[0]};
  double g[3];
  for (int i = 0; i < 3; ++i) g[i] = F.markCos * t1[i] + F.markSin * t2[i];
  const double t0[3] = {d[0] - dn * nm[0], d[1] - dn * nm[1], d[2] - dn * nm[2]};
  const double tg = t0[0] * g[0] + t0[1] * g[1] + t0[2] * g[2], tt = t0[0] * t0[0] + t0[1] * t0[1] + t0[2] * t0[2];
  const double disc = std::sqrt(std::max(0.0, tg * tg - (tt - 1)));
  const int lim = std::min(kBesselM, int(std::ceil(2 * ka)) + 12);
  const int m0 = std::max(-lim, int(std::floor((-tg - disc) / q)) + 1), m1 = std::min(lim, int(std::ceil((-tg + disc) / q)) - 1);
  double wt[2 * kBesselM + 1], sum = 0;
  for (int m = m0; m <= m1; ++m) {
    const double a = tg + m * q, c2 = 1 - (tt - tg * tg) - a * a;     // 1 - |t0 + m q g|^2
    const double w = c2 > 0 ? besselJ2(std::abs(m), ka * (dn + std::sqrt(c2))) : 0.0;     // Kirchhoff, a sinusoid
    wt[m - m0] = w; sum += w;
  }
  int pick = 0;
  if (sum > 1e-12 && m1 >= m0) {
    double acc = 0, target = u * sum;
    pick = m1;
    for (int m = m0; m <= m1; ++m) { acc += wt[m - m0]; if (acc >= target && wt[m - m0] > 0) { pick = m; break; } }
  }
  const double a = pick * q;
  const double t[3] = {t0[0] + a * g[0], t0[1] + a * g[1], t0[2] + a * g[2]};
  const double cn = std::sqrt(std::max(0.0, 1 - (t[0] * t[0] + t[1] * t[1] + t[2] * t[2])));
  for (int i = 0; i < 3; ++i) dr[i] = t[i] - cn * nm[i];
}

struct Section {
  double za = 0, zb = 0;                     // z range (the sensor at 0, the lens at negative z)
  bool tube = false;
  double r = 20.5, bx = 20.5, by = 15.0;
  Surface s;
  Tex tex;
  std::shared_ptr<const TexGrid> grid;       // box sections: tex baked per face
};

// the slopes of tex at (z, s2) on face f (s2 already offset by 1000 f for a box): the plane-wave sum
inline void texSlope(const Tex& T, double z, double s2, double& g1, double& g2) {
  g1 = g2 = 0;
  for (size_t i = 0; i < T.k1.size(); ++i) {
    const double sn = -std::sin(2 * M_PI * (z * T.k1[i] + s2 * T.k2[i]) + T.ph[i]) * T.a[i];
    g1 += sn * T.k1[i]; g2 += sn * T.k2[i];
  }
}

inline std::shared_ptr<const TexGrid> bakeTex(const Section& S, int threads) {
  static std::mutex lock;
  static std::vector<std::pair<std::vector<double>, std::shared_ptr<const TexGrid>>> cache;
  std::vector<double> key{S.za, S.zb, S.bx, S.by, double(S.tex.k1.size())};
  for (size_t i = 0; i < S.tex.k1.size(); ++i) { key.push_back(S.tex.k1[i]); key.push_back(S.tex.ph[i]); key.push_back(S.tex.a[i]); }
  {
    std::lock_guard<std::mutex> lk(lock);
    for (auto& c : cache) if (c.first == key) return c.second;
  }
  auto G = std::make_shared<TexGrid>();
  G->z0 = S.za; G->nz = std::max(2, int(std::ceil((S.zb - S.za) / G->h)) + 2);
  for (int f = 0; f < 4; ++f) {
    const double ext = f < 2 ? S.by : S.bx;
    G->f[f].s0 = -ext; G->f[f].ns = std::max(2, int(std::ceil(2 * ext / G->h)) + 2);
    G->f[f].g.assign(size_t(G->nz) * G->f[f].ns * 2, 0.0f);
  }
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back([&]() {
    for (int j; (j = next++) < 4 * G->nz;) {
      const int f = j / G->nz, iz = j % G->nz;
      TexGrid::Face& F = G->f[f];
      for (int is = 0; is < F.ns; ++is) {
        double g1, g2;
        texSlope(S.tex, G->z0 + iz * G->h, F.s0 + is * G->h + 1000.0 * f, g1, g2);
        F.g[(size_t(iz) * F.ns + is) * 2] = float(g1); F.g[(size_t(iz) * F.ns + is) * 2 + 1] = float(g2);
      }
    }
  });
  for (auto& th : pool) th.join();
  std::lock_guard<std::mutex> lk(lock);
  cache.insert(cache.begin(), {key, G});
  if (cache.size() > 6) cache.resize(6);
  return G;
}

inline double fresnelUnpolarised(double ci, double n1, double n2) {
  ci = std::min(1.0, std::max(0.0, ci));
  const double s2 = (n1 / n2) * (n1 / n2) * (1 - ci * ci);
  if (s2 >= 1) return 1.0;
  const double ct = std::sqrt(1 - s2);
  const double rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct);
  return 0.5 * (rs * rs + rp * rp);
}

// IR-cut filter transmission at lam nm for light arriving with direction cosine cz to the axis (white-balanced later)
inline double irCut(int type, double lam, double cz) {
  const double s2 = std::min(1.0, std::max(0.0, 1 - cz * cz));
  const double shift = std::sqrt(1 - s2 / (1.8 * 1.8));        // a dichroic's edge moves blue off normal (n_eff 1.8)
  if (type == kDichroic) {                                    // reflective (hot mirror): 50 % at 655 nm, 7 nm edge
    const double lc = 655.0 * shift;
    return 1 - (0.004 + 0.99 / (1 + std::exp(-(lam - lc) / 7.0)));
  }
  if (type == kHybrid) {                                      // absorbing blue glass (angle-free) + a dichroic at 700 nm
    const double ta = 1 / (1 + std::exp((lam - 645.0) / 16.0));
    const double lc = 700.0 * shift;
    return ta * (1 - (0.004 + 0.99 / (1 + std::exp(-(lam - lc) / 7.0))));
  }
  return 1.0;
}

// one ray through the body's sections: p, d in mm (unit d), w its weight. false: absorbed or lost.
// bounced: set once it has met a wall.
inline bool throughBody(const std::vector<Section>& secs, int maxB, bool passThrough, double lamNm, uint64_t ix, double p[3], double d[3], double& w, bool& bounced, unsigned* touched = nullptr) {
  for (size_t si = 0; si < secs.size(); ++si) {
    const Section& S = secs[si];
    if (d[2] <= 1e-9) return false;
    if (p[2] < S.za) { const double t = (S.za - p[2]) / d[2]; for (int i = 0; i < 3; ++i) p[i] += t * d[i]; }
    if (p[2] >= S.zb) continue;                               // already past it (a rear element deep in the body)
    if (S.tube ? (p[0] * p[0] + p[1] * p[1] > S.r * S.r) : (std::fabs(p[0]) > S.bx || std::fabs(p[1]) > S.by)) return false;
    int b = 0;
    for (;; ++b) {
      const double tend = (S.zb - p[2]) / d[2];
      double th = INFINITY, n0[3] = {0, 0, 0};
      if (S.tube) {
        const double a = d[0] * d[0] + d[1] * d[1];
        if (a > 1e-14) {
          const double bb = 2 * (p[0] * d[0] + p[1] * d[1]), c = p[0] * p[0] + p[1] * p[1] - S.r * S.r;
          th = (-bb + std::sqrt(std::max(bb * bb - 4 * a * c, 0.0))) / (2 * a);
          const double hx = p[0] + th * d[0], hy = p[1] + th * d[1], rr = std::max(std::hypot(hx, hy), 1e-12);
          n0[0] = hx / rr; n0[1] = hy / rr;
        }
      } else {
        const double tx = std::fabs(d[0]) > 1e-14 ? ((d[0] > 0 ? S.bx : -S.bx) - p[0]) / d[0] : INFINITY;
        const double ty = std::fabs(d[1]) > 1e-14 ? ((d[1] > 0 ? S.by : -S.by) - p[1]) / d[1] : INFINITY;
        if (tx <= ty) { th = tx; n0[0] = d[0] > 0 ? 1 : -1; } else { th = ty; n0[1] = d[1] > 0 ? 1 : -1; }
      }
      if (!(th > 1e-9 && th < tend)) break;                   // leaves the section without touching its walls
      if (b >= maxB) { if (passThrough) break; return false; }   // would need more bounces than allowed
      const double hp[3] = {p[0] + th * d[0], p[1] + th * d[1], p[2] + th * d[2]};
      double u[4];
      for (int j = 0; j < 4; ++j) u[j] = hashU(ix, uint64_t(8 * b + j));
      double dr[3], fac, dn = 1;
      if (S.s.lambert > 0) {                                  // cosine-weighted about the inward normal (n0 has no z part)
        const double m[3] = {-n0[0], -n0[1], 0}, t2[3] = {m[1], -m[0], 0};   // m x z
        const double rr = std::sqrt(u[0]), ph = 2 * M_PI * u[1], mz = std::sqrt(1 - u[0]);
        dr[0] = t2[0] * rr * std::sin(ph) + m[0] * mz; dr[1] = t2[1] * rr * std::sin(ph) + m[1] * mz; dr[2] = rr * std::cos(ph);
        fac = S.s.lambert;
      } else {
        // wall coordinates (s1 along z, s2 across) and their tangents
        double s2, t2[3] = {0, 0, 0};
        if (S.tube) { t2[0] = -n0[1]; t2[1] = n0[0]; s2 = S.r * std::atan2(hp[1], hp[0]); }
        else {
          const bool xf = std::fabs(n0[0]) > 0.5;
          if (xf) t2[1] = 1; else t2[0] = 1;
          const int face = xf ? (n0[0] > 0 ? 0 : 1) : (n0[1] > 0 ? 2 : 3);
          s2 = (xf ? hp[1] : hp[0]) + 1000.0 * face;          // each face its own patch of the texture
        }
        double nm[3] = {n0[0], n0[1], n0[2]};
        if (S.tex.on()) {                                     // the wall's own slopes here: n = n0 - grad h
          double g1, g2;
          if (S.grid) { const int face = int(std::floor(s2 / 1000.0 + 0.5)); S.grid->lookup(face, hp[2], s2 - 1000.0 * face, g1, g2); }
          else texSlope(S.tex, hp[2], s2, g1, g2);
          nm[0] -= g2 * t2[0]; nm[1] -= g2 * t2[1]; nm[2] -= g1;   // t1 = z
          const double L = std::sqrt(nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2]);
          for (double& v : nm) v /= L;
        }
        double rough = S.s.rough;
        if (S.s.sigmaH > 0) {                                  // the coherent (mirror) share at this angle and wavelength
          const double ci = std::fabs(d[0] * nm[0] + d[1] * nm[1] + d[2] * nm[2]);
          const double x = 4 * M_PI * S.s.sigmaH * ci / (lamNm * 1e-6);
          if (hashU(ix, uint64_t(8 * b + 6)) < std::exp(-x * x)) rough = 0;
        }
        if (rough > 0) {
          const double r0 = std::sqrt(-2 * std::log(u[0])), r2 = std::sqrt(-2 * std::log(u[2]));
          nm[0] += rough * r0 * std::cos(2 * M_PI * u[1]); nm[1] += rough * r0 * std::sin(2 * M_PI * u[1]); nm[2] += rough * r2 * std::cos(2 * M_PI * u[3]);
          const double L = std::sqrt(nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2]);
          for (double& v : nm) v /= L;
        }
        dn = d[0] * nm[0] + d[1] * nm[1] + d[2] * nm[2];
        if (rough == 0 && S.s.markA > 0 && dn > 0)
          gratingBounce(S.s, lamNm, d, nm, dn, hashU(ix, uint64_t(8 * b + 7)), dr, hp[2] * S.s.markCos + s2 * S.s.markSin);
        else for (int i = 0; i < 3; ++i) dr[i] = d[i] - 2 * dn * nm[i];
        fac = wallR(S.s, std::fabs(dn), lamNm);
      }
      // it must leave the wall, still heading for the sensor, off a facet that faced it
      if (!(dr[0] * n0[0] + dr[1] * n0[1] < 0 && dr[2] > 1e-6 && dn > 0)) return false;
      w *= fac;
      for (int i = 0; i < 3; ++i) { p[i] = hp[i]; d[i] = dr[i]; }
      bounced = true;
      if (touched) *touched |= 1u << si;
    }
    const double t = (S.zb - p[2]) / d[2];
    for (int i = 0; i < 3; ++i) p[i] += t * d[i];
  }
  return true;
}

// does the ray touch a wall at all, straight through the sections (no scattering)? the coarse pass
inline bool meetsWall(const std::vector<Section>& secs, const double p0[3], const double d[3]) {
  double p[3] = {p0[0], p0[1], p0[2]};
  for (const Section& S : secs) {
    if (d[2] <= 1e-9) return false;
    if (p[2] < S.za) { const double t = (S.za - p[2]) / d[2]; for (int i = 0; i < 3; ++i) p[i] += t * d[i]; }
    if (p[2] >= S.zb) continue;
    if (S.tube ? (p[0] * p[0] + p[1] * p[1] > S.r * S.r) : (std::fabs(p[0]) > S.bx || std::fabs(p[1]) > S.by)) return false;
    const double t = (S.zb - p[2]) / d[2];
    const double q[2] = {p[0] + t * d[0], p[1] + t * d[1]};
    if (S.tube ? (q[0] * q[0] + q[1] * q[1] > S.r * S.r) : (std::fabs(q[0]) > S.bx || std::fabs(q[1]) > S.by)) return true;
    p[0] = q[0]; p[1] = q[1]; p[2] = S.zb;
  }
  return false;
}

// ---------------------------------------------------------------- the lens: GhostLight's direct path, to its last surface
// as Tracer::traceRay(-1, -1, li, ux, uy, tX, tY, clip 1): the launch disc, every rim and the iris clip; Fresnel losses
inline bool exitRay(glc::Tracer& T, int li, float ux, float uy, double P[3], double D[3], double& w, bool disc = true) {
  const float tx = T.tX, ty = T.tY;
  if (disc && ux * ux + uy * uy > T.R0 * T.R0) return false;
  const float dzz = std::sqrt(std::max(1.0f - tx * tx - ty * ty, 1e-12f));
  float p[3] = {ux - tx / dzz * 12.0f, uy - ty / dzz * 12.0f, T.sZ[0] - 12.0f}, d[3] = {tx, ty, dzz}, h[3], n[3];
  float ww = 1.0f;
  const float lamNm = T.lam[li];
  for (int k = 0; k < T.nS; ++k) {
    if (T.isect(k, p, d, h, n) == 0) return false;
    if (k == T.stopIdx) { if (T.irisOK(h[0], h[1]) == 0) return false; }
    else if (h[0] * h[0] + h[1] * h[1] > T.sSA[k] * T.sSA[k]) return false;
    const float n1 = k > 0 ? T.sN[(k - 1) * glc::ML + li] : 1.0f, n2 = T.sN[k * glc::ML + li];
    const float na = d[2] < 0.0f ? n2 : n1, nb = d[2] < 0.0f ? n1 : n2;
    const float cosi = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
    const float eta = na / nb, kk = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (kk < 0.0f) return false;
    const float f = eta * cosi - std::sqrt(kk);
    float o[3] = {eta * d[0] + f * n[0], eta * d[1] + f * n[1], eta * d[2] + f * n[2]};
    const float L = std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
    for (int i = 0; i < 3; ++i) d[i] = o[i] / L;
    ww *= 1.0f - T.surfaceR(k, std::fabs(cosi), na, nb, lamNm);
    p[0] = h[0]; p[1] = h[1]; p[2] = h[2];
  }
  for (int i = 0; i < 3; ++i) { P[i] = p[i]; D[i] = d[i]; }
  const double L = std::sqrt(D[0] * D[0] + D[1] * D[1] + D[2] * D[2]);
  for (int i = 0; i < 3; ++i) D[i] /= L;
  w = ww;
  return true;
}

// ---------------------------------------------------------------- image filters
inline void parallelRows(int n, int threads, const std::function<void(int)>& f) {
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back([&]() { for (int i; (i = next++) < n;) f(i); });
  for (auto& th : pool) th.join();
}

// spread over a disc of radius r px (soft edge: clip(r + 0.5 - distance, 0, 1)), within rows/cols [y0, y1) x [x0, x1)
inline void discBlur(std::vector<float>& a, int W, int H, double r, int threads) {
  if (r < 0.5) return;
  const int k = int(std::ceil(r)) + 1;
  struct RowK { int full; std::vector<std::pair<int, float>> part; };
  std::vector<RowK> K(2 * k + 1);
  double sum = 0;
  for (int dy = -k; dy <= k; ++dy) {
    RowK& R = K[dy + k]; R.full = -1;
    for (int dx = -k; dx <= k; ++dx) {
      const double v = std::min(1.0, std::max(0.0, r + 0.5 - std::hypot(double(dx), double(dy))));
      sum += v;
      if (v >= 1.0) R.full = std::max(R.full, std::abs(dx));
    }
    for (int dx = -k; dx <= k; ++dx) {
      const double v = std::min(1.0, std::max(0.0, r + 0.5 - std::hypot(double(dx), double(dy))));
      if (v > 0 && v < 1.0) R.part.push_back({dx, float(v)});
      else if (v >= 1.0 && std::abs(dx) > R.full) R.part.push_back({dx, 1.0f});
    }
  }
  // per row prefix sums (double), per channel
  std::vector<double> P(size_t(H) * (W + 1) * 3, 0.0);
  parallelRows(H, threads, [&](int y) {
    double s[3] = {0, 0, 0};
    for (int x = 0; x < W; ++x) for (int c = 0; c < 3; ++c) { s[c] += a[(size_t(y) * W + x) * 3 + c]; P[(size_t(y) * (W + 1) + x + 1) * 3 + c] = s[c]; }
  });
  std::vector<float> o(a.size(), 0.0f);
  const double inv = 1.0 / sum;
  parallelRows(H, threads, [&](int y) {
    for (int dy = -k; dy <= k; ++dy) {
      const int yy = y + dy;
      if (yy < 0 || yy >= H) continue;
      const RowK& R = K[dy + k];
      const double* pr = &P[size_t(yy) * (W + 1) * 3];
      const float* ar = &a[size_t(yy) * W * 3];
      for (int x = 0; x < W; ++x) {
        float* d = &o[(size_t(y) * W + x) * 3];
        if (R.full >= 0) {
          const int x0 = std::max(0, x - R.full), x1 = std::min(W, x + R.full + 1);
          for (int c = 0; c < 3; ++c) d[c] += float((pr[size_t(x1) * 3 + c] - pr[size_t(x0) * 3 + c]) * inv);
        }
        for (const auto& q : R.part) {
          const int xx = x + q.first;
          if (xx < 0 || xx >= W) continue;
          for (int c = 0; c < 3; ++c) d[c] += float(q.second * inv) * ar[size_t(xx) * 3 + c];
        }
      }
    }
  });
  a.swap(o);
}

// A picture wider than HD: how many times. The smoothing that takes the sampling noise out is set in pixels at HD; without this
// a 4K frame had the same rays for four times the pixels and twice the grain, new at every move of the light (2026-12-21).
inline double pictureScale(int W) { return std::max(1.0, W / 1920.0); }

inline void gaussBlur(std::vector<float>& a, int W, int H, double sigma, int threads) {
  if (sigma < 0.3) return;
  const int k = int(std::ceil(3 * sigma));
  std::vector<float> g(2 * k + 1);
  double s = 0;
  for (int i = -k; i <= k; ++i) { g[i + k] = float(std::exp(-0.5 * i * i / (sigma * sigma))); s += g[i + k]; }
  for (float& v : g) v = float(v / s);
  std::vector<float> t(a.size(), 0.0f);
  parallelRows(H, threads, [&](int y) {
    for (int x = 0; x < W; ++x) {
      float acc[3] = {0, 0, 0};
      for (int i = -k; i <= k; ++i) { const int xx = std::min(W - 1, std::max(0, x + i)); const float* p = &a[(size_t(y) * W + xx) * 3]; for (int c = 0; c < 3; ++c) acc[c] += g[i + k] * p[c]; }
      for (int c = 0; c < 3; ++c) t[(size_t(y) * W + x) * 3 + c] = acc[c];
    }
  });
  parallelRows(H, threads, [&](int y) {
    for (int x = 0; x < W; ++x) {
      float acc[3] = {0, 0, 0};
      for (int i = -k; i <= k; ++i) { const int yy = std::min(H - 1, std::max(0, y + i)); const float* p = &t[(size_t(yy) * W + x) * 3]; for (int c = 0; c < 3; ++c) acc[c] += g[i + k] * p[c]; }
      for (int c = 0; c < 3; ++c) a[(size_t(y) * W + x) * 3 + c] = acc[c];
    }
  });
}

// ---------------------------------------------------------------- the body as sections, for a filled tracer
inline std::vector<Section> bodySections(const Settings& S, const glc::Tracer& T, int threads = 1) {
  const double zRear = T.sZ[T.nS - 1];
  Surface adapter; adapter.rough = 10.0 * M_PI / 180;          // the adapter's bore: matte black paint
  Surface body;
  if (S.finish == kSatin) { body.rough = 6.0 * M_PI / 180; body.sigmaH = 1e-3 * std::max(0.01f, S.microUm); }
  else if (S.finish == kMatte) body.rough = 10.0 * M_PI / 180;
  else body.lambert = 0.01;
  if (S.markDepthUm > 0) {                                    // tool marks on every wall (only a mirror share shows them)
    for (Surface* f : {&adapter, &body}) {
      f->markA = 0.5e-3 * std::min(3.0, double(S.markDepthUm));
      f->markPitch = 1e-3 * std::min(1000.0, std::max(2.0, double(S.markPitchUm)));
      const double ang = std::min(90.0, std::max(-90.0, double(S.markAngleDeg))) * M_PI / 180;
      f->markCos = std::cos(ang); f->markSin = std::sin(ang);
      f->markJitter = std::min(5.0, std::max(0.0, double(S.markJitter)));   // (past 1 the spacing is held at a fifth or more)
      if (f->markJitter > 0) f->seedXi(17 + 31 * S.textureSeed);
    }
  }
  if (S.dyeCast != 0 && S.finish != kFlocked) adapter.dye = body.dye = std::min(1.0, std::max(-1.0, double(S.dyeCast)));
  const double tex = std::max(0.0, double(S.textureDeg)) * M_PI / 180;
  const double mount = std::max(1.0, double(S.mountToSensor));
  const double sd = S.shutter ? std::min(std::max(0.5, double(S.shutterDepth)), mount - 0.5) : 6.0;
  std::vector<Section> v;
  Section a; a.tube = true; a.za = zRear; a.zb = -mount; a.r = 0.5 * S.throatW; a.s = adapter;
  Section b; b.za = -mount; b.zb = -sd; b.bx = 0.5 * S.throatW; b.by = 0.5 * S.throatH; b.s = body;
  if (S.finish != kFlocked) b.tex.make(tex, 23 + 101 * S.textureSeed);
  v.push_back(a); v.push_back(b);
  if (S.shutter) {
    Section c; c.za = -sd; c.zb = -0.3; c.bx = S.halfX + S.shutterMargin; c.by = 0.5 * S.sensorH + S.shutterMargin; c.s = body;
    if (S.finish != kFlocked) c.tex.make(tex, 37 + 101 * S.textureSeed);
    v.push_back(c);
  }
  std::vector<Section> out;                                   // a rear element inside the body starts the walls there
  for (Section& s : v) { s.za = std::max(s.za, zRear); if (s.zb > s.za) out.push_back(s); }
  for (Section& s : out) if (!s.tube && s.tex.on()) s.grid = bakeTex(s, threads);
  return out;
}

// ---------------------------------------------------------------- a hood or matte box in front of the lens
// GhostLight's own hood (gl_hood.h): its opening, hoodDepth in front of the front vertex, is as wide as the front
// element's clear aperture plus what the frame's edges (plus the clearance) sweep across that depth, so it never
// vignettes the frame; a ray from the light that meets the front element at (u, v) crosses the opening's plane at
// (u, v) - (tX, tY) / tZ depth. The same fit (16 lights a side round the frame edge, cached per lens, iris and frame) and
// the same float test as GhostLight's ghost trace, so inside GhostLight the body flare and the ghosts see one hood.
struct Hood {
  glc::Hood g;
  int type = 0; double L = 0, hx = 0, hy = 0;                // (as the Result reports it: a round one's radius in hx, hy)
  bool passes(double u, double v, double tx, double ty) const { return glc::hoodPasses(g, float(u), float(v), float(tx), float(ty)); }
};
inline Hood makeHood(const Settings& S, const glc::Tracer& T) {
  Hood h;
  h.g = glc::fitHood(T, S.hood, S.hoodDepth, S.hoodMarginDeg, T.halfX, T.halfY);
  h.type = h.g.type; h.L = h.g.L; h.hx = h.g.X; h.hy = h.g.Y;
  return h;
}

// ---------------------------------------------------------------- the render
inline bool render(const glc::LensData& L, const Settings& S, Result& R, std::string& err,
                   const std::function<bool()>& aborted = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  if (S.W < 2 || S.H < 2) { err = "empty format"; return false; }
  const int threads = S.threads > 0 ? S.threads : int(std::max(1u, std::thread::hardware_concurrency()));
  const glc::SpectralTable& sp = glc::spectralTable(S.space, std::max(3, std::min(S.nL, glc::ML)));
  glc::Settings G;
  G.W = S.W; G.H = S.H; G.halfX = S.halfX; G.lightX = S.lightX; G.lightY = S.lightY;
  G.fno = S.fno; G.blades = S.blades; G.irisRotDeg = S.rotDeg; G.clearStop = S.clearStop;
  G.bladeCurve = std::max(0.0f, std::min(1.0f, S.bladeCurve)); G.bladeWear = std::max(0.0f, std::min(1.0f, S.bladeWear));
  G.bladeSeed = std::max(0, std::min(10, S.bladeSeed));
  G.nL = sp.n; G.space = S.space; G.maxGhosts = 1;
  G.coat.preset = std::max(0, std::min(8, S.coatPreset)); G.coat.seed = std::max(0, std::min(10, S.coatSeed));
  glc::Tracer T;
  glc::fillCommon(T, L, sp, G);
  if (S.rimScale != 1.0f) { for (int k = 0; k < T.nS; ++k) if (k != T.stopIdx) T.sSA[k] *= S.rimScale; T.R0 = T.sSA[0]; }
  T.init();
  R = Result(); R.W = S.W; R.H = S.H; R.rgb.assign(size_t(S.W) * S.H * 3, 0.0f);
  // GhostLight's units: the direct beam ON AXIS (its luminance) is the light's energy
  double eAxis = 0;
  {
    glc::Tracer A = T; A.lightX = 0.5f * S.W; A.lightY = 0.5f * S.H; A.init();
    for (int l = 0; l < A.nL; ++l) eAxis += double(A.directEnergy(l)) * A.cmf[l * 3 + 1];
  }
  if (!(eAxis > 1e-12)) { err = "no light gets through this lens on axis"; return false; }
  // the camera's white balance: the IR-cut filter at normal incidence is neutral
  double wb[3] = {1, 1, 1};
  if (S.ircut != kNoFilter) {
    double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    for (int l = 0; l < sp.n; ++l) for (int c = 0; c < 3; ++c) { a[c] += sp.cmf[l * 3 + c]; b[c] += sp.cmf[l * 3 + c] * irCut(S.ircut, sp.lam[l], 1.0); }
    for (int c = 0; c < 3; ++c) wb[c] = std::fabs(b[c]) > 1e-12 ? a[c] / b[c] : 1.0;
  }
  const std::vector<Section> secs = bodySections(S, T, threads);
  if (secs.empty()) return true;
  const Hood hood = makeHood(S, T);
  R.hood[0] = hood.type; R.hood[1] = hood.L; R.hood[2] = hood.hx; R.hood[3] = hood.hy;
  // the canvas: the frame plus room for the light's disc and the smoothing to pull light in from outside it
  const double efl = std::fabs(double(L.efl));
  const double rDisc = S.lightSizeDeg > 0 ? efl * std::tan(0.5 * S.lightSizeDeg * M_PI / 180) / (2.0 * S.halfX) * S.W : 0.0;
  const double big = pictureScale(S.W), smooth = std::max(0.0f, S.smoothPx) * big;
  const int pad = int(std::ceil(rDisc + 3.0 * smooth)) + 2;
  const int CW = S.W + 2 * pad, CH = S.H + 2 * pad;
  std::vector<float> canvas(size_t(CW) * CH * 3, 0.0f);
  // the pupil: the direct bundle's box at this light (GhostLight's), a little wider
  const float bw = T.pbox[2] - T.pbox[0], bh = T.pbox[3] - T.pbox[1];
  if (!(bw > 0 && bh > 0)) return true;
  const float u0 = T.pbox[0] - 0.02f * bw, v0 = T.pbox[1] - 0.02f * bh, uw = 1.04f * bw, vh = 1.04f * bh;
  // coarse pass: which cells of the pupil send light into a wall (mid wavelength, no scattering), with a cell's margin
  const int NC = 64;
  std::vector<char> hit(NC * NC, 0), mark(NC * NC, 0);
  parallelRows(NC, threads, [&](int j) {
    glc::Tracer Tt = T;
    for (int i = 0; i < NC; ++i) {
      double p[3], d[3], w;
      for (int s = 0; s < 4 && !hit[j * NC + i]; ++s) {     // 4 rays a cell
        const float u = u0 + uw * (i + 0.25f + 0.5f * (s & 1)) / NC, v = v0 + vh * (j + 0.25f + 0.5f * (s >> 1)) / NC;
        if (hood.passes(u, v, Tt.tX, Tt.tY) && exitRay(Tt, Tt.nL / 2, u, v, p, d, w, S.launchDisc) && meetsWall(secs, p, d)) hit[j * NC + i] = 1;
      }
    }
  });
  int nMark = 0;
  for (int j = 0; j < NC; ++j) for (int i = 0; i < NC; ++i) {
    bool m = false;
    for (int b = -1; b <= 1 && !m; ++b) for (int a = -1; a <= 1 && !m; ++a) {
      const int jj = j + b, ii = i + a;
      if (jj >= 0 && ii >= 0 && jj < NC && ii < NC && hit[jj * NC + ii]) m = true;
    }
    mark[j * NC + i] = m; nMark += m;
  }
  if (!nMark) { R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); return true; }
  std::vector<int> cells;
  for (int c = 0; c < NC * NC; ++c) if (mark[c]) cells.push_back(c);
  // fine pass: sub x sub jittered samples a marked cell, every wavelength through the same sample
  const int sub = std::max(1, (int(std::max(16, S.rays) * std::sqrt(big)) + NC / 2) / NC), n = NC * sub;
  const double du = double(uw) / n, dv = double(vh) / n;
  const double norm = du * dv / (M_PI * double(T.R0) * T.R0) / eAxis;
  double kc[glc::ML][3];
  for (int l = 0; l < sp.n; ++l) for (int c = 0; c < 3; ++c) kc[l][c] = sp.cmf[l * 3 + c] * S.light[c] * wb[c] * norm;
  const int maxB = std::max(1, std::min(16, S.bounces));
  // tool marks spread the wavelengths apart, so each ray then takes its own wavelength across its band (the same offset
  // in every band, so the bands stay in step); its colour weight is the bands' weights interpolated there
  const bool marks = S.markDepthUm > 0 && S.finish == kSatin;
  const double band = sp.n > 1 ? double(sp.lam[sp.n - 1] - sp.lam[0]) / (sp.n - 1) : 0.0;
  std::mutex lock;
  std::atomic<int> next{0};
  std::atomic<bool> stop{false};
  std::atomic<long long> traced{0};
  double wallLum = 0, secAll[4] = {0, 0, 0, 0};
  struct Dep { float x, y, c[3]; };
  auto worker = [&]() {
    glc::Tracer Tt = T;
    std::vector<Dep> dep;
    dep.reserve(1 << 16);
    double lum = 0, secLum[4] = {0, 0, 0, 0};
    long long nt = 0;
    auto flush = [&]() {
      std::lock_guard<std::mutex> lk(lock);
      for (const Dep& q : dep) {
        const float px = q.x - 0.5f + pad, py = q.y - 0.5f + pad;
        const int ix = int(std::floor(px)), iy = int(std::floor(py));
        if (ix < 0 || iy < 0 || ix >= CW - 1 || iy >= CH - 1) continue;
        const float fx = px - ix, fy = py - iy;
        for (int k = 0; k < 4; ++k) {
          const float wt = ((k & 1) ? fx : 1.0f - fx) * ((k >> 1) ? fy : 1.0f - fy);
          float* o = &canvas[((size_t(iy) + (k >> 1)) * CW + ix + (k & 1)) * 3];
          o[0] += wt * q.c[0]; o[1] += wt * q.c[1]; o[2] += wt * q.c[2];
        }
      }
      dep.clear();
    };
    for (int ci; !stop && (ci = next++) < int(cells.size());) {
      if (aborted && (ci & 7) == 0 && aborted()) { stop = true; break; }
      const int cj = cells[ci] / NC, cx = cells[ci] % NC;
      for (int b = 0; b < sub; ++b) for (int a = 0; a < sub; ++a) {
        const int gx = cx * sub + a, gy = cj * sub + b;
        const uint64_t id = uint64_t(gy) * uint64_t(n) + uint64_t(gx);
        const float u = float(u0 + (gx + hashU(id, 1001)) * du), v = float(v0 + (gy + hashU(id, 1002)) * dv);
        if (!hood.passes(u, v, Tt.tX, Tt.tY)) continue;
        // the lens at three wavelengths (both ends and the middle); between them its exit ray is a quadratic in the
        // wavelength (glass dispersion is smooth) -- unless one of the three is clipped, then every wavelength is traced
        const int nL = Tt.nL, la[3] = {0, nL / 2, nL - 1};
        double ap[3][3], ad[3][3], aw[3];
        bool interp = !S.exactSpectral && nL > 3;
        for (int k = 0; k < 3 && interp; ++k) interp = exitRay(Tt, la[k], u, v, ap[k], ad[k], aw[k], S.launchDisc);
        nt += interp ? 3 : nL;
        const double off = marks ? hashU(id, 1003) - 0.5 : 0.0;
        for (int l = 0; l < nL; ++l) {
          double p[3], d[3], w;
          const double lam = Tt.lam[l] + off * band;
          double kl[3] = {kc[l][0], kc[l][1], kc[l][2]}, gl = Tt.cmf[l * 3 + 1];
          if (marks) {                                         // the band weights, linear between the band centres
            const double f = std::min(std::max((lam - Tt.lam[0]) / band, 0.0), double(nL - 1));
            const int i0 = std::min(int(f), nL - 2); const double a = f - i0;
            for (int c = 0; c < 3; ++c) kl[c] = (1 - a) * kc[i0][c] + a * kc[i0 + 1][c];
            gl = (1 - a) * Tt.cmf[i0 * 3 + 1] + a * Tt.cmf[(i0 + 1) * 3 + 1];
          }
          if (interp) {
            const double x = lam, x0 = Tt.lam[la[0]], x1 = Tt.lam[la[1]], x2 = Tt.lam[la[2]];
            const double c0 = (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2)), c1 = (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2)), c2 = (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1));
            for (int i = 0; i < 3; ++i) { p[i] = c0 * ap[0][i] + c1 * ap[1][i] + c2 * ap[2][i]; d[i] = c0 * ad[0][i] + c1 * ad[1][i] + c2 * ad[2][i]; }
            const double L = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (double& q : d) q /= L;
            w = c0 * aw[0] + c1 * aw[1] + c2 * aw[2];
          } else if (!exitRay(Tt, l, u, v, p, d, w, S.launchDisc)) continue;
          bool bounced = false; unsigned touched = 0;
          if (!throughBody(secs, maxB, S.passThrough, lam, id, p, d, w, bounced, &touched) || !bounced || w <= 0) continue;
          const double t = (0.0 - p[2]) / d[2];
          if (!(t > 0)) continue;
          w *= irCut(S.ircut, lam, d[2]);
          const float px = Tt.toPxX(float(p[0] + t * d[0])), py = Tt.toPxY(float(p[1] + t * d[1]));
          Dep q{px, py, {float(w * kl[0]), float(w * kl[1]), float(w * kl[2])}};
          if (px >= 0 && py >= 0 && px <= S.W && py <= S.H) {
            const double e = w * gl * norm;
            lum += e;
            for (int k = 0; k < 4; ++k) if (touched & (1u << k)) secLum[k] += e;
          }
          dep.push_back(q);
          if (dep.size() >= (1u << 16)) flush();
        }
      }
    }
    flush();
    std::lock_guard<std::mutex> lk(lock);
    wallLum += lum; traced += nt;
    for (int k = 0; k < 4; ++k) secAll[k] += secLum[k];
  };
  {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }
  if (stop) { err = "aborted"; return false; }
  // the light's disc, then the noise out -- on the lit part of the canvas (and as far as the filters reach)
  int bx0 = CW, by0 = CH, bx1 = -1, by1 = -1;
  for (int y = 0; y < CH; ++y) for (int x = 0; x < CW; ++x) {
    const float* q = &canvas[(size_t(y) * CW + x) * 3];
    if (q[0] != 0 || q[1] != 0 || q[2] != 0) { bx0 = std::min(bx0, x); bx1 = std::max(bx1, x); by0 = std::min(by0, y); by1 = std::max(by1, y); }
  }
  if (bx1 >= bx0) {
    const int m = int(std::ceil(rDisc)) + 2 + int(std::ceil(3.0 * smooth));
    bx0 = std::max(0, bx0 - m); by0 = std::max(0, by0 - m); bx1 = std::min(CW - 1, bx1 + m); by1 = std::min(CH - 1, by1 + m);
    const int sw = bx1 - bx0 + 1, sh = by1 - by0 + 1;
    std::vector<float> part(size_t(sw) * sh * 3);
    for (int y = 0; y < sh; ++y) std::copy(&canvas[(size_t(y + by0) * CW + bx0) * 3], &canvas[(size_t(y + by0) * CW + bx0 + sw) * 3], &part[size_t(y) * sw * 3]);
    discBlur(part, sw, sh, rDisc, threads);
    gaussBlur(part, sw, sh, smooth, threads);
    for (int y = 0; y < sh; ++y) std::copy(&part[size_t(y) * sw * 3], &part[size_t(y + 1) * sw * 3], &canvas[(size_t(y + by0) * CW + bx0) * 3]);
  }
  for (int y = 0; y < S.H; ++y)
    std::copy(&canvas[(size_t(y + pad) * CW + pad) * 3], &canvas[(size_t(y + pad) * CW + pad + S.W) * 3], &R.rgb[size_t(y) * S.W * 3]);
  R.wallShare = wallLum;
  for (int k = 0; k < 4; ++k) R.sectionShare[k] = wallLum > 0 ? secAll[k] / wallLum : 0;
  R.rays = traced;
  R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace bf
