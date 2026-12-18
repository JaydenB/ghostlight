// Metal aperture rings: light that lands on the iris instead of going through it, and what the glass makes of it
// ("narcissus"). An iris is a real object: a fixed plate with a round hole, and blades that lie over each other in a ring.
// The more a lens is stopped down, the more metal the beam lands on. Each ring ghost has two mirrors, one of them the metal:
//
//   front   the beam hits the FRONT of the rings, goes back to a surface q ahead of the iris, and from there on through
//           the opening to the sensor: path (q, stop)
//   rear    the beam goes through the opening, turns at a surface p behind it, and lands on the BACK of the rings, which
//           send it to the sensor with the opening cut out of it: path (stop, p)
//
// The rings are solid (dev/gen.py, METAL): every blade is a thin plate of its own that leans on the next, casts a contact
// shadow on it and has an edge worn round; its surface is a height map of grain, brushing and scratches, and a point sends
// light on only as its own slope says. This file says what the metal is made of, how the blades lie, and which paths there
// are. One header for every backend.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace glc {

// The metal's finish. Reflectances are thin films over iron by the Fresnel equations (kIron, kMagnetite: tabulated optical
// constants, rounded, so good to a few percent of themselves); the lobe widths and the "worn" mix are my estimates of real blades.
struct RingFinish { const char* name; double oxideNm, steelShare, paint, lobeDeg, grain; };
constexpr RingFinish kRingFinishes[] = {
  {"black paint", 0, 0, 1, 6.0, 0.35},                  // the paint's own surface reflection (n 1.5), broad
  {"blackened steel", 400, 0, 0, 1.0, 0.6},            // a thick black oxide: magnetite alone, satin
  {"worn blades", 400, 0.25, 0, 0.35, 0.65},             // the same with a quarter of it rubbed down to steel: grey
  {"blued steel", 62, 0, 0, 0.35, 0.6},                 // a thin temper oxide: steel blue
  {"bare steel", 0, 1, 0, 0.22, 0.6},                   // polished
};
constexpr int kRingFinishCount = int(sizeof(kRingFinishes) / sizeof(kRingFinishes[0]));

struct RingSettings {
  bool on = false;
  int finish = 2;                // kRingFinishes
  float wear = 1.0f;             // the surface: 0 a clean flat plate, 1 grain, scratches and wear as the finish says
  int seed = 0;
  float gain = 1.0f;
  float thickMm = 0.08f;         // a blade's thickness; the blades lean on each other by it
  int facets = 96;               // directions sampled over the finish's scatter (kMaxFacets at most; previews take 24)
};
constexpr double kPlateMm = 0.35;  // how far the fixed plate sits in front of the blades (and the other one behind them)

inline double ringLerp(const double (*t)[3], int n, double lam, int c) {
  if (lam <= t[0][0]) return t[0][c];
  for (int i = 1; i < n; ++i) if (lam <= t[i][0]) { const double f = (lam - t[i - 1][0]) / (t[i][0] - t[i - 1][0]); return t[i - 1][c] + f * (t[i][c] - t[i - 1][c]); }
  return t[n - 1][c];
}
// nm, n, k
constexpr double kIron[7][3] = {{400, 2.45, 2.50}, {450, 2.60, 2.70}, {500, 2.75, 2.85}, {550, 2.87, 2.95}, {600, 2.90, 3.05}, {650, 2.90, 3.15}, {700, 2.88, 3.28}};
constexpr double kMagnetite[4][3] = {{400, 2.30, 0.62}, {500, 2.42, 0.45}, {600, 2.40, 0.36}, {700, 2.34, 0.40}};

inline double ringReflectance(const RingFinish& F, double lam) {
  using C = std::complex<double>;
  const C air(1.0, 0.0), iron(ringLerp(kIron, 7, lam, 1), ringLerp(kIron, 7, lam, 2)), ox(ringLerp(kMagnetite, 4, lam, 1), ringLerp(kMagnetite, 4, lam, 2));
  auto r = [](C a, C b) { return (a - b) / (a + b); };                     // (n + ik, light going as exp(+ikz))
  const double steel = std::norm(r(air, iron));
  if (F.paint > 0) return 0.04;
  if (F.oxideNm <= 0) return steel;
  const C ph = std::exp(C(0, 1) * (4.0 * M_PI * F.oxideNm / lam) * ox), a = r(air, ox), b = r(ox, iron);
  const double film = std::norm((a + b * ph) / (1.0 + a * b * ph));
  return film + F.steelShare * (steel - film);
}

// The finish is sampled by `lobes` mirror-sharp facets. Between one facet and the next a ring ghost moves by a gap that
// differs a great deal from path to path, so each path is also blurred by kLobeBlur of the finish's own lobe, and the
// facets spread the rest (the two add up to it).
constexpr double kLobeBlur = 0.40;
constexpr int kMaxFacets = 96;

// The facets: close together around the mirror angle, where most of the light is, and reaching 4.5 lobes out, where only
// the scratches and the blades' edges send any. Each stands for the slopes nearest it; the weights make a surface of any
// slope average 1 over all of them.
template <class K>
void ringFacets(K& k, double sig, int n) {
  std::vector<double> x(n), y(n), s(n), w(n);
  const double R = 4.5 * sig, g = 0.75;
  for (int i = 0; i < n; ++i) {
    const double u = (i + 0.5) / n, r = R * std::pow(u, g), A = 2 * M_PI * r * g * R * std::pow(r / R, 1 - 1 / g) / n, a = i * 2.399963229728653;
    x[i] = r * std::cos(a); y[i] = r * std::sin(a); s[i] = std::sqrt(0.64 * A + 0.0144 * sig * sig); w[i] = A;
  }
  for (int it = 0; it < 40; ++it) {
    std::vector<double> S(n, 0.0);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { const double dx = x[i] - x[j], dy = y[i] - y[j]; S[i] += w[j] / (2 * M_PI * s[j] * s[j]) * std::exp(-0.5 * (dx * dx + dy * dy) / (s[j] * s[j])); }
    for (int i = 0; i < n; ++i) if (i < n * 0.85) w[i] /= std::sqrt(S[i]);          // (the outermost ones have no neighbours outside)
  }
  for (int i = 0; i < n; ++i) { k.mFacet[4 * i] = float(x[i]); k.mFacet[4 * i + 1] = float(y[i]); k.mFacet[4 * i + 2] = float(s[i]); k.mFacet[4 * i + 3] = float(w[i] * n); }        // (a light brings 1 / n of the light to each)
}

// Turns a filled, initialised tracer into the rings' own: its ghost paths become every glass surface against the metal, one
// path for each piece of it (each blade, and the plate). Returns whether there is anything to render.
template <class K>
bool setRings(K& k, const RingSettings& R, int lobes) {
  const RingFinish& F = kRingFinishes[std::max(0, std::min(R.finish, kRingFinishCount - 1))];
  for (int l = 0; l < k.nL; ++l) k.mR[l] = float(ringReflectance(F, k.lam[l]));
  k.mLobe = float(F.lobeDeg * M_PI / 180 * std::sqrt(1 - kLobeBlur * kLobeBlur)); k.mLobeN = std::max(1, std::min(lobes, kMaxFacets));
  k.mTex = float(std::max(0.0f, std::min(R.wear, 1.5f)) * F.grain); k.mSeed = R.seed & 63; k.mThick = R.thickMm; k.mPlate = float(kPlateMm);
  if (k.mLobeN > 1) ringFacets(k, k.mLobe, k.mLobeN);
  const bool each = k.blades >= 3 && k.blades <= 16;
  for (float& v : k.mSlope) v = 0.0f;
  if (each) {
    // each blade climbs by its own thickness from where the one before lies on it to where it lies on the next itself
    const double rm = 0.5 * (std::min<double>(k.irisSemi, k.irisClear > 0 ? k.irisClear : k.irisSemi) + (k.irisClear > 0 ? k.irisClear : 1.5 * k.irisSemi));
    const double t = R.thickMm * k.blades / (2 * M_PI * std::max(rm, 0.1));
    for (int b = 0; b < k.blades; ++b) {
      const double a = k.irisRot + (b + 0.5) * 2 * M_PI / k.blades;
      double sa = t * std::sin(a), sb = -t * std::cos(a);
      if (k.bladeWear) { sa += 0.15 * k.bladeDA[b]; sb += 0.25 * k.bladeDR[b]; }   // "uneven blades": bent ones too
      k.mSlope[2 * b] = float(sa); k.mSlope[2 * b + 1] = float(sb);
    }
  }
  std::vector<int> part;
  if (!each) part.push_back(0);
  else { for (int b = 1; b <= k.blades; ++b) part.push_back(b); if (k.irisClear > 0.0f) part.push_back(255); }
  k.nG = 0;
  const int st = k.stopIdx, mid = k.nL / 2;
  for (int s = 0; s < k.nS; ++s) {
    if (s == st) continue;
    const float n1 = s > 0 ? k.sN[(s - 1) * ML + mid] : 1.0f, n2 = k.sN[s * ML + mid];
    if (std::fabs(n1 - n2) < 1e-4f) continue;                              // nothing to reflect
    for (int b : part) {
      if (k.nG >= MG) break;
      k.gQ[k.nG] = s < st ? s : st; k.gP[k.nG] = (s < st ? st : s) | (b << 8); ++k.nG;
    }
  }
  return k.nG > 0;
}

// how far a ring path's light moves on the sensor when the metal tilts: mm per unit of slope, rms over both tilts, across
// and up the frame. Measured with the rays that make the ghost (or, where none is found, any that get through the glass).
template <class K>
void ringTravel(const K& k0, int q, int p, float tx, float ty, double& sx, double& sy) {
  K& k = const_cast<K&>(k0);
  const float keep[2] = {k.mFacet[0], k.mFacet[1]}; const int keepN = k.mLobeN;
  const int li = k.nL / 2, n = 48;
  sx = sy = 0; double w = 0;
  k.mLobeN = 2;                                   // (one mirror-flat sheet, tilted by facet 0)
  for (int pass = 0; pass < 2 && w <= 0; ++pass)
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const float u = k.R0 * (2 * (i + 0.5f) / n - 1), v = k.R0 * (2 * (j + 0.5f) / n - 1);
      float o[10], a[10], b[10];
      if (u * u + v * v > k.R0 * k.R0) continue;
      k.mFacet[0] = k.mFacet[1] = 0;
      if (k.traceRay(q, p & 255, li, u, v, tx, ty, pass ? 0 : 1, o) != 1) continue;
      const float d = 2e-3f;
      k.mFacet[0] = d; k.mFacet[1] = 0; if (k.traceRay(q, p & 255, li, u, v, tx, ty, 0, a) != 1) continue;
      k.mFacet[0] = 0; k.mFacet[1] = d; if (k.traceRay(q, p & 255, li, u, v, tx, ty, 0, b) != 1) continue;
      auto sq = [&](float m, float c) { const double z = (double(m) - c) / d; return std::min(z * z, 4e6); };
      sx += o[2] * (sq(a[0], o[0]) + sq(b[0], o[0])); sy += o[2] * (sq(a[1], o[1]) + sq(b[1], o[1])); w += o[2];
    }
  k.mFacet[0] = keep[0]; k.mFacet[1] = keep[1]; k.mLobeN = keepN;
  if (w > 0) { sx = std::sqrt(sx / w); sy = std::sqrt(sy / w); }
}

// a W x H x 3 image blurred by a Gaussian of sx, sy pixels
template <class For>
void ringBlur(std::vector<float>& im, int W, int H, double sx, double sy, int threads, const For& parallel) {
  auto taps = [](double s) {
    std::vector<float> t; const int r = int(std::ceil(3 * s)); double sum = 0;
    for (int i = -r; i <= r; ++i) sum += std::exp(-0.5 * i * i / (s * s));
    for (int i = -r; i <= r; ++i) t.push_back(float(std::exp(-0.5 * i * i / (s * s)) / sum));
    return t;
  };
  std::vector<float> o;
  if (sx > 0.3) {
    const std::vector<float> t = taps(sx); const int r = int(t.size()) / 2; o.assign(im.size(), 0.0f);
    parallel(H, threads, [&](int y) {
      const float* a = &im[size_t(y) * W * 3]; float* q = &o[size_t(y) * W * 3];
      for (int x = 0; x < W; ++x) for (int i = std::max(-r, -x); i <= std::min(r, W - 1 - x); ++i) for (int c = 0; c < 3; ++c) q[x * 3 + c] += t[size_t(i + r)] * a[(x + i) * 3 + c];
    });
    im.swap(o);
  }
  if (sy > 0.3) {
    const std::vector<float> t = taps(sy); const int r = int(t.size()) / 2; o.assign(im.size(), 0.0f);
    parallel(H, threads, [&](int y) {
      float* q = &o[size_t(y) * W * 3];
      for (int i = std::max(-r, -y); i <= std::min(r, H - 1 - y); ++i) { const float* a = &im[size_t(y + i) * W * 3]; const float f = t[size_t(i + r)]; for (int x = 0; x < W * 3; ++x) q[x] += f * a[x]; }
    });
    im.swap(o);
  }
}

}  // namespace glc
