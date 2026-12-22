// The starburst: the light's own image through the lens, on axis -- one point spread function for the whole frame.
//
//   PSF(lambda) = |FFT( A(x, y) exp(2 pi i W_lambda(x, y) / lambda) )|^2           (Fraunhofer, the entrance pupil)
//
//   A    the aperture as an on-axis light sees it: the round stop with the blades intruding by area (clear stop), times the
//        starburst's OWN obstacles -- dust, scratches, smear, hairs, and an obstacle image laid over the open stop (fixed on
//        the glass, so stopping down crops it). The ghosts' aperture blemishes are separate; both share the blades.
//   W    the lens's own on-axis wavefront error at that wavelength, from real rays (the transverse error at the sensor
//        integrates to W), focused as a photographer would: the defocus that makes green sharpest, for every wavelength.
//        Wide open it spreads the core into a round glow (with the lens's axial colour); stopped down it fades and the
//        blades' edges take over -- the rays.
//
// Speed. The pupil is drawn band-limited (blurred over SB_SIGMA cells, so nothing wraps in the FFT) at a modest size, the
// transform is read out to SB_FMAX cycles per cell with the blur's envelope undone, and past that reach the pattern carries
// on as measured tails: a smooth baseline per direction (the round part, 1 / r^3) and the rays as lines of constant width
// (1 / r^2). The near part is a small kernel; the tails are a few tables evaluated where the frame needs them. Nothing
// depends on where the light is, so a moving light never rebuilds anything. The core is kept: it is the light's image.
#pragma once
#include "gl_aperture.h"

namespace glc {

struct StarSettings {
  ApertureSettings marks;                 // dust, scratches, smear, hairs (and their seeds): the starburst's own
  float strokes = 0.0f, crack = 0.0f;     // drawn obstacles (V-Ray's obstacle images): bold strokes across the glass, a crack
  int seed = 0;                           // ... their set
  std::vector<float> image;               // an obstacle image: transmission 0..1, iw x ih, y up (empty: the drawn ones, if any)
  int iw = 0, ih = 0; double imageKey = 0;  // imageKey: a hash of the image (it keys the cache)
  float strength = 1.0f, scale = 1.0f, rotDeg = 0.0f;   // over the open stop: 1 = the image spans it; rotDeg turns every mark
  // The starburst's own lens, the same whatever lens prescription is chosen (tuning survives a lens change): an ideal lens
  // whose iris is fully open at fnoOpen (the frame's f-stop below it, or 0, shows it wide open), with a glow wide open
  // (spherical aberration, shrinking as the cube of the opening) and a colour fringe (axial colour, as the opening).
  float fnoOpen = 2.0f, glow = 0.5f, fringe = 0.5f;
};

constexpr int SB_NB = 6;                                              // wavelength bands (equal slices of 415..715 nm)
inline double sbLam(int b) { return 440.0 + 50.0 * b; }
constexpr double SB_SIGMA = 1.5;                                      // the pupil blurred over this many cells (in all, with
                                                                       // its edges' B-spline ramps: variance SB_SIGMA^2 + 1/12)
constexpr double SB_FMAX = 0.22;                                      // the table read to this many cycles per cell
constexpr int SB_ANG = 2048;                                          // tail directions

struct StarRay { double ang = 0, amp = 0, sig = 1, pw = 2, fImg = 0; };   // fImg: the obstacle image's share of it          // table frame: direction, level at r2 (per cell), width (cells),
                                                                      // its falloff between two rings (2: a line, 3: the round part)
struct StarBand {
  double lam = 0;                                                     // nm
  FarField F;                                                         // the near table (summed area) and its geometry
  double reach = 0, r2 = 0;                                           // cells of F: the read radius, the tails' reference
  std::vector<float> base;                                            // the tails' baseline at r2, per direction (per cell)
  std::vector<float> excess;                                          // what stands above it at r2, per direction (the rays)
  std::vector<StarRay> rays;
  std::vector<float> baseImg;                                         // the obstacle image's share of the baseline, per direction
  double norm = 0;                                                    // |FFT|^2 -> the table's level (1 / (n^2 x the pupil's light))
  std::vector<float> a2;                                              // the outer ring as read (before the rays were taken out)
};
struct StarSpot {                                                       // the lens's blur on axis, one band, pixels
  int R = 0; std::vector<float> g;                                    // (2R+1)^2, centre R, sums to 1 (empty: a point)
  double var = 0;                                                     // its variance along any one way (px^2)
};
struct Starburst {
  std::vector<StarBand> b;                                            // the aperture's diffraction (one table: every band)
  std::vector<StarSpot> spot;                                         // the lens's blur per band
  double focusMm = 0;                                                 // where the sensor sits for the sharpest core (from the lens's own)
  // the obstacle image's own softness (pupil-plane mm): a pixel (box, then bilinear) and a Gaussian; 0 = no image. Its
  // streaks fade past ~1 / imgPx cycles per mm (as V-Ray's obstacle images do): the tails follow it (starTails)
  double imgPx = 0, imgSg = 0;
  bool ok() const { return !b.empty(); }
  void clear() { b.clear(); spot.clear(); }
  int spotR() const { int r = 0; for (const StarSpot& s : spot) r = std::max(r, s.R); return r; }
};

namespace sb_detail {
// separable Gaussian blur of a complex raster (periodic), sigma in cells
inline void blur(std::vector<cf>& a, int n, double sigma, int threads) {
  const int R = int(std::ceil(3.5 * sigma));
  std::vector<float> k(2 * R + 1); double s = 0;
  for (int i = -R; i <= R; ++i) s += (k[i + R] = float(std::exp(-0.5 * i * i / (sigma * sigma))));
  for (float& v : k) v = float(v / s);
  std::vector<cf> t(a.size());
  parallelFor(n, threads, [&](int y) {
    const cf* r = &a[size_t(y) * n]; cf* o = &t[size_t(y) * n];
    for (int x = 0; x < n; ++x) { cf acc(0, 0); for (int i = -R; i <= R; ++i) acc += k[i + R] * r[(x + i + n) % n]; o[x] = acc; }
  });
  parallelFor(n, threads, [&](int x) {
    for (int y = 0; y < n; ++y) { cf acc(0, 0); for (int i = -R; i <= R; ++i) acc += k[i + R] * t[size_t((y + i + n) % n) * n + x]; a[size_t(y) * n + x] = acc; }
  });
}
inline double phiCdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
}  // namespace sb_detail

// |FFT|^2 of the field summed over bin x bin blocks (unshifted): the GPU's when it can, else here
inline bool sbPower(std::vector<cf>& field, int n, int bin, int threads, const std::function<bool(const std::vector<cf>&, int, int, std::vector<float>&)>& power,
                    const std::function<bool()>& aborted, std::vector<float>& pw) {
  const int m = n / bin;
  if (power && power(field, n, bin, pw) && pw.size() == size_t(m) * m) return true;
  fft2(field, n, n, false, threads);
  if (aborted && aborted()) return false;
  pw.assign(size_t(m) * m, 0.0f);
  parallelFor(m, threads, [&](int by) {
    float* o = &pw[size_t(by) * m];
    for (int y = by * bin; y < (by + 1) * bin; ++y) for (int x = 0; x < n; ++x) o[x / bin] += std::norm(field[size_t(y) * n + x]);
  });
  return true;
}
// the table's outer ring (fractions f0..f1 of the reach), by direction (SB_ANG), from binned power pw (m x m, unshifted)
inline void sbRing(const std::vector<float>& pw, int m, int bin, int n, double norm, double c4, double reach, double f0, double f1, int threads, std::vector<double>& v);

// The table of one band: |FFT|^2 of the field, binned, the blur's envelope undone to SB_FMAX (zero past it), summed area.
// power(field, n, bin, out): the GPU's |FFT|^2 summed over bin x bin blocks, unshifted; false = do it here.
inline bool starTable(const Pupil& P, std::vector<cf> field, double sigmaEff, int bin, int threads,
                      const std::function<bool(const std::vector<cf>&, int, int, std::vector<float>&)>& power, StarBand& B,
                      const std::function<bool()>& aborted) {
  const int n = P.R.n;
  bin = std::max(1, bin); while (bin > 1 && (n % (2 * bin) != 0)) bin /= 2;
  const int m = n / bin;
  FarField& F = B.F;
  F.n = m; F.bin = bin; F.dq = bin / (2 * P.R.half); F.org = (n / 2 + 0.5) / bin; F.half = P.R.half;
  for (int k = 0; k < 4; ++k) F.J[k] = P.J[k];
  const double det = P.J[0] * P.J[3] - P.J[1] * P.J[2];
  if (std::fabs(det) < 1e-9) { F.n = 0; return false; }
  F.iJ[0] = P.J[3] / det; F.iJ[1] = -P.J[1] / det; F.iJ[2] = -P.J[2] / det; F.iJ[3] = P.J[0] / det; F.detI = 1 / std::fabs(det);
  double e = 0;
  { std::vector<double> part(size_t(std::max(1, threads)), 0.0); const size_t N = field.size(), step = (N + part.size() - 1) / part.size();
    parallelFor(int(part.size()), threads, [&](int k) { double v = 0; for (size_t i = k * step; i < std::min(N, (k + 1) * step); ++i) v += std::norm(field[i]); part[k] = v; });
    for (double v : part) e += v; }
  if (!(e > 0)) { F.n = 0; return false; }
  std::vector<float> pw;
  if (!sbPower(field, n, bin, threads, power, aborted, pw) || (aborted && aborted())) { F.n = 0; return false; }
  // shift, normalise (the pupil's light = 1), undo the blur's envelope, and cut at SB_FMAX
  const double s = 1.0 / (double(n) * n * e), c4 = 4 * M_PI * M_PI * sigmaEff * sigmaEff;
  B.norm = s;
  std::vector<double> sh(size_t(m) * m);
  parallelFor(m, threads, [&](int y) {
    const int Y = (y + m / 2) % m;
    const double fy = (y - m / 2 + 0.5) * bin / double(n);
    for (int x = 0; x < m; ++x) {
      const double fx = (x - m / 2 + 0.5) * bin / double(n), f2 = fx * fx + fy * fy;
      sh[size_t(y) * m + x] = f2 <= SB_FMAX * SB_FMAX ? pw[size_t(Y) * m + (x + m / 2) % m] * s * std::exp(c4 * f2) : 0.0;
    }
  });
  B.reach = SB_FMAX * n / bin;
  // the tails, measured in two annuli just inside the reach
  {
    const int nb = SB_ANG; const double c = m / 2;
    auto at = [&](double x, double y) {                 // bilinear in the shifted table, cell centres at integer + 0.5
      x -= 0.5; y -= 0.5; const int i = int(std::floor(x)), j = int(std::floor(y)); const double a = x - i, b = y - j;
      auto g = [&](int u, int v) { return (u < 0 || v < 0 || u >= m || v >= m) ? 0.0 : sh[size_t(v) * m + u]; };
      return (1 - b) * ((1 - a) * g(i, j) + a * g(i + 1, j)) + b * ((1 - a) * g(i, j + 1) + a * g(i + 1, j + 1));
    };
    auto annulus = [&](double f0, double f1, std::vector<double>& v) {
      v.assign(nb, 0.0);
      parallelFor(nb, threads, [&](int i) {
        const double a = -M_PI + 2 * M_PI * i / nb, ca = std::cos(a), sa = std::sin(a); double acc = 0;
        for (int k = 0; k < 10; ++k) { const double r = (f0 + (f1 - f0) * k / 9.0) * B.reach; acc += at(c + r * ca, c + r * sa); }
        v[i] = acc / 10;
      });
    };
    std::vector<double> a1, a2; annulus(0.62, 0.72, a1); annulus(0.86, 0.96, a2);
    B.r2 = 0.91 * B.reach;
    const int w = std::max(3, nb / 90);
    auto baseOf = [&](const std::vector<double>& a) {          // a wide minimum, then a mean (the rays stand on it)
      std::vector<double> mn(nb), o(nb);
      for (int i = 0; i < nb; ++i) { double v = a[i]; for (int k = -w / 2; k <= w / 2; ++k) v = std::min(v, a[(i + k + nb) % nb]); mn[i] = v; }
      for (int i = 0; i < nb; ++i) { double v = 0; for (int k = -w / 2; k <= w / 2; ++k) v += mn[(i + k + nb) % nb]; o[i] = v / (2 * (w / 2) + 1); }
      return o;
    };
    B.a2.assign(a2.begin(), a2.end());
    const std::vector<double> b1 = baseOf(a1), b2 = baseOf(a2);
    B.base.assign(nb, 0.0f); B.excess.assign(nb, 0.0f);
    for (int i = 0; i < nb; ++i) { B.base[i] = float(b2[i]); B.excess[i] = float(std::max(0.0, a2[i] - b2[i])); }
    // rays: local maxima standing well above the baseline, strongest first, each owning its width
    struct Cand { double ex; int i; double sig; int wb; };
    std::vector<Cand> cand;
    for (int i = 0; i < nb; ++i) {
      const double ex = a2[i] - b2[i], el = a2[(i - 1 + nb) % nb] - b2[(i - 1 + nb) % nb], er = a2[(i + 1) % nb] - b2[(i + 1) % nb];
      if (!(ex > 2.0 * b2[i] && ex >= el && ex >= er && ex > 0)) continue;
      int j0 = i, j1 = i; const double h = 0.5 * ex;
      while (a2[((j0 % nb) + nb) % nb] - b2[((j0 % nb) + nb) % nb] > h && i - j0 < nb / 8) --j0;
      while (a2[j1 % nb] - b2[j1 % nb] > h && j1 - i < nb / 8) ++j1;
      const double fwhm = (j1 - j0) * (2 * M_PI / nb) * B.r2;
      cand.push_back({ex, i, std::max(0.5, fwhm / 2.355), j1 - j0});
    }
    std::sort(cand.begin(), cand.end(), [](const Cand& p, const Cand& q) { return p.ex > q.ex; });
    std::vector<char> taken(nb, 0);
    B.rays.clear();
    // a ray's side lobes stand a few cells to its side (they close onto it further out): within 12 cells (or 2 degrees) a
    // weaker peak belongs to the stronger ray
    const int merge = std::max(std::max(1, int(nb * 2.0 / 360.0)), int(std::ceil(12.0 / B.r2 / (2 * M_PI) * nb)));
    // a ray (a straight edge's line) falls as 1 / r^2 from the inner ring to the outer; what falls as 1 / r^3 is the round
    // part, only stronger that way (a long gentle curve: an ellipse's flat sides). The falloff goes with each ray: the
    // blades' rays are known, the others are kept only if they fall as lines (buildStarburst)
    const double lr = std::log(0.91 / 0.67);
    for (const Cand& k : cand) {
      if (taken[k.i]) continue;
      double e1 = 0, e2 = 0;                           // (the peaks: a line's falls as 1 / r^2, its angular sum faster)
      for (int j = k.i - k.wb / 2; j <= k.i + k.wb / 2; ++j) { const int q = ((j % nb) + nb) % nb; e1 = std::max(e1, a1[q] - b1[q]); e2 = std::max(e2, a2[q] - b2[q]); }
      const double pw = e1 > 0 && e2 > 0 ? std::log(e1 / e2) / lr : 3.0;
      B.rays.push_back({-M_PI + 2 * M_PI * k.i / nb, k.ex, k.sig, pw});
      const int wb = std::max(k.wb, merge);
      for (int j = k.i - wb; j <= k.i + wb; ++j) taken[((j % nb) + nb) % nb] = 1;
      if (B.rays.size() >= 64) break;
    }
  }
  // the summed-area table (rows, then columns)
  const size_t w = size_t(m) + 1;
  F.sat.assign(w * (m + 1), 0.0);
  parallelFor(m, threads, [&](int y) { double row = 0; double* o = &F.sat[size_t(y + 1) * w + 1]; for (int x = 0; x < m; ++x) { row += sh[size_t(y) * m + x]; o[x] = row; } });
  const int cb = 64;
  parallelFor((m + cb - 1) / cb, threads, [&](int b) {
    const int x0 = 1 + b * cb, x1 = std::min(m + 1, x0 + cb);
    for (int y = 2; y <= m; ++y) { double* o = &F.sat[size_t(y) * w]; const double* q = o - w; for (int x = x0; x < x1; ++x) o[x] += q[x]; }
  });
  return true;
}

inline void sbRing(const std::vector<float>& pw, int m, int bin, int n, double norm, double c4, double reach, double f0, double f1, int threads, std::vector<double>& v) {
  // (as starTable reads its own: shifted, normalised, the blur's envelope undone, zero past SB_FMAX; bilinear, 10 radii)
  auto sh = [&](int x, int y) -> double {
    if (x < 0 || y < 0 || x >= m || y >= m) return 0.0;
    const double fx = (x - m / 2 + 0.5) * bin / double(n), fy = (y - m / 2 + 0.5) * bin / double(n), f2 = fx * fx + fy * fy;
    return f2 <= SB_FMAX * SB_FMAX ? pw[size_t((y + m / 2) % m) * m + (x + m / 2) % m] * norm * std::exp(c4 * f2) : 0.0;
  };
  const int nb = SB_ANG; const double c = m / 2;
  v.assign(nb, 0.0);
  parallelFor(nb, threads, [&](int i) {
    const double a = -M_PI + 2 * M_PI * i / nb, ca = std::cos(a), sa = std::sin(a); double acc = 0;
    for (int k = 0; k < 10; ++k) {
      const double r = (f0 + (f1 - f0) * k / 9.0) * reach, x = c + r * ca - 0.5, y = c + r * sa - 0.5;
      const int i0 = int(std::floor(x)), j0 = int(std::floor(y)); const double fa = x - i0, fb = y - j0;
      acc += (1 - fb) * ((1 - fa) * sh(i0, j0) + fa * sh(i0 + 1, j0)) + fb * ((1 - fa) * sh(i0, j0 + 1) + fa * sh(i0 + 1, j0 + 1));
    }
    v[i] = acc / 10;
  });
}

// The drawn obstacles (after V-Ray's obstacle images): bold strokes across the glass in a few directions, and a crack -- a
// jagged break with chips and a finer branch. Transmission 0..1, w x w, tiling (what leaves one side comes back on the other).
inline void sbObstacle(float strokes, float crack, int seed, std::vector<float>& img, int w) {
  img.assign(size_t(w) * w, 1.0f);
  auto seg = [&](double ax, double ay, double bx, double by, double ha, double hb, double op) {   // half widths at the ends (px)
    const double L = std::max(1e-9, std::hypot(bx - ax, by - ay)), ux = (bx - ax) / L, uy = (by - ay) / L, hm = std::max(ha, hb) + 1;
    for (int oy = -1; oy <= 1; ++oy) for (int ox = -1; ox <= 1; ++ox) {
      const double X0 = ax + ox * w, Y0 = ay + oy * w;
      const int x0 = std::max(0, int(std::floor(std::min(X0, X0 + ux * L) - hm))), x1 = std::min(w - 1, int(std::ceil(std::max(X0, X0 + ux * L) + hm)));
      const int y0 = std::max(0, int(std::floor(std::min(Y0, Y0 + uy * L) - hm))), y1 = std::min(w - 1, int(std::ceil(std::max(Y0, Y0 + uy * L) + hm)));
      for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        const double px = x + 0.5 - X0, py = y + 0.5 - Y0, t = std::max(0.0, std::min(L, px * ux + py * uy));
        const double d = std::hypot(px - t * ux, py - t * uy), h = ha + (hb - ha) * t / L;
        const double c = std::max(0.0, std::min(1.0, h - d + 0.5));
        float& v = img[size_t(y) * w + x]; v = std::min(v, float(1 - op * c));
      }
    }
  };
  if (strokes > 0) {
    // long straight strokes across the glass in three or four directions (as V-Ray's obstacle images): each throws a thin
    // streak at right angles to it. Straight matters -- a stroke bent by a few degrees fans its streak into a soft wedge.
    ap_detail::Rng g(uint32_t(seed) * 131u + 7u);
    const int k = int(std::round(3 + 13 * strokes)); const double a0 = g() * M_PI;
    const int nf = g() < 0.5 ? 3 : 4; double fam[4];
    for (int f = 0; f < nf; ++f) fam[f] = a0 + M_PI * f / nf + 0.25 * (g() - 0.5);
    for (int i = 0; i < k; ++i) {
      const double pick = g();
      const double an = pick < 0.88 ? fam[std::min(nf - 1, int(pick / 0.88 * nf))] + 0.05 * (g() - 0.5) : M_PI * g();
      const double L = w * (0.7 + 0.7 * g()), hw = w * (0.004 + 0.007 * g()) * (0.7 + 0.3 * strokes), bend = 0.04 * (g() - 0.5);
      double x = w * g(), y = w * g(), a = an - 0.5 * bend; const int sg = 16;
      x -= 0.5 * L * std::cos(an); y -= 0.5 * L * std::sin(an);
      for (int sI = 0; sI < sg; ++sI) {
        const double nx = x + L / sg * std::cos(a), ny = y + L / sg * std::sin(a);
        auto taper = [&](double t) { return hw * std::pow(std::max(0.05, std::sin(M_PI * std::min(1.0, std::max(0.0, t)))), 0.15); };
        seg(x, y, nx, ny, taper(double(sI) / sg), taper(double(sI + 1) / sg), 1.0);
        x = nx; y = ny; a += bend / sg;
      }
    }
  }
  if (crack > 0) {
    // a break across the glass in four long straight runs (midpoint displacement, two levels), its width swelling
    // smoothly along it, a few slivers beside it and a finer branch. Each straight run throws one clean spike; fine
    // wiggles, short chips and jumps in width would each spray a wedge of light (a fuzz, not V-Ray's few spikes).
    ap_detail::Rng g(uint32_t(seed) * 977u + 13u);
    const double a = g() * M_PI, cx = w * g(), cy = w * g(), L = 1.3 * w;
    std::vector<std::array<double, 2>> P{{cx - 0.5 * L * std::cos(a), cy - 0.5 * L * std::sin(a)}, {cx + 0.5 * L * std::cos(a), cy + 0.5 * L * std::sin(a)}};
    double amp = 0.12 * L;
    for (int lev = 0; lev < 2; ++lev) {
      std::vector<std::array<double, 2>> Q;
      for (size_t i = 0; i + 1 < P.size(); ++i) {
        const double mx = 0.5 * (P[i][0] + P[i + 1][0]), my = 0.5 * (P[i][1] + P[i + 1][1]), dx = P[i + 1][0] - P[i][0], dy = P[i + 1][1] - P[i][1], l = std::hypot(dx, dy);
        const double o = amp * (2 * g() - 1);
        Q.push_back(P[i]); Q.push_back({mx - dy / l * o, my + dx / l * o});
      }
      Q.push_back(P.back()); P.swap(Q); amp *= 0.5;
    }
    const double hw = w * (0.0025 + 0.006 * crack), ph = 2 * M_PI * g();
    auto width = [&](double t) { return hw * (0.65 + 0.35 * std::sin(ph + 5.0 * t) + 0.15 * std::sin(1.7 * ph + 13.0 * t)); };
    const int sub = 8;                                 // (each run in pieces, for the width's swell)
    for (size_t i = 0; i + 1 < P.size(); ++i)
      for (int q = 0; q < sub; ++q) {
        const double t0 = (i + double(q) / sub) / (P.size() - 1), t1 = (i + double(q + 1) / sub) / (P.size() - 1);
        const double u0 = double(q) / sub, u1 = double(q + 1) / sub;
        seg(P[i][0] + (P[i + 1][0] - P[i][0]) * u0, P[i][1] + (P[i + 1][1] - P[i][1]) * u0, P[i][0] + (P[i + 1][0] - P[i][0]) * u1, P[i][1] + (P[i + 1][1] - P[i][1]) * u1,
            width(t0), width(t1), 1.0);
      }
    const int chips = int(2 + 4 * crack);
    for (int i = 0; i < chips; ++i) {                  // slivers beside the break, along it
      const size_t k = std::min(P.size() - 2, size_t(g() * (P.size() - 1)));
      const double dx = P[k + 1][0] - P[k][0], dy = P[k + 1][1] - P[k][1], l = std::max(1e-9, std::hypot(dx, dy)), side = (g() < 0.5 ? -1 : 1) * hw * (2 + 3 * g());
      const double ox = -dy / l * side, oy = dx / l * side, len = std::min(l, w * (0.04 + 0.06 * g())), s0 = (l - len) * g();
      const double bx = P[k][0] + dx / l * s0 + ox, by = P[k][1] + dy / l * s0 + oy;
      seg(bx, by, bx + dx / l * len, by + dy / l * len, 0.2 * hw, 0.6 * hw, 1.0);
    }
    const int branches = 1 + int(2 * crack);
    for (int b = 0; b < branches; ++b) {               // a fine zig-zag off the break
      const size_t k = size_t(g() * (P.size() - 1)); double x = P[k][0], y = P[k][1], an = a + (g() < 0.5 ? 1 : -1) * (0.6 + 0.8 * g());
      for (int sI = 0; sI < 8; ++sI) {                // (straight runs: a few thin spikes, not a fuzz of short ones)
        const double l = w * (0.05 + 0.09 * g()); an += (g() < 0.5 ? 1 : -1) * (0.2 + 0.5 * g());
        const double nx = x + l * std::cos(an), ny = y + l * std::sin(an);
        seg(x, y, nx, ny, 0.35 * hw, 0.35 * hw, 1.0); x = nx; y = ny;
        an = 0.6 * an + 0.4 * (a + M_PI * 0.5 * (b % 2 ? 1 : -1));
      }
    }
  }
}

inline void sbCatmull(double t, double w[4]) {                       // Catmull-Rom weights for p[-1], p[0], p[1], p[2]
  const double t2 = t * t, t3 = t2 * t;
  w[0] = -0.5 * t3 + t2 - 0.5 * t; w[1] = 1.5 * t3 - 2.5 * t2 + 1; w[2] = -1.5 * t3 + 2 * t2 + 0.5 * t; w[3] = 0.5 * t3 - 0.5 * t2;
}

// The starburst's iris: the frame's blades (count, rotation, curve, wear, clear stop) in a stop of radius 1, fully open at
// St.fnoOpen, at the frame's f-stop (0 or below fnoOpen: wide open). No lens in it.
inline Tracer sbIris(const Settings& S, const StarSettings& St) {
  Tracer T;
  T.nS = 1; T.stopIdx = 0; T.sSA[0] = 1.0f; T.nL = 1;
  T.blades = S.blades; T.irisRot = S.irisRotDeg * 0.017453292519943295f; T.clearStop = S.clearStop;
  T.fnoOpen = std::max(0.5f, St.fnoOpen); T.fno = S.fno > 0.0f ? std::max(S.fno, T.fnoOpen) : T.fnoOpen;
  T.bladeCurve = S.bladeCurve; T.bladeWear = S.bladeWear > 0.0f ? 1 : 0;
  for (int i = 0; i < 16; ++i) {                 // each blade's own error (as fillCommon)
    T.bladeDA[i] = S.bladeWear * 0.10f * hash11(S.bladeSeed * 37 + 101 + i * 2 + 1);
    T.bladeDR[i] = S.bladeWear * 0.06f * hash11(S.bladeSeed * 37 + 101 + i * 2 + 2);
  }
  T.irisSemiSolved = solveShapedIris(T);
  float ir[2]; T.solveIris(ir); T.irisSemi = T.irisSemiSolved > 0.0f ? T.irisSemiSolved : ir[0]; T.irisClear = ir[1];
  return T;
}

// Build the starburst: S the frame's settings (f-stop, blades...); n: the FFT size; pxmm: a pixel (mm), for the binning;
// size: spreads the whole pattern (1 = physical).
inline bool buildStarburst(const Settings& S, const StarSettings& St, int n, double pxmm, double size, int threads,
                           const std::function<bool(const std::vector<cf>&, int, int, std::vector<float>&)>& power, Starburst& SB,
                           const std::function<bool()>& aborted) {
  SB.clear();
  const Tracer T = sbIris(S, St);
  const double eflV = 2.0 * T.fnoOpen;                                 // the ideal lens: pupil radius 1 wide open
  // the entrance pupil is the stop; sensor mm per direction: the focal length
  Pupil P; P.ok = true; P.J[0] = P.J[3] = eflV; P.J[1] = P.J[2] = 0;
  {
    const double ext = std::max(double(T.irisSemi), double(T.irisClear > 0 ? std::min(T.irisClear, T.irisSemi) : T.irisSemi));
    P.R.n = n; P.R.half = 1.2 * std::max(1e-6, ext); P.cx = P.cy = 0;
    // the edges' ramp (d: signed distance, mm): a cubic B-spline's integral, 2 cells each way -- a 1-cell linear ramp lets
    // ~8% of a blade edge's detail fold back, and on an edge along the raster's rows or columns it lands on the edge's own
    // ray (10-20% off, by where the edge falls in its cells). drawAperture's tile test asks with a wide px: linear there.
    const double cellR = 2 * P.R.half / n;
    auto edge = [&](double d, double px_) { return px_ > 1.5 * cellR ? std::max(0.0, std::min(1.0, d / px_ + 0.5)) : apRamp(d / cellR, true); };
    // the marks sit on the glass, turned by rotDeg (the blades don't turn with them)
    const double ra = St.rotDeg * M_PI / 180, rc = std::cos(ra), rs = std::sin(ra), org[2] = {0, 0};
    const double inv[4] = {rc, -rs, rs, rc};
    // its dust is an obstacle image's (V-Ray's: specks about 1% of the stop across, an eighth of the glass at 1), not a
    // real lens's few fine specks: the light a speck blocks goes into its halo (under 1% of the glass barely shows), and
    // the finer the speck the wider and fainter its halo (a real lens's spread a haze over the frame)
    ApertureSettings Mk = St.marks; Mk.dustSize = 3.0f; Mk.dustDensity = 2.5f;
    drawAperture(P.R, Mk, 1.0, 550e-6, threads,
                 [&](double X, double Y, double& x, double& y) { x = rc * X + rs * Y; y = -rs * X + rc * Y; },
                 [&](double X, double Y, double px_) { Tracer& U = const_cast<Tracer&>(T); return edge(U.irisMargin(float(X), float(Y)), px_); },
                 inv, org, true);
  }
  if (aborted && aborted()) return false;
  const double cell = 2 * P.R.half / n;
  std::vector<cf> amp = P.R.a;
  if (amp.size() != size_t(n) * n) return false;
  // the obstacle image over the open stop (front-plane mm), tiled, pre-blurred to the cell size: one given, or the drawn ones
  std::vector<cf> noImage;                                             // the pupil without it (its share of each ray)
  StarSettings Sd;
  const StarSettings* Si = &St;
  if (St.image.empty() && (St.strokes > 0 || St.crack > 0)) { Sd.iw = Sd.ih = 1024; sbObstacle(St.strokes, St.crack, St.seed, Sd.image, 1024); Sd.rotDeg = St.rotDeg; Si = &Sd; }
  if (!Si->image.empty() && Si->iw > 1 && Si->ih > 1 && Si->strength > 0) {
    const StarSettings& St = *Si;
    const double Ropen = 1.0, span = 2 * Ropen * std::max(0.05f, St.scale);
    // band-limited to its own pixels (a Gaussian of 0.75 px, or the cell's size if that is coarser): its streaks fade by
    // ~1/4 of its pixel frequency, before the raster's copies of them (offset by that frequency, parallel, not radial)
    // come in. Unblurred, those copies stood inside the table's reach (at 512 px, n 2048) and were read as rays: a few
    // detached dashes at the hand-over, 7-16x too bright. Drawn at 1024 px with 0.75 px it fades as the 512 px bilinear
    // image did (to within a few %), and the same on the CPU (n 1024) as on the GPU (n 2048).
    const double pxImg = span / St.iw, sg = std::max(0.75, 0.5 * cell / pxImg);
    std::vector<float> img = St.image;
    {                                                                     // separable Gaussian, in image pixels
      const int R = int(std::ceil(3 * sg)); std::vector<float> k(2 * R + 1); float s = 0;
      for (int i = -R; i <= R; ++i) s += (k[i + R] = float(std::exp(-0.5 * i * i / (sg * sg))));
      for (float& v : k) v /= s;
      std::vector<float> t(img.size());
      const int iw = St.iw, ih = St.ih;
      parallelFor(ih, threads, [&](int y) { for (int x = 0; x < iw; ++x) { float a = 0; for (int i = -R; i <= R; ++i) a += k[i + R] * img[size_t(y) * iw + ((x + i) % iw + iw) % iw]; t[size_t(y) * iw + x] = a; } });
      parallelFor(iw, threads, [&](int x) { for (int y = 0; y < ih; ++y) { float a = 0; for (int i = -R; i <= R; ++i) a += k[i + R] * t[size_t(((y + i) % ih + ih) % ih) * iw + x]; img[size_t(y) * iw + x] = a; } });
    }
    const double ca = std::cos(St.rotDeg * M_PI / 180), sa = std::sin(St.rotDeg * M_PI / 180);
    // the transmission on the raster, then a Gaussian of variance 1/3 cell^2: the B-spline ramp the table's envelope undoes
    // (the pupil's own edges have it). Without it the image's streaks came out up to ~1.7x too strong at the table's edge.
    std::vector<cf> tr(size_t(n) * n);
    parallelFor(n, threads, [&](int j) {
      for (int i = 0; i < n; ++i) {
        const double X = (i + 0.5) * cell - P.R.half + P.cx, Y = (j + 0.5) * cell - P.R.half + P.cy;   // front plane, about the axis
        const double x = ca * X + sa * Y, y = -sa * X + ca * Y;
        double u = (x / span + 0.5) * St.iw - 0.5, v = (y / span + 0.5) * St.ih - 0.5;
        const int iu = int(std::floor(u)), iv = int(std::floor(v)); const double fu = u - iu, fv = v - iv;
        auto g = [&](int p, int q) { return double(img[size_t(((q % St.ih) + St.ih) % St.ih) * St.iw + ((p % St.iw) + St.iw) % St.iw]); };
        const double o = (1 - fv) * ((1 - fu) * g(iu, iv) + fu * g(iu + 1, iv)) + fv * ((1 - fu) * g(iu, iv + 1) + fu * g(iu + 1, iv + 1));
        tr[size_t(j) * n + i] = cf(float(1.0 - St.strength * (1.0 - std::max(0.0, std::min(1.0, o)))), 0.0f);
      }
    });
    sb_detail::blur(tr, n, std::sqrt(1.0 / 3.0), threads);
    noImage = amp;
    parallelFor(n, threads, [&](int j) { for (int i = 0; i < n; ++i) amp[size_t(j) * n + i] *= tr[size_t(j) * n + i].real(); });
    SB.imgPx = pxImg; SB.imgSg = sg * pxImg;
  }
  // one table: the aperture's own diffraction (no phase), the same in every band but for its scale (the wavelength)
  const double sigmaEff = std::sqrt(SB_SIGMA * SB_SIGMA + 1.0 / 12.0);
  const double lamMax = sbLam(SB_NB - 1) * 1e-6;
  const int bin = farFieldBin(P.J, P.R.half, n, pxmm, lamMax, size);
  const std::vector<cf> sharp = amp;                                  // (the aberration spots read the aperture unblurred)
#ifdef GL_SB_DEBUG
  if (const char* d = std::getenv("SB_DUMP")) { std::vector<float> o(size_t(n) * n); for (size_t i = 0; i < o.size(); ++i) o[i] = std::norm(sharp[i]); FILE* f = std::fopen(d, "wb"); std::fwrite(o.data(), 4, o.size(), f); std::fclose(f); }
#endif
  sb_detail::blur(amp, n, std::sqrt(SB_SIGMA * SB_SIGMA + 1.0 / 12.0 - 1.0 / 3.0), threads);   // (the edges' ramps: 1/3)
  SB.b.resize(1);
  {
    StarBand& B = SB.b[0]; B.lam = 550;
    if (!starTable(P, std::move(amp), sigmaEff, bin, threads, power, B, aborted)) { SB.clear(); return false; }
  }
  // the blades' rays run exactly along the blade edges' normals (tips at the rotation: normals half a blade off): detected
  // peaks near one of them are that ray (a short edge's ray dips at its centre and shows as lobes either side); the rest
  // (obstacles: scratches, hairs, the image) keep their own directions. Each ray's level: the energy across it (summed over
  // its window at r2) as a centred line of the same energy (amp sqrt(2 pi) sig = sum).
  {
    StarBand& G = SB.b[0];
    const int N = T.blades, nb = SB_ANG;
    const bool polygon = N >= 3 && T.irisSemi * std::cos(M_PI / N) < (T.irisClear > 0 ? double(T.irisClear) : 1e30) * 0.9999;
    size_t nBlade = 0;                                                  // (the first nBlade rays are the blades')
    if (polygon) {
      std::vector<double> dirs;
      for (int k = 0; k < N; ++k) for (int s = 0; s < 2; ++s) {
        double a = std::remainder(T.irisRot + 2 * M_PI * (k + 0.5) / N + s * M_PI, 2 * M_PI);
        bool dup = false; for (double d : dirs) dup = dup || std::fabs(std::remainder(d - a, 2 * M_PI)) < 1e-6;
        if (!dup) dirs.push_back(a);
      }
      const double win = 0.6 * M_PI / (2 * N);
      std::vector<StarRay> snapped(dirs.size()); std::vector<char> got(dirs.size(), 0);
      std::vector<StarRay> others;
      for (const StarRay& r : G.rays) {
        int best = -1; double bd = win;
        for (size_t d = 0; d < dirs.size(); ++d) { const double e = std::fabs(std::remainder(r.ang - dirs[d], 2 * M_PI)); if (e < bd) { bd = e; best = int(d); } }
        if (best < 0) { others.push_back(r); continue; }
        if (!got[best] || r.amp > snapped[best].amp) { snapped[best] = r; snapped[best].ang = dirs[best]; got[best] = 1; }
      }
      G.rays.clear();
      for (size_t d = 0; d < dirs.size(); ++d) if (got[d]) G.rays.push_back(snapped[d]);
      nBlade = G.rays.size();
      for (const StarRay& r : others) G.rays.push_back(r);
    }
    // not a blade's: a ray only if it falls as a line; otherwise it goes back into the baseline. That includes what
    // GROWS outward (pw < 1): a fan still gathering (a wipe of bent scratches, a curved hair), whose peak drawn on as a
    // line from the table's edge came out a bright grey beam; in the baseline it keeps its angular detail and widens as a
    // fan does
    {
      const double dth0 = 2 * M_PI / nb;
      std::vector<StarRay> keep;
      for (size_t i = 0; i < G.rays.size(); ++i) {
        const StarRay& r = G.rays[i];
        if (i < nBlade || (r.pw >= 1.0 && r.pw <= 2.5)) { keep.push_back(r); continue; }
        const int c = int(std::floor((r.ang + M_PI) / dth0)), hw = std::max(3, int(std::ceil(3 * r.sig / (G.r2 * dth0))));
        for (int j = c - hw; j <= c + hw; ++j) { const int q = ((j % nb) + nb) % nb; G.base[q] += G.excess[q]; G.excess[q] = 0; }
      }
      G.rays.swap(keep);
    }
    const int win = polygon ? std::max(2, int(0.6 * M_PI / (2 * N) / (2 * M_PI) * nb)) : std::max(2, int(nb * 2.0 / 360.0));
    const double dth = 2 * M_PI / nb;
    // each ray stands on the round part's level read at its window's two edges (a straight line between them): the running
    // minimum's few degrees still sit on a line's main lobe and book part of it as the round part
    std::vector<float> tot(nb);
    for (int j = 0; j < nb; ++j) tot[j] = G.base[j] + G.excess[j];
    for (StarRay& g : G.rays) {
      const double c = (g.ang + M_PI) / dth;
      const int c0 = int(std::floor(c + 0.5));
      auto lv = [&](int k0, int k1) { double v = 0; for (int k = k0; k <= k1; ++k) v += tot[((c0 + k) % nb + nb) % nb]; return v / (k1 - k0 + 1); };
      const double eL = lv(-win - 2, -win), eR = lv(win, win + 2);
      for (int k = -win + 1; k <= win - 1; ++k) {
        const int j = ((c0 + k) % nb + nb) % nb;
        const double bl = eL + (eR - eL) * (k + win) / (2.0 * win);
        G.base[j] = float(std::min(double(tot[j]), bl)); G.excess[j] = tot[j] - G.base[j];
      }
    }
    for (StarRay& g : G.rays) {
      const double c = (g.ang + M_PI) / dth;
      double s0 = 0, s2 = 0;
      for (int k = -win; k <= win; ++k) {
        const int j = ((int(std::floor(c + 0.5)) + k) % nb + nb) % nb;
        const double d = (std::floor(c + 0.5) + k - c) * dth * G.r2;     // cells across, at r2
        s0 += G.excess[j] * dth * G.r2; s2 += G.excess[j] * dth * G.r2 * d * d;
      }
      if (!(s0 > 0)) { g.amp = 0; g.sig = 1; continue; }
      g.sig = std::max(0.7, std::sqrt(s2 / s0));
      g.amp = s0 / (g.sig * std::sqrt(2 * M_PI));
      // a line on a wide pedestal (a fan of scratches across a blade's direction): only the line's core is the ray, the
      // pedestal goes to the baseline -- booked to the ray, it turned a blade's thin line into a soft beam ~30 cells wide
      const int c0 = int(std::floor(c + 0.5));
      auto ex = [&](int k) { return double(G.excess[((c0 + k) % nb + nb) % nb]); };
      int kp = 0; for (int k = -2; k <= 2; ++k) if (ex(k) > ex(kp)) kp = k;
      const double pk = ex(kp);
      int hl = 0, hr = 0;
      while (hl < win && ex(kp - hl - 1) > 0.5 * pk) ++hl;
      while (hr < win && ex(kp + hr + 1) > 0.5 * pk) ++hr;
      const double sigF = std::max(0.5, (hl + hr + 1) / 2.355) * dth * G.r2;   // from the half maximum, cells
      if (g.sig > 2 * sigF && pk > 0) {
        const int cw = std::min(win - 1, std::max(2, int(std::ceil(3 * sigF / (dth * G.r2)))));
        const double pL = std::min(ex(kp - cw), ex(kp - cw - 1)), pR = std::min(ex(kp + cw), ex(kp + cw + 1));
        double t0 = 0, t2 = 0;
        for (int k = -win; k <= win; ++k) {
          const int j = ((c0 + k) % nb + nb) % nb; const double e = G.excess[j];
          double keepE = 0;
          if (k >= kp - cw && k <= kp + cw) keepE = std::max(0.0, e - (pL + (pR - pL) * (k - kp + cw) / (2.0 * cw)));
          G.base[j] += float(e - keepE); G.excess[j] = float(keepE);
          const double d = (c0 + k - c) * dth * G.r2;
          t0 += keepE * dth * G.r2; t2 += keepE * dth * G.r2 * d * d;
        }
        if (!(t0 > 0)) { g.amp = 0; g.sig = 1; continue; }
        g.sig = std::max(0.7, std::sqrt(t2 / t0));
        g.amp = t0 / (g.sig * std::sqrt(2 * M_PI));
      }
    }
    // a ray with under 0.3% of the strongest one's light is a ripple of the round part (each ray costs every pixel of the
    // frame its own test): back into the baseline
    {
      double emax = 0; for (const StarRay& g : G.rays) emax = std::max(emax, g.amp * g.sig);
      std::vector<StarRay> keep;
      for (const StarRay& g : G.rays) {
        if (g.amp * g.sig >= 3e-3 * emax && g.amp > 0) { keep.push_back(g); continue; }
        const int c = int(std::floor((g.ang + M_PI) / dth + 0.5));
        for (int k = -win; k <= win; ++k) { const int q = ((c + k) % nb + nb) % nb; G.base[q] += G.excess[q]; G.excess[q] = 0; }
      }
      G.rays.swap(keep);
    }
    // what stands above the baseline outside every ray's window (a speckle, a fuzz of streaks too faint or too many to be
    // lines: dust, a crack) goes back into it: left out, the tails lost a third of a crack's light past the hand-over
    {
      std::vector<char> mine(nb, 0);
      for (const StarRay& g : G.rays) { const int c = int(std::floor((g.ang + M_PI) / dth + 0.5)); for (int k = -win; k <= win; ++k) mine[((c + k) % nb + nb) % nb] = 1; }
      for (int j = 0; j < nb; ++j) if (!mine[j]) { G.base[j] += G.excess[j]; G.excess[j] = 0; }
    }
  }
  // each ray's share from the obstacle image: the outer ring read again without it. Past the table the image's streaks
  // fade (its edges are a pixel soft, as V-Ray's obstacle images' are) while the blades' and the drawn marks' edges are
  // sharp and keep falling as lines: the tails need to know which is which (starTails). (A second transform, only when
  // there is an image. Also when no ray was found: wide open its streaks stand in the baseline, and left out of this they
  // carried on to the frame's edge at some amounts and faded at others.)
  if (!noImage.empty() && SB.imgPx > 0) {
    StarBand& G = SB.b[0];
    sb_detail::blur(noImage, n, std::sqrt(SB_SIGMA * SB_SIGMA + 1.0 / 12.0 - 1.0 / 3.0), threads);
    std::vector<float> pw0;
    if (!sbPower(noImage, n, G.F.bin, threads, power, aborted, pw0) || (aborted && aborted())) { SB.clear(); return false; }
    std::vector<double> a0;
    sbRing(pw0, G.F.n, G.F.bin, n, G.norm, 4 * M_PI * M_PI * sigmaEff * sigmaEff, G.reach, 0.86, 0.96, threads, a0);
    const int nb = SB_ANG; const double dth = 2 * M_PI / nb;
    // the ray as it stands without the image (above that ring's own level either side of it): what is left is the image's
    for (StarRay& g : G.rays) {
      const int c0 = int(std::floor((g.ang + M_PI) / dth + 0.5)), w = std::max(2, int(std::ceil(3 * g.sig / (G.r2 * dth))));
      auto at0 = [&](int k) { return a0[((c0 + k) % nb + nb) % nb]; };
      double eAll = 0, in0 = 0, fl = 0;
      for (int k = -w; k <= w; ++k) { eAll += G.excess[((c0 + k) % nb + nb) % nb]; in0 += at0(k); }
      for (int k = 1; k <= 3; ++k) fl += at0(-w - k) + at0(w + k);
      const double e0 = std::max(0.0, in0 - (2 * w + 1) * fl / 6);
      g.fImg = eAll > 0 ? std::max(0.0, std::min(1.0, 1.0 - e0 / eAll)) : 0.0;
    }
    // and of the baseline (the round part and the streaks too wide to be lines): the ring without it, its rays taken out
    // the same way (a wide minimum, then a mean)
    {
      const int w = std::max(3, nb / 90);
      std::vector<double> mn(nb);
      for (int i = 0; i < nb; ++i) { double v = a0[i]; for (int k = -w / 2; k <= w / 2; ++k) v = std::min(v, a0[(i + k + nb) % nb]); mn[i] = v; }
      G.baseImg.assign(nb, 0.0f);
      for (int i = 0; i < nb; ++i) {
        double b0 = 0; for (int k = -w / 2; k <= w / 2; ++k) b0 += mn[(i + k + nb) % nb]; b0 /= (2 * (w / 2) + 1);
        G.baseImg[i] = G.base[i] > 0 ? float(std::max(0.0, std::min(1.0, 1.0 - b0 / G.base[i]))) : 0.0f;
      }
    }
  }
  // the lens's blur: where each part of the pupil lands on the sensor, per band, as an image in pixels the diffraction
  // pattern is spread over. The starburst's own ideal lens (the same for every lens prescription): spherical aberration
  // (glow) lands a ray from pupil radius r (1 = wide open) at glow x 0.2 mm x r^3 short of the axis, axial colour (fringe)
  // defocuses the bands about green (a secondary spectrum: violet most, then deep red). Wide open the glow is round
  // round the core; stopped down it shrinks (spherical as the cube of the opening, colour as the opening) and the blades'
  // rays take over.
  SB.spot.assign(SB_NB, StarSpot());
  if (St.glow > 0 || St.fringe > 0) {
    const int GN = 41; const double gh = P.R.half, gstep = 2 * gh / (GN - 1);
    struct Grid { std::vector<float> x, y, sx, sy; };
    std::vector<Grid> grid(SB_NB);
    static const double kColour[SB_NB] = {1.0, 0.35, 0.0, 0.1, 0.25, 0.4};   // 440 .. 690 nm
    const double sph = -0.2 * St.glow, col = 0.06 * St.fringe;         // mm at the open rim (r = 1)
    for (int b = 0; b < SB_NB; ++b) {
      Grid& g = grid[b];
      g.x.assign(GN * GN, 0); g.y = g.x; g.sx = g.x; g.sy = g.x;
      for (int j = 0; j < GN; ++j) for (int i = 0; i < GN; ++i) {
        const double X = -gh + gstep * i, Y = -gh + gstep * j, r = std::hypot(X, Y); const int id = j * GN + i;
        const double t = sph * r * r + col * kColour[b];                 // (the landing along the radius, / r)
        g.x[id] = float(t * X); g.y[id] = float(t * Y);
        g.sx[id] = float(-X / eflV); g.sy[id] = float(-Y / eflV);       // (per mm the sensor moves back: toward the axis)
      }
    }
    // the pupil, sampled for the focus and the spots: the aperture's light (unblurred) at each grid point
    auto lightAt = [&](double X, double Y) {
      const int i = int(std::floor((X + P.R.half) / cell)), j = int(std::floor((Y + P.R.half) / cell));
      return (i < 0 || j < 0 || i >= n || j >= n) ? 0.0f : std::norm(sharp[size_t(j) * n + i]);
    };
    // focused as a photographer focuses on a point of light: the sharpest core in green -- the sensor where the most of the
    // light lands within ~10 um of the centre (with spherical aberration: near the paraxial focus, a bright core in its
    // glow, not the smaller disc with a bright ring at its rim)
    double zf = 0;
    {
      const Grid& g = grid[2]; const double rho = 0.010;
      std::vector<double> wt(GN * GN, 0.0); double smax = 0, emax = 0;
      for (int j = 0; j < GN; ++j) for (int i = 0; i < GN; ++i) {
        const int id = j * GN + i; wt[id] = lightAt(-gh + gstep * i, -gh + gstep * j);
        if (wt[id] > 0) { smax = std::max(smax, double(std::hypot(g.sx[id], g.sy[id]))); emax = std::max(emax, double(std::hypot(g.x[id], g.y[id]))); }
      }
      if (smax > 0) {
        auto score = [&](double z) {
          double ee = 0, ms = 0;
          for (int id = 0; id < GN * GN; ++id) {
            if (wt[id] <= 0) continue;
            const double ex = g.x[id] + z * g.sx[id], ey = g.y[id] + z * g.sy[id], e2 = ex * ex + ey * ey;
            ee += wt[id] * std::exp(-0.5 * e2 / (rho * rho)); ms += wt[id] * e2;
          }
          return ee - 1e-9 * ms;                                           // (a sharp lens: every focus is sharp; then the least blur)
        };
        const double zr = 2.0 * std::max(emax, rho) / smax;
        const int K = 240; double best = -1e300;
        for (int i = 0; i <= K; ++i) { const double z = -zr + 2 * zr * i / K, v = score(z); if (v > best) { best = v; zf = z; } }
        double h = 2 * zr / K;
        for (int it = 0; it < 12; ++it) { for (double z : {zf - h, zf + h}) { const double v = score(z); if (v > best) { best = v; zf = z; } } h *= 0.5; }
      }
    }
    // sensor mm -> pixels. The size knob spreads the diffraction (V-Ray's glare size), not the lens's blur: a big glare keeps
    // its thin streaks and the glow its own few pixels (spread with it, the core became a hard disc and smeared every streak)
    const double ppx = 1.0 / pxmm;
    parallelFor(SB_NB, threads, [&](int b) {
      const Grid& g = grid[b];
      // a pupil point's offset in the image (px, y up): the grid, bilinear, at the chosen sensor
      // (Catmull-Rom: smooth across the grid's cells, so its lines don't show as creases in the spot)
      std::vector<float> fx(GN * GN), fy(GN * GN);
      for (int q = 0; q < GN * GN; ++q) { fx[q] = float(g.x[q] + zf * g.sx[q]); fy[q] = float(g.y[q] + zf * g.sy[q]); }
      auto off = [&](double X, double Y, double& dx, double& dy) {
        const double u = std::max(0.0, std::min(GN - 1.000001, (X + gh) / gstep)), v = std::max(0.0, std::min(GN - 1.000001, (Y + gh) / gstep));
        const int i = int(u), j = int(v); const double a = u - i, c = v - j;
        auto cr = [](double t, double w[4]) { const double t2 = t * t, t3 = t2 * t; w[0] = -0.5 * t3 + t2 - 0.5 * t; w[1] = 1.5 * t3 - 2.5 * t2 + 1; w[2] = -1.5 * t3 + 2 * t2 + 0.5 * t; w[3] = 0.5 * t3 - 0.5 * t2; };
        double wa[4], wc[4]; cr(a, wa); cr(c, wc);
        double sx = 0, sy = 0;
        for (int jj = 0; jj < 4; ++jj) { const int y = std::max(0, std::min(GN - 1, j - 1 + jj));
          for (int ii = 0; ii < 4; ++ii) { const int x = std::max(0, std::min(GN - 1, i - 1 + ii)); const double w = wa[ii] * wc[jj]; sx += w * fx[y * GN + x]; sy += w * fy[y * GN + x]; } }
        dx = sx * ppx; dy = -sy * ppx;                                    // (image y up: the sensor's runs down)
      };
      double mx = 0;                                                      // its reach (px), from the open aperture's cells
      for (int j = 0; j < n; j += 4) for (int i = 0; i < n; i += 4) {
        if (std::norm(sharp[size_t(j) * n + i]) <= 0) continue;
        double dx, dy; off((i + 0.5) * cell - P.R.half, (j + 0.5) * cell - P.R.half, dx, dy); mx = std::max(mx, std::hypot(dx, dy));
      }
      StarSpot& S = SB.spot[b];
      if (mx < 0.5) return;                                               // under a pixel: a point
      S.R = std::min(600, int(std::ceil(mx)) + 2);
      const int w = 2 * S.R + 1;
      S.g.assign(size_t(w) * w, 0.0f);
      // every cell (strided or sub-sampled: about 6 samples across each of the spot's pixels)
      // every cell, or every st-th, jittered (a regular lattice of samples would alias against the pixels): about 8 samples
      // across each of the spot's pixels, 384 across the pupil at least
      const double across = n / 1.2;
      const int st = std::max(1, int(across / std::max(384.0, 8.0 * S.R)));
      const int ss = st > 1 ? 1 : std::max(1, std::min(4, int(std::ceil(8.0 * S.R / std::max(1.0, across)))));
      double sum = 0, sxx = 0;
      for (int j = 0; j < n; j += st) for (int i = 0; i < n; i += st) {
        const int ci = std::min(n - 1, i + st / 2), cj = std::min(n - 1, j + st / 2);
        const float t = std::norm(sharp[size_t(cj) * n + ci]);
        if (t <= 0) continue;
        for (int q = 0; q < ss * ss; ++q) {
          const uint32_t h = uint32_t(j) * 73856093u ^ uint32_t(i) * 19349663u ^ uint32_t(q) * 83492791u ^ uint32_t(b) * 2654435761u;
          const double jx = 0.5 + 0.5 * hash11(int(h)), jy = 0.5 + 0.5 * hash11(int(h * 2246822519u + 1u));
          const double X = (i + st * (q % ss + jx) / ss) * cell - P.R.half, Y = (j + st * (q / ss + jy) / ss) * cell - P.R.half;
          double dx, dy; off(X, Y, dx, dy);
          const double fx = dx + S.R, fy = dy + S.R;
          const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
          if (ix < 0 || iy < 0 || ix >= w - 1 || iy >= w - 1) continue;
          const float a = float(fx - ix), c = float(fy - iy);
          float* gg = &S.g[size_t(iy) * w + ix];
          gg[0] += t * (1 - a) * (1 - c); gg[1] += t * a * (1 - c); gg[w] += t * (1 - a) * c; gg[w + 1] += t * a * c;
          sum += t; sxx += t * 0.5 * (dx * dx + dy * dy);
        }
      }
      if (!(sum > 0)) { S = StarSpot(); return; }
      for (float& v : S.g) v = float(v / sum);
      S.var = sxx / sum;
    });
    SB.focusMm = zf;
  }
  return true;
}

// ---------------------------------------------------------------------------- evaluation
// A line's profile (a unit Gaussian across, width s px) averaged over a pixel, as the near part is: the square pixel seen
// across a line at direction (ux, uy) is two boxes, |ux| and |uy| wide (a and b). Point samples of a thin line bead and
// look thinner than the near part they continue.
inline double sbPsi(double x) { return 0.5 * x * std::erfc(-x * M_SQRT1_2) + 0.3989422804014327 * std::exp(-0.5 * x * x); }   // the integral of Phi
inline double sbLineAvg(double pe, double s, double a, double b) {
  if (b < 0.05) return 0.5 * (std::erf((pe + 0.5 * a) / (s * M_SQRT2)) - std::erf((pe - 0.5 * a) / (s * M_SQRT2))) / a;
  const double h1 = 0.5 * (a + b) / s, h2 = 0.5 * (a - b) / s, p = pe / s;
  return (sbPsi(p + h1) - sbPsi(p + h2) - sbPsi(p - h2) + sbPsi(p - h1)) * s / (a * b);
}

// Fraction of the light per pixel, by channel, as the frame needs it: the near part as a kernel (spectral, every
// wavelength), the tails as tables in pixels (by channel). G: the frame's wavelengths, CMFs, eDir (the direct beam).
struct StarTailRGB {
  int nb = 0; double rRef = 1;                                         // pixels
  std::vector<float> base;                                             // nb x 3: the baseline at rRef by direction (image frame, y up)
  std::vector<float> baseImg, envB; double envBDl = 0;                 // the obstacle image's share of it (nb) and its fade (3 x ne)
  struct Ray { double ux, uy, a[3], s[3], pa = 1, pb = 0;             // direction (unit, y up), level at rRef, width (px), the
                                                                       // pixel across it (sbLineAvg)
    std::vector<float> env; double envDl = 0;                          // its fade past rRef by channel (log-spaced, envDl apart;
    inline double fade(int c, double al, double rRef) const {          // empty: a line all the way): the obstacle image's share
      if (env.empty()) return 1.0;
      const int ne = int(env.size() / 3); const double t = std::max(0.0, std::log(std::max(al, rRef) / rRef) / envDl);
      const int j = std::min(ne - 2, int(t)); const double f = std::min(1.0, t - j);
      return (1 - f) * env[size_t(c) * ne + j] + f * env[size_t(c) * ne + j + 1];
    }
  };
  std::vector<Ray> rays;
  double reachPx = 0;                                                  // where the near part hands over (pixels), the nearest way
  double M[4] = {0, 0, 0, 0}, reachC = 0, r1Max = 0;                   // pixel offset -> table cells (shortest wavelength), the
                                                                       // table's reach (cells), and where every way has handed over (px)
  // Each wavelength hands over to the tails from 0.80 to 0.95 of the table's reach in its own cells (along the table's
  // own reach in every direction: an anamorphic's table reaches further one way). A long wavelength's table reaches
  // further in pixels, so it keeps its own pattern further out: one hand-over for all at the shortest wavelength's made
  // red and green start ~half way out, as lines from where the table read them -- a scratch's fan, still gathering there,
  // came in as a bright grey strand with a seam.
  // tOf: the offset in the shortest wavelength's cells, over the reach; a wavelength lam is at tOf * lamMin / lam.
  inline double tOf(double dx, double dy) const {
    const double u = M[0] * dx + M[1] * dy, v = M[2] * dx + M[3] * dy;
    return std::hypot(u, v) / std::max(1e-9, reachC);
  }
  static double wHand(double t) { return std::max(0.0, std::min(1.0, (t - 0.80) / 0.15)); }   // one wavelength's share, t its own
  double tEnd = 0.95;                                                  // past this every wavelength has handed over
  // the tails' share at t, by channel, for the baseline (its light ~ lam) and the rays (flat in lam): tables over
  // [0.80, tEnd], weighted by each wavelength's part of the channel
  std::vector<float> Wb, Wr; int nW = 0;
  inline void handover(double t, double wb[3], double wr[3]) const {
    if (t <= 0.80 || nW < 2) { const double w = nW < 2 ? wHand(t) : 0.0; for (int c = 0; c < 3; ++c) wb[c] = wr[c] = w; return; }
    if (t >= tEnd) { for (int c = 0; c < 3; ++c) wb[c] = wr[c] = 1; return; }
    const double f = (t - 0.80) / (tEnd - 0.80) * (nW - 1); const int j = std::min(nW - 2, int(f)); const double a = f - j;
    for (int c = 0; c < 3; ++c) {
      wb[c] = (1 - a) * Wb[size_t(c) * nW + j] + a * Wb[size_t(c) * nW + j + 1];
      wr[c] = (1 - a) * Wr[size_t(c) * nW + j] + a * Wr[size_t(c) * nW + j + 1];
    }
  }
  double sv[3] = {0, 0, 0};                                            // the lens's blur: its variance (px^2) by channel (it widens the rays)
  bool ok() const { return nb > 0; }
  // at offset (dx, dy) px (y up), light radius rl px (it widens the rays); with its share there (handover) unless whole
  inline void at(double dx, double dy, float out[3], double rl = 0, bool whole = false) const {
    const double r = std::hypot(dx, dy);
    out[0] = out[1] = out[2] = 0;
    if (r < 1e-6) return;
    double wb[3] = {1, 1, 1}, wr[3] = {1, 1, 1};
    if (!whole) { handover(tOf(dx, dy), wb, wr); if (wb[0] + wb[1] + wb[2] + wr[0] + wr[1] + wr[2] <= 0) return; }
    double a = std::atan2(dy, dx); int i = int(std::floor((a + M_PI) / (2 * M_PI) * nb)); i = ((i % nb) + nb) % nb;
    const double q = rRef / r, q3 = q * q * q;
    if (!envB.empty() && baseImg[i] > 0) {
      const int ne = int(envB.size() / 3); const double t = std::max(0.0, std::log(std::max(r, rRef) / rRef) / envBDl);
      const int j = std::min(ne - 2, int(t)); const double f = std::min(1.0, t - j), sh = baseImg[i];
      for (int c = 0; c < 3; ++c) out[c] = float(wb[c] * base[size_t(i) * 3 + c] * q3 * (1 - sh + sh * ((1 - f) * envB[size_t(c) * ne + j] + f * envB[size_t(c) * ne + j + 1])));
    } else
      for (int c = 0; c < 3; ++c) out[c] = float(wb[c] * base[size_t(i) * 3 + c] * q3);
    for (const Ray& R : rays) {
      const double al = dx * R.ux + dy * R.uy;
      if (al <= 0) continue;
      const double pe = -dx * R.uy + dy * R.ux, ql = rRef / std::max(al, 0.8 * rRef), ql2 = ql * ql;   // (widened, it doesn't run in)
      for (int c = 0; c < 3; ++c) {
        const double s = std::sqrt(R.s[c] * R.s[c] + sv[c] + 0.25 * rl * rl);
        if (std::fabs(pe) > 6 * s + 0.5 * (R.pa + R.pb)) continue;
        out[c] += float(wr[c] * R.a[c] * R.s[c] * 2.5066282746310002 * ql2 * R.fade(c, al, rRef) * sbLineAvg(pe, s, R.pa, R.pb));
      }
    }
  }
};

// a band's tail at (u, v) cells of its table (per cell)
inline double bandTail(const StarBand& B, double u, double v) {
  const double r = std::hypot(u, v);
  if (r < 1e-9) return 0;
  const int nb = int(B.base.size());
  int i = int(std::floor((std::atan2(v, u) + M_PI) / (2 * M_PI) * nb)); i = ((i % nb) + nb) % nb;
  const double q = B.r2 / r;
  double t = B.base[i] * q * q * q;
  for (const StarRay& R : B.rays) {
    const double ca = std::cos(R.ang), sa = std::sin(R.ang), al = u * ca + v * sa;
    if (al <= 0) continue;
    const double pe = -u * sa + v * ca;
    if (std::fabs(pe) > 6 * R.sig) continue;
    const double ql = B.r2 / al;
    t += R.amp * ql * ql * std::exp(-0.5 * pe * pe / (R.sig * R.sig));
  }
  return t;
}

// the band a wavelength reads (nearest centre)
inline int sbBandOf(double nm) { return std::max(0, std::min(SB_NB - 1, int(std::floor((nm - 415.0) / 50.0)))); }

// The tails, in pixels, by channel; reachPx: the common hand-over radius (the shortest band's reach, x0.8)
inline void starTails(const Starburst& SB, const ScatterGeom& G, double size, StarTailRGB& T) {
  T = StarTailRGB();
  if (!SB.ok()) return;
  const double px = 1.0 / G.ppmm;
  double wsum = 0; for (int l = 0; l < G.nL; ++l) wsum += G.eDir[l] * G.cmf[l * 3 + 1];
  if (!(wsum > 0)) return;
  // cells per mm at each wavelength: k = 1 / (lam size dq); a pixel's offset (X, Y mm, y up) -> cells (iJ (X, -Y) k)
  double lmin = 1e30; for (int l = 0; l < G.nL; ++l) lmin = std::min(lmin, double(G.lam[l]));
  {
    const FarField& F = SB.b[0].F; const double k = 1.0 / (lmin * 1e-6 * size * F.dq);
    T.M[0] = k * px * F.iJ[0]; T.M[1] = -k * px * F.iJ[1]; T.M[2] = k * px * F.iJ[2]; T.M[3] = -k * px * F.iJ[3];
    T.reachC = SB.b[0].reach;
  }
  double reach = 1e30, reachMax = 0;                                    // px: the table's reach the nearest way, the furthest
  for (int i = 0; i < 360; ++i) {
    const double a = M_PI * i / 360, c = std::hypot(T.M[0] * std::cos(a) + T.M[1] * std::sin(a), T.M[2] * std::cos(a) + T.M[3] * std::sin(a));
    if (c > 0) { reach = std::min(reach, T.reachC / c); reachMax = std::max(reachMax, T.reachC / c); }
  }
  double lmax = 0; for (int l = 0; l < G.nL; ++l) lmax = std::max(lmax, double(G.lam[l]));
  T.tEnd = 0.95 * lmax / lmin;                                          // (the longest wavelength's 0.95)
  T.reachPx = 0.80 * reach;
  T.r1Max = T.tEnd * reachMax;
  {                                                                     // the hand-over by channel (StarTailRGB::handover)
    T.nW = 64; T.Wb.assign(size_t(T.nW) * 3, 0.0f); T.Wr.assign(size_t(T.nW) * 3, 0.0f);
    for (int c = 0; c < 3; ++c)
      for (int j = 0; j < T.nW; ++j) {
        const double t = 0.80 + (T.tEnd - 0.80) * j / (T.nW - 1); double nb = 0, db = 0, nr = 0, dr = 0;
        for (int l = 0; l < G.nL; ++l) {
          const double s = std::fabs(G.eDir[l] * G.cmf[l * 3 + c]), w = StarTailRGB::wHand(t * lmin / G.lam[l]);
          nr += w * s; dr += s; nb += w * s * G.lam[l]; db += s * G.lam[l];
        }
        T.Wb[size_t(c) * T.nW + j] = float(db > 0 ? nb / db : 1.0); T.Wr[size_t(c) * T.nW + j] = float(dr > 0 ? nr / dr : 1.0);
      }
  }
  T.rRef = std::max(4.0, 0.95 * reach);
  T.nb = SB_ANG;
  T.base.assign(size_t(T.nb) * 3, 0.0f);
  const bool bImg = SB.imgPx > 0 && SB.b[0].baseImg.size() == SB.b[0].base.size();
  if (bImg) T.baseImg.assign(T.nb, 0.0f);
  std::vector<double> qB(G.nL, 0.0), vB(size_t(G.nL) * 3, 0.0);       // (one direction's wavelengths: the fade's weights)
  // the baseline: by direction in the image, summed over wavelengths, at rRef
  parallelFor(T.nb, 8, [&](int i) {
    const double a = -M_PI + 2 * M_PI * (i + 0.5) / T.nb, dx = std::cos(a) * T.rRef, dy = std::sin(a) * T.rRef;
    double acc[3] = {0, 0, 0}, sh = 0, shw = 0;
    for (int l = 0; l < G.nL; ++l) {
      const StarBand& B = SB.b[0]; const FarField& F = B.F;
      const double k = 1.0 / (G.lam[l] * 1e-6 * size * F.dq), X = dx * px, Y = dy * px;
      const double u = (F.iJ[0] * X + F.iJ[1] * -Y) * k, v = (F.iJ[2] * X + F.iJ[3] * -Y) * k;
      const double r = std::hypot(u, v); if (r < 1e-9) continue;
      const int nb = int(B.base.size());
      int j = int(std::floor((std::atan2(v, u) + M_PI) / (2 * M_PI) * nb)); j = ((j % nb) + nb) % nb;
      const double q = B.r2 / r, val = B.base[j] * q * q * q * F.detI * px * px * k * k;        // per cell -> per pixel
      for (int c = 0; c < 3; ++c) acc[c] += val * G.eDir[l] * G.cmf[l * 3 + c];
      if (bImg) { sh += val * G.cmf[l * 3 + 1] * B.baseImg[j]; shw += val * G.cmf[l * 3 + 1]; }
      if (bImg && i == 0) { qB[l] = r * F.dq; for (int c = 0; c < 3; ++c) vB[size_t(l) * 3 + c] = G.eDir[l] * G.cmf[l * 3 + c] * q * q * q * k * k; }
    }
    for (int c = 0; c < 3; ++c) T.base[size_t(i) * 3 + c] = float(std::max(0.0, acc[c] / wsum));
    if (bImg) T.baseImg[i] = float(std::fabs(shw) > 0 ? std::max(0.0, std::min(1.0, sh / shw)) : 0.0);
  });
  // the obstacle image's part of the baseline fades as its softness (as its rays' do, starTails below)
  if (bImg) {
    const double p = SB.imgPx, g2 = 4 * M_PI * M_PI * SB.imgSg * SB.imgSg;
    auto E = [&](double q) { const double x = M_PI * p * q, sc = x < 1e-6 ? 1.0 : std::sin(x) / x, s2 = sc * sc; return s2 * s2 * std::exp(-g2 * q * q); };
    const double e2 = std::max(1e-6, E(SB.b[0].r2 * SB.b[0].F.dq));
    const int ne = 48; T.envBDl = std::log(64.0) / (ne - 1); T.envB.assign(size_t(ne) * 3, 1.0f);
    for (int c = 0; c < 3; ++c)
      for (int j = 0; j < ne; ++j) {
        const double t = std::exp(j * T.envBDl); double num = 0, den = 0;
        // (a baseline falls as 1 / r^3 from rRef: each wavelength's level there, faded by its frequency at r)
        for (int l = 0; l < G.nL; ++l) { const double v = vB[size_t(l) * 3 + c]; num += v * E(qB[l] * t); den += v; }
        T.envB[size_t(c) * ne + j] = float(std::fabs(den) > 0 ? std::max(0.0, std::min(4.0, num / den / e2)) : 1.0);
      }
  }
  // the lens's blur per channel (the bands' spots, weighted as the channels see them)
  for (int c = 0; c < 3; ++c) {
    double a = 0, w = 0;
    for (int l = 0; l < G.nL; ++l) { const int b = sbBandOf(G.lam[l]); const double q = std::fabs(G.eDir[l] * G.cmf[l * 3 + c]); a += q * (b < int(SB.spot.size()) ? SB.spot[b].var : 0.0); w += q; }
    T.sv[c] = w > 0 ? a / w : 0.0;
  }
  // the rays: directions from the table (table frame -> image frame), levels and widths summed over wavelengths
  const StarBand& Gb = SB.b[0];
  for (size_t r = 0; r < Gb.rays.size(); ++r) {
    StarTailRGB::Ray R;
    const FarField& F = Gb.F;
    // a table direction (cu, cv) maps to the image as J (cu, cv) with y flipped
    const double cu = std::cos(Gb.rays[r].ang), cv = std::sin(Gb.rays[r].ang);
    double ix = F.J[0] * cu + F.J[1] * cv, iy = -(F.J[2] * cu + F.J[3] * cv); const double nrm = std::hypot(ix, iy);
    if (!(nrm > 0)) continue;
    R.ux = ix / nrm; R.uy = iy / nrm;
    R.pa = std::max(std::fabs(R.ux), std::fabs(R.uy)); R.pb = std::min(std::fabs(R.ux), std::fabs(R.uy));
    double acc[3] = {0, 0, 0}, sw[3] = {0, 0, 0}, wt[3] = {0, 0, 0};
    std::vector<double> qL(G.nL, 0.0), vL(size_t(G.nL) * 3, 0.0);      // each wavelength's frequency at rRef and share
    for (int l = 0; l < G.nL; ++l) {
      const StarBand& B = SB.b[0];
      if (r >= B.rays.size()) continue;
      const StarRay& S = B.rays[r]; const FarField& FB = B.F;
      const double k = 1.0 / (G.lam[l] * 1e-6 * size * FB.dq);
      const double X = R.ux * T.rRef * px, Y = R.uy * T.rRef * px;
      const double u = (FB.iJ[0] * X + FB.iJ[1] * -Y) * k, v = (FB.iJ[2] * X + FB.iJ[3] * -Y) * k, al = std::hypot(u, v);
      if (al < 1e-9) continue;
      const double cellsPerPx = al / T.rRef;
      const double val = S.amp * (B.r2 / al) * (B.r2 / al) * FB.detI * px * px * k * k;
      const double sigPx = S.sig / cellsPerPx;
      qL[l] = al * FB.dq;
      for (int c = 0; c < 3; ++c) { const double wgt = G.eDir[l] * G.cmf[l * 3 + c]; acc[c] += val * wgt; sw[c] += sigPx * std::fabs(wgt) * val; wt[c] += std::fabs(wgt) * val; vL[size_t(l) * 3 + c] = val * wgt; }
    }
    // the obstacle image's share fades as the image's own softness: its pixel (bilinear: sinc^4 in power) and its
    // Gaussian, relative to where the table read it (r2); the rest carries on as a line
    if (r < Gb.rays.size() && Gb.rays[r].fImg > 0.01 && SB.imgPx > 0) {
      const double fI = Gb.rays[r].fImg, p = SB.imgPx, g2 = 4 * M_PI * M_PI * SB.imgSg * SB.imgSg;
      auto E = [&](double q) { const double x = M_PI * p * q, sc = x < 1e-6 ? 1.0 : std::sin(x) / x, s2 = sc * sc; return s2 * s2 * std::exp(-g2 * q * q); };
      const double e2 = std::max(1e-6, E(Gb.r2 * Gb.F.dq));
      const int ne = 48; R.envDl = std::log(64.0) / (ne - 1); R.env.assign(size_t(ne) * 3, 1.0f);
      for (int c = 0; c < 3; ++c)
        for (int j = 0; j < ne; ++j) {
          const double t = std::exp(j * R.envDl); double num = 0, den = 0;
          for (int l = 0; l < G.nL; ++l) { const double v = vL[size_t(l) * 3 + c]; num += v * E(qL[l] * t); den += v; }
          const double ratio = std::fabs(den) > 0 ? std::max(0.0, std::min(4.0, num / den / e2)) : 1.0;
          R.env[size_t(c) * ne + j] = float(1.0 - fI + fI * ratio);
        }
    }
    // the line's level is its peak, and a line of width s carries s sqrt(2 pi) of it across: a line narrower than the floor
    // is widened with its energy kept (at f/2.8 on HD a blade's line is ~0.17 px). The rays are pixel averages (sbLineAvg):
    // the floor only keeps the width finite.
    for (int c = 0; c < 3; ++c) {
      const double sm = wt[c] > 0 ? sw[c] / wt[c] : 1.0, s = std::max(0.05, sm);
      R.a[c] = std::max(0.0, acc[c] / wsum) * sm / s; R.s[c] = s;
    }
    T.rays.push_back(R);
  }
}

// The near part into a kernel (centre cx, cy; y up): every wavelength from the table, handing over to the tails between
// 0.80 and 0.95 of reachPx, each band spread by the lens's blur (its spot); withTails: the tails fill the rest of the kernel
// (the frame adds them after the light's own blur instead).
inline int sbGoodSize(int x) {                                        // the next 2^a or 3 x 2^a: the FFT's fast sizes
  // (gl_fft's radix-3 and -5 passes are slow: at 8 threads 1024 takes 6 ms, 972 = 4 x 3^5 32 ms, 1000 = 8 x 5^3 44 ms)
  int p = 1; while (p < x) p *= 2;
  int t = 3; while (t < x) t *= 2;
  return std::min(p, t);
}
inline void starKernel(Kernel& K, const Starburst& SB, const StarTailRGB& Tl, const ScatterGeom& G, double size, int threads, bool withTails = true) {
  double wsum = 0; for (int l = 0; l < G.nL; ++l) wsum += G.eDir[l] * G.cmf[l * 3 + 1];
  if (!(wsum > 0) || !SB.ok()) return;
  const double px = 1.0 / G.ppmm;
  const FarField& F = SB.b[0].F;
  // the near part, band by band, in a window of half size Rn about the centre (one buffer when no band has a spot: at
  // size 20 the window is ~4000 px across, and six of them were 1.1 GB)
  auto spotOf = [&](int b) -> const StarSpot* { return b < int(SB.spot.size()) && SB.spot[b].R > 0 && SB.spot[b].g.size() > 1 ? &SB.spot[b] : nullptr; };
  int Rs = 0;
  for (int b = 0; b < SB_NB; ++b) if (spotOf(b)) Rs = std::max(Rs, spotOf(b)->R);
  const int Rn = int(std::ceil(Tl.r1Max)) + 1, wn = 2 * Rn + 1;
  std::vector<float> Nb[SB_NB];
  for (int b = 0; b < (Rs > 0 ? SB_NB : 1); ++b) Nb[b].assign(size_t(wn) * wn * 3, 0.0f);
  const int n = F.n; const size_t ws = size_t(n) + 1;
  const bool ascending = G.nL > 0 && std::is_sorted(G.lam, G.lam + G.nL);
  // each wavelength's constants: pixel offset -> cells, the pixel's half size in cells, per cell -> per pixel and channel
  struct LC { double m[4], hx, hy, cw[3]; int b; };
  std::vector<LC> lc(G.nL);
  for (int l = 0; l < G.nL; ++l) {
    const double k = 1.0 / (G.lam[l] * 1e-6 * size * F.dq), kp = k * px;
    LC& q = lc[l];
    q.m[0] = F.iJ[0] * kp; q.m[1] = -F.iJ[1] * kp; q.m[2] = F.iJ[2] * kp; q.m[3] = -F.iJ[3] * kp;
    q.hx = std::max(0.5, 0.5 * kp * (std::fabs(F.iJ[0]) + std::fabs(F.iJ[1]))); q.hy = std::max(0.5, 0.5 * kp * (std::fabs(F.iJ[2]) + std::fabs(F.iJ[3])));
    for (int c = 0; c < 3; ++c) q.cw[c] = F.detI * kp * kp * G.eDir[l] * G.cmf[l * 3 + c] / wsum;
    q.b = Rs > 0 ? sbBandOf(G.lam[l]) : 0;
  }
  const double rC = 1.0 / std::max(1e-9, Tl.reachC);
  auto S = [&](double xx, double yy) {
    xx = std::max(0.0, std::min(double(n), xx)); yy = std::max(0.0, std::min(double(n), yy));
    const int i = std::min(n - 1, int(xx)), j = std::min(n - 1, int(yy)); const double a = xx - i, b = yy - j;
    const double *p = &F.sat[size_t(j) * ws + i], *q = p + ws;
    return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * q[0] + a * q[1]);
  };
  parallelFor(wn, threads, [&](int y) {
    for (int x = 0; x < wn; ++x) {
      const double dx = x - Rn, dy = y - Rn;
      const double t0 = Tl.tOf(dx, dy);
      if (t0 >= Tl.tEnd) continue;                                    // every wavelength in the tails
      // (a wavelength lam is at t0 lamMin / lam of its own reach: those at or under t0 lamMin / 0.95 have handed over)
      int l0 = 0;
      if (ascending) { const double cut = t0 * G.lam[0] / 0.95; while (l0 < G.nL && G.lam[l0] * 1.000001 < cut) ++l0; }
      for (int l = l0; l < G.nL; ++l) {
        const LC& q = lc[l];
        const double u = q.m[0] * dx + q.m[1] * dy, v = q.m[2] * dx + q.m[3] * dy;
        const double w = StarTailRGB::wHand(std::sqrt(u * u + v * v) * rC);   // its own hand-over
        if (w >= 1) continue;
        const double x0 = u - q.hx + F.org, x1 = u + q.hx + F.org, y0 = v - q.hy + F.org, y1 = v + q.hy + F.org;
        const double box = (S(x1, y1) - S(x0, y1) - S(x1, y0) + S(x0, y0)) / ((x1 - x0) * (y1 - y0));
        if (!(box > 0)) continue;
        const double a = box * (1 - w);
        float* o = &Nb[q.b][(size_t(y) * wn + x) * 3];
        for (int c = 0; c < 3; ++c) o[c] += float(a * q.cw[c]);
      }
    }
  });
  // bands without a spot go straight in; the rest are spread by theirs (one FFT size; summed as spectra, two inverses)
  auto put = [&](int x, int y, const float* v) {                       // window (x, y) -> the kernel, cropped
    const int kx = x - Rn + int(std::lround(K.cx)), ky = y - Rn + int(std::lround(K.cy));
    if (kx < 0 || ky < 0 || kx >= K.w || ky >= K.h) return;
    float* o = &K.a[(size_t(ky) * K.w + kx) * 3];
    for (int c = 0; c < 3; ++c) o[c] += v[c];
  };
  // (when any band has a spot every band goes through the transform, unspread ones as they are: a channel's bands can
  // differ in sign (the 440 nm band's green is negative in ACEScg) and only their sum may be judged)
  if (Rs == 0) for (int y = 0; y < wn; ++y) for (int x = 0; x < wn; ++x) put(x, y, &Nb[0][(size_t(y) * wn + x) * 3]);   // (one buffer)
  if (Rs > 0) {
    const int M = sbGoodSize(wn + 2 * Rs);
    std::vector<cf> A1(size_t(M) * M, cf(0, 0)), A2(A1), X1, X2, Gs;
    std::vector<cf> D1(size_t(M) * M, cf(0, 0)), D2(D1);              // the unspread bands, summed (one transform)
    bool anyD = false;
    for (int b = 0; b < SB_NB; ++b) {
      if (!spotOf(b)) {
        for (int y = 0; y < wn; ++y) for (int x = 0; x < wn; ++x) {
          const float* v = &Nb[b][(size_t(y) * wn + x) * 3];
          D1[size_t(y) * M + x] += cf(v[0], v[1]); D2[size_t(y) * M + x] += cf(v[2], 0.0f);
        }
        anyD = true;
        continue;
      }
      const StarSpot& Sp = *spotOf(b); const int sw = 2 * Sp.R + 1;
      X1.assign(size_t(M) * M, cf(0, 0)); X2.assign(size_t(M) * M, cf(0, 0)); Gs.assign(size_t(M) * M, cf(0, 0));
      for (int y = 0; y < wn; ++y) for (int x = 0; x < wn; ++x) {
        const float* v = &Nb[b][(size_t(y) * wn + x) * 3];
        X1[size_t(y) * M + x] = cf(v[0], v[1]); X2[size_t(y) * M + x] = cf(v[2], 0.0f);
      }
      for (int y = 0; y < sw; ++y) for (int x = 0; x < sw; ++x) {
        const float g = Sp.g[size_t(y) * sw + x];
        if (g != 0) Gs[size_t(((y - Sp.R) % M + M) % M) * M + ((x - Sp.R) % M + M) % M] = cf(g, 0.0f);
      }
      fft2(X1, M, M, false, threads); fft2(X2, M, M, false, threads); fft2(Gs, M, M, false, threads);
      parallelFor(M, threads, [&](int y) { for (int x = 0; x < M; ++x) { const size_t q = size_t(y) * M + x; A1[q] += X1[q] * Gs[q]; A2[q] += X2[q] * Gs[q]; } });
    }
    if (anyD) {
      fft2(D1, M, M, false, threads); fft2(D2, M, M, false, threads);
      for (size_t q = 0; q < A1.size(); ++q) { A1[q] += D1[q]; A2[q] += D2[q]; }
    }
    fft2(A1, M, M, true, threads); fft2(A2, M, M, true, threads);
    const float sc = 1.0f / (float(M) * float(M));
    const int ext = Rn + Rs;
    for (int y = -Rs; y < wn + Rs; ++y) for (int x = -Rs; x < wn + Rs; ++x) {
      (void)ext;
      const size_t q = size_t((y % M + M) % M) * M + (x % M + M) % M;
      const float v[3] = {A1[q].real() * sc, A1[q].imag() * sc, A2[q].real() * sc};   // (no clamp: as the bands put straight in)
      put(x, y, v);
    }
  }
  if (withTails) {
    parallelFor(K.h, threads, [&](int y) {
      for (int x = 0; x < K.w; ++x) {
        const double dx = x - K.cx, dy = y - K.cy;
        if (Tl.tOf(dx, dy) <= 0.80) continue;
        float t[3]; Tl.at(dx, dy, t);                                   // (its share by channel inside)
        float* o = &K.a[(size_t(y) * K.w + x) * 3];
        for (int c = 0; c < 3; ++c) o[c] += t[c];
      }
    });
  }
}
}  // namespace glc

namespace glc {
// the tails' share of a kernel (added after the light's disc has blurred the near part: one function inside and outside)
inline void starKernelTails(Kernel& K, const StarTailRGB& Tl, double rl, int threads) {
  parallelFor(K.h, threads, [&](int y) {
    for (int x = 0; x < K.w; ++x) {
      const double dx = x - K.cx, dy = y - K.cy;
      if (Tl.tOf(dx, dy) <= 0.80) continue;
      float t[3]; Tl.at(dx, dy, t, rl);                                 // (its share by channel inside)
      float* o = &K.a[(size_t(y) * K.w + x) * 3];
      for (int c = 0; c < 3; ++c) o[c] += t[c];
    }
  });
}
}  // namespace glc
