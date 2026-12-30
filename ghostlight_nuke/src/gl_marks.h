// Glass marks: hairline marks on a lens's front glass, each throwing a streak of light. No Nuke dependency (GhostLight.cpp is
// the node; its "glass marks" sits under the starburst).
//
// A hairline at P on the front glass, running along g, spreads the light that meets it across itself: a ray that comes in along
// dL leaves along any d with (d - dL) . g = 0, with the hairline's own diffraction |w sinc(w q / lambda)|^2 / lambda in q, how far
// it turned (a doubled line: x 4 cos^2(pi gap q / lambda)). Only what then passes the iris reaches the sensor. So on screen:
//   * the streak is a piece of a line through the light, at right angles to the mark;
//   * it only shows inside a disc that stays put on screen as the light moves: the iris, out of focus, seen from P. As the light
//     pans right its streak starts on the light's right, slides through it and ends on its left;
//   * its colours sit at fixed distances from the light (finer marks: further out);
//   * stopping down shrinks the discs, so the streaks shorten and break up;
//   * a straight mark throws one thin line however long it is, a bent one a fan.
// All of that is in closed form, so nothing is sampled at random and a slow pan has no crawl.
//
// Like the starburst it is ITS OWN LENS, whatever prescription is loaded: a 17 mm wide angle on a 36 x 24 frame, its front glass a
// gentle dome 24.8 mm in front of the entrance pupil. (On a normal lens the discs are larger than the frame, and marks look like
// a plain star.) The frame's f-stop and blades shape its iris, open fully at the starburst's f/2.
// REAR marks are the same hairlines on the back of its last glass, 37.4 mm in front of the sensor (a retrofocus wide angle's). Nothing
// sits behind them, so no iris cuts their streaks: each is one unbroken ray right through the light. The beam on its way to the light's
// image covers only its iris-shaped footprint there, so a few dozen are lit at a time, and as the light moves rays go out and others
// come on. Stopping down shrinks the footprint: fewer rays, not shorter ones. Their rainbows are 2.2 x as long as the front's.
// Units are GhostLight's: relative to the light the open lens focuses. ASSUMED: how many marks, how wide and how strong.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "bf_core.h"
#include "gl_starburst.h"

namespace glg {

static const double kF = 17.0, kDepth = 24.8, kDome = 62.0, kGlass = 28.0;   // mm: focal length, glass to pupil, the dome's radius, the marked radius
static const double kBack = 37.4, kBackGlass = 12.0, kExit = 60.0;             // mm: the back glass to the sensor, its marked radius, the exit pupil to the sensor (ASSUMED)
static const double kStrength = 6.0;                                        // how strongly a mark turns light, next to an opaque line its width
static const int kLut = 512; static const double kQMax = 1.6;

struct Settings {
  glc::Settings g;                                // the format, light, f-stop, blades and colour space (nothing of the lens)
  glc::StarSettings star;                         // its iris is fully open at star.fnoOpen
  std::vector<std::array<double, 3>> at;          // the light along the shutter: x, y, its share of it (empty: g.lightX, lightY)
  float light[3] = {1e5f, 1e5f, 1e5f};
  float lightPx = 0.0f;                           // the light's radius on screen
  int count = 1500;                               // marks on the glass
  float length = 7.5f;                            // a streak's longest, wide open, % of the frame's width
  float width = 2.0f;                             // um, the marks' middle width
  float curve = 1.0f, wipe = 0.5f, rotDeg = 0.0f; // how bent they are; how much they line up; the glass turned
  int seed = 0, threads = 0;
  bool rear = false;                              // on the back glass (length has no say there)
};

struct Mark { double x, y, th, len, cu, amp; };
struct Set { std::vector<Mark> m; std::vector<float> lut; };                 // lut: each mark's colour against q, kLut x 3

struct Rng {                                      // (one stream a mark, so more marks only add to those there)
  uint64_t s;
  double u() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return double((z ^ (z >> 31)) >> 11) / 9007199254740992.0; }
  double n() { const double a = std::sqrt(-2 * std::log(std::max(u(), 1e-12))); return a * std::cos(2 * M_PI * u()); }
};

inline double softness(int W) { return std::max(0.6, 0.00075 * W); }        // the lens's own blur, px (a Gaussian's sigma)

template <class F> inline void each(int n, int threads, const F& f) {        // (a fixed share each: the same sums every time)
  std::vector<std::thread> p; for (int t = 0; t < threads; ++t) p.emplace_back([&, t]() { for (int i = t; i < n; i += threads) f(i, t); });
  for (auto& t : p) t.join();
}

// the marks and their colours: kept while the knobs that shape them stay
inline std::shared_ptr<const Set> marks(const Settings& S, int threads) {
  const int n = std::max(0, std::min(S.count, 20000));
  static std::mutex locks[2]; static std::vector<double> keys[2]; static std::shared_ptr<const Set> sets[2]; std::mutex& lock = locks[S.rear]; std::vector<double>& key = keys[S.rear]; std::shared_ptr<const Set>& kept = sets[S.rear];
  const std::vector<double> k{double(n), double(S.width), double(S.curve), double(S.wipe), double(S.seed), double(S.g.space)};
  std::lock_guard<std::mutex> lk(lock);
  if (kept && k == key) return kept;
  auto o = std::make_shared<Set>(); o->m.resize(size_t(n)); o->lut.assign(size_t(n) * kLut * 3, 0.0f);
  const glc::SpectralTable& sp = glc::spectralTable(S.g.space, glc::ML);
  double yw = 0; for (int l = 0; l < sp.n; ++l) yw += sp.cmf[l * 3 + 1];
  const double wipe = std::max(0.0, std::min(1.0, double(S.wipe))), share = std::min(1.0, 1.1 * wipe), apart = std::min(1.0, 2 * (1 - wipe)), loose = 0.42 - 0.34 * wipe;
  each(n, threads, [&](int i, int) {
    Rng r{uint64_t(S.seed + 1) * 0xD1342543DE82EF95ull + uint64_t(i) * 0xA24BAED4963EE407ull + (S.rear ? 0x7F4A7C159E3779B9ull : 0)}; r.u();
    Mark& m = o->m[size_t(i)];
    const double rad = (S.rear ? kBackGlass : kGlass) * std::sqrt(r.u()), a = 2 * M_PI * r.u(); m.x = rad * std::cos(a); m.y = rad * std::sin(a);
    // the wipes: most along one direction, others across it. wipe 0: every way; 1: all along it
    const double pick = r.u(), free = M_PI * r.u(), jit = r.n(), in = r.u();
    const double off = pick < 0.35 ? 0.0 : pick < 0.60 ? 15.0 : pick < 0.85 ? -55.0 : -106.0;
    m.th = in < share ? (118.0 + off * apart) * M_PI / 180 + jit * loose : free;
    m.len = std::min(8.0, std::exp(std::log(2.0) + 0.8 * r.n()));
    m.cu = std::max(-0.16 / m.len, std::min(0.16 / m.len, 0.02 * r.n())) * std::max(0.0, double(S.curve));
    const double c = r.u(), rel = (c < 0.13 ? 0.25 : c < 0.45 ? 0.6 : c < 0.88 ? 1.1 : 2.0) * std::exp(0.2 * r.n());
    const double w = std::max(0.05, rel * std::max(0.05, double(S.width))) * 1e-3;                 // mm
    const double gap = r.u() < 0.25 ? (5 + 9 * r.u()) * 1e-3 : 0.0; r.u();
    m.amp = kStrength * 0.35e-3 * std::exp(1.25 * r.n()) / w;                                       // (a wide mark is a shallow one)
    float* q = &o->lut[size_t(i) * kLut * 3];
    for (int j = 0; j < kLut; ++j) {
      const double t = kQMax * j / (kLut - 1); double s[3] = {0, 0, 0};
      for (int l = 0; l < sp.n; ++l) {
        const double lam = sp.lam[l] * 1e-6, u = M_PI * w * t / lam, sn = u < 1e-6 ? 1.0 : std::sin(u) / u, v = gap > 0 ? std::cos(M_PI * gap * t / lam) : 0.0;
        const double p = w * w / lam * sn * sn * (gap > 0 ? 4 * v * v : 1.0); for (int c3 = 0; c3 < 3; ++c3) s[c3] += p * sp.cmf[l * 3 + c3];
      }
      for (int c3 = 0; c3 < 3; ++c3) q[j * 3 + c3] = float(s[c3] / yw);
    }
  });
  key = k; kept = o;
  return kept;
}

// the frame's glass marks (W x H x 3, Nuke's y up), gain 1. false: aborted
inline bool render(const Settings& S, std::vector<float>& out, const std::function<bool()>& aborted = nullptr) {
  const int W = S.g.W, H = S.g.H; out.assign(size_t(std::max(0, W)) * std::max(0, H) * 3, 0.0f);
  if (W < 2 || H < 2 || S.count < 1) return true;
  int threads = S.threads > 0 ? S.threads : int(std::max(1u, std::thread::hardware_concurrency())); // (a picture each, added up at the end: 400 MB at most)
  threads = std::max(1, std::min({threads, 12, std::max(2, int(400e6 / (12.0 * W * H)))}));
  const std::shared_ptr<const Set> M = marks(S, threads); const int n = int(M->m.size());
  const double mm = std::min(36.0 / W, 24.0 / H), cx = 0.5 * W, cy = 0.5 * H;                       // the frame inside the lens's 36 x 24
  // the iris: its opening against the open pupil's radius, by direction; and that radius, from the streaks' length
  glc::Tracer T = glc::sbIris(S.g, S.star); static const int NA = 720; std::vector<double> ir(NA + 1);
  for (int i = 0; i <= NA; ++i) ir[size_t(i)] = std::min(1.0, glc::irisRadius(T, 2 * M_PI * (i % NA) / NA, 3.0 * std::max(1.0f, T.irisSemi)));
  double area = 0, rmax = 0; for (int i = 0; i < NA; ++i) { area += ir[size_t(i)] * ir[size_t(i)] / NA; rmax = std::max(rmax, ir[size_t(i)]); }
  if (!(area > 1e-9)) return true;
  const double pupil = std::max(0.002, 0.01 * double(S.length)) * 36.0 * kDepth / (2 * kF), scale = 1.0 / (M_PI * 2.0 * 2.0 * area);
  std::vector<std::array<double, 3>> at = S.at; if (at.empty()) at.push_back({double(S.g.lightX), double(S.g.lightY), 1.0});
  const double cr = std::cos(S.rotDeg * M_PI / 180), sr = std::sin(S.rotDeg * M_PI / 180), mag = kF / kDepth / mm;   // px a mm on the glass
  std::vector<std::vector<float>> img; img.resize(size_t(threads));
  std::atomic<bool> stop{false};
  each(n, threads, [&](int i, int th) {
    if (stop || ((i / threads) % 32 == 0 && aborted && aborted())) { stop = true; return; }
    std::vector<float>& I = img[size_t(th)]; if (I.empty()) I.assign(size_t(W) * H * 3, 0.0f);
    const Mark& m = M->m[size_t(i)]; const float* lut = &M->lut[size_t(i) * kLut * 3];
    if (S.rear) {                                                            // flat glass, straight on to the sensor
      const int K = std::max(1, int(std::ceil(m.len / std::min(0.25, 1.0 / (std::fabs(m.cu) * 0.5 * W + 1e-9))))); const double ds = m.len / K, open = kBack / (2 * std::max(0.5, double(S.star.fnoOpen)));
      for (int j = 0; j < K; ++j) {
        const double s = (j + 0.5) * ds - 0.5 * m.len, t0 = m.th + m.cu * s, bend = 0.5 * m.cu * s * s, lx = m.x + s * std::cos(m.th) - bend * std::sin(m.th), ly = m.y + s * std::sin(m.th) + bend * std::cos(m.th);
        const double px = cr * lx - sr * ly, py = sr * lx + cr * ly, ct = cr * std::cos(t0) - sr * std::sin(t0), st = sr * std::cos(t0) + cr * std::sin(t0), ease = std::pow(std::sin(M_PI * (j + 0.5) / K), 0.4);
        for (const auto& L : at) {
          const double ix = (L[0] - cx) * mm, iy = (L[1] - cy) * mm, ax = px - ix * (1 - kBack / kExit), ay = py - iy * (1 - kBack / kExit);      // the light's image; from the middle of its footprint
          double an = std::atan2(ay, ax) * NA / (2 * M_PI); if (an < 0) an += NA; const double lim = open * ir[size_t(std::min(NA - 1, int(an)))], lit = 0.5 + (lim - std::hypot(ax, ay)) / 0.3; if (lit <= 0) continue;
          const double X = ix - px, Y = iy - py, dn = 1 / std::sqrt(X * X + Y * Y + kBack * kBack), dx = X * dn, dy = Y * dn, dz = kBack * dn, dg = dx * ct + dy * st, dh = -dx * st + dy * ct;
          const double step = 0.5 * mm / kBack * dz * dz * dz, w0 = m.amp * ease * ds * step * scale * dz * L[2] * std::min(1.0, lit) * (kF / kBack) * (kF / kBack); const int far = int(std::ceil(1.7 * std::hypot(double(W), double(H)) / 0.5));
          for (int dir = -1; dir <= 1; dir += 2) for (int k = dir > 0 ? 0 : 1; k < far; ++k) {
            const double q = dir * k * step, b = dh + q, c2 = 1 - dg * dg - b * b; if (c2 <= 0.02) break;
            const double cn = std::sqrt(c2), sx = (dg * ct - b * st) / cn, sy = (dg * st + b * ct) / cn, Xp = cx + (px + sx * kBack) / mm - 0.5, Yp = cy + (py + sy * kBack) / mm - 0.5;
            if ((dir * -st > 0 ? Xp >= W : dir * -st < 0 && Xp < -1) || (dir * ct > 0 ? Yp >= H : dir * ct < 0 && Yp < -1)) break;     // past the frame for good
            const int xi = int(std::floor(Xp)), yi = int(std::floor(Yp)); if (xi < -1 || yi < -1 || xi >= W || yi >= H) continue;
            const double lq = std::min(std::fabs(q) / kQMax, 0.99999) * (kLut - 1); const int il = int(lq); const float fl = float(lq - il), fx = float(Xp - xi), fy = float(Yp - yi); const float* c0 = lut + il * 3; float col[3];
            for (int c = 0; c < 3; ++c) col[c] = float(w0) * ((1 - fl) * c0[c] + fl * c0[c + 3]);
            for (int c4 = 0; c4 < 4; ++c4) { const int x2 = xi + (c4 & 1), y2 = yi + (c4 >> 1); if (x2 < 0 || y2 < 0 || x2 >= W || y2 >= H) continue;
              const float u = ((c4 & 1) ? fx : 1 - fx) * ((c4 >> 1) ? fy : 1 - fy); float* p = &I[(size_t(y2) * W + x2) * 3]; p[0] += u * col[0]; p[1] += u * col[1]; p[2] += u * col[2]; }
          }
        }
      }
      return;
    }
    // along the mark: close enough that neither its discs nor its fan show as steps
    const int K = std::max(1, int(std::ceil(m.len / std::min(1.5 / mag, 1.0 / (std::fabs(m.cu) * 0.4 * W + 1e-9))))); const double ds = m.len / K;
    for (int j = 0; j < K; ++j) {
      const double s = (j + 0.5) * ds - 0.5 * m.len, t0 = m.th + m.cu * s, bend = 0.5 * m.cu * s * s;
      const double lx = m.x + s * std::cos(m.th) - bend * std::sin(m.th), ly = m.y + s * std::sin(m.th) + bend * std::cos(m.th);
      const double px = cr * lx - sr * ly, py = sr * lx + cr * ly, rr = px * px + py * py; if (rr > (kGlass + 4) * (kGlass + 4)) continue;
      const double ct = cr * std::cos(t0) - sr * std::sin(t0), st = sr * std::cos(t0) + cr * std::sin(t0);
      // the dome there: its height, its normal (toward the lens), the mark's direction in it and the way across
      const double root = std::sqrt(kDome * kDome - rr), Z = kDepth - (kDome - root), nn[3] = {-px / kDome, -py / kDome, root / kDome};
      double g[3] = {ct, st, -(ct * nn[0] + st * nn[1]) / nn[2]}; const double gn = 1 / std::sqrt(1 + g[2] * g[2]); for (double& v : g) v *= gn;
      const double h[3] = {nn[1] * g[2] - nn[2] * g[1], nn[2] * g[0] - nn[0] * g[2], nn[0] * g[1] - nn[1] * g[0]};
      // toward the pupil's centre, and how far round it the iris reaches
      const double en = std::sqrt(rr + Z * Z), e[3] = {-px / en, -py / en, Z / en}, R = 1.15 * pupil * rmax / en;
      const double eg = e[0] * g[0] + e[1] * g[1] + e[2] * g[2], eh = e[0] * h[0] + e[1] * h[1] + e[2] * h[2];
      const double step = 0.5 * mm / kF * e[2] * e[2] * e[2], ease = std::pow(std::sin(M_PI * (j + 0.5) / K), 0.4);
      for (const auto& L : at) {
        const double X = (L[0] - cx) * mm / kF, Y = (L[1] - cy) * mm / kF, dn = 1 / std::sqrt(1 + X * X + Y * Y), d[3] = {X * dn, Y * dn, dn};
        const double dg = d[0] * g[0] + d[1] * g[1] + d[2] * g[2], face = d[0] * nn[0] + d[1] * nn[1] + d[2] * nn[2];
        if (std::fabs(eg - dg) > R || face <= 0) continue;
        const double dh = d[0] * h[0] + d[1] * h[1] + d[2] * h[2], w0 = m.amp * ease * ds * step * scale * face * L[2];
        const int k0 = int(std::floor((eh - R - dh) / step)), k1 = int(std::ceil((eh + R - dh) / step));
        for (int k = k0; k <= k1; ++k) {
          const double q = k * step, b = dh + q, c2 = 1 - dg * dg - b * b; if (c2 <= 1e-4) continue;
          const double cn = std::sqrt(c2), o0 = dg * g[0] + b * h[0] + cn * nn[0], o1 = dg * g[1] + b * h[1] + cn * nn[1], o2 = dg * g[2] + b * h[2] + cn * nn[2]; if (o2 <= 0.05) continue;
          const double sx = o0 / o2, sy = o1 / o2, ax = px + sx * Z, ay = py + sy * Z, ar = std::sqrt(ax * ax + ay * ay);     // where it meets the iris
          double an = std::atan2(ay, ax) * NA / (2 * M_PI); if (an < 0) an += NA; const int ia = std::min(NA - 1, int(an)); const double fa = an - ia;
          const double lim = pupil * ((1 - fa) * ir[size_t(ia)] + fa * ir[size_t(ia) + 1]), edge = 0.5 + (lim - ar) / (mm / kF * Z); if (edge <= 0) continue;   // (its edge a pixel soft)
          const double Xp = cx + sx * kF / mm - 0.5, Yp = cy + sy * kF / mm - 0.5; const int xi = int(std::floor(Xp)), yi = int(std::floor(Yp)); if (xi < -1 || yi < -1 || xi >= W || yi >= H) continue;
          const double lq = std::min(std::fabs(q) / kQMax, 0.99999) * (kLut - 1); const int il = int(lq); const float fl = float(lq - il), wt = float(w0 * std::min(1.0, edge)), fx = float(Xp - xi), fy = float(Yp - yi);
          const float* c0 = lut + il * 3; float col[3]; for (int c = 0; c < 3; ++c) col[c] = wt * ((1 - fl) * c0[c] + fl * c0[c + 3]);
          for (int c4 = 0; c4 < 4; ++c4) {
            const int x2 = xi + (c4 & 1), y2 = yi + (c4 >> 1); if (x2 < 0 || y2 < 0 || x2 >= W || y2 >= H) continue;
            const float u = ((c4 & 1) ? fx : 1 - fx) * ((c4 >> 1) ? fy : 1 - fy); float* p = &I[(size_t(y2) * W + x2) * 3]; p[0] += u * col[0]; p[1] += u * col[1]; p[2] += u * col[2];
          }
        }
      }
    }
  });
  if (stop) return false;
  each(H, threads, [&](int y, int) { for (const auto& I : img) if (!I.empty()) { const float* a = &I[size_t(y) * W * 3]; float* b = &out[size_t(y) * W * 3]; for (int x = 0; x < W * 3; ++x) b[x] += a[x] * S.light[x % 3]; } });
  // the lens's own sharpness (the same share of the frame at any size), and the light's size
  const double soft = softness(W); bf::gaussBlur(out, W, H, std::sqrt(soft * soft + 0.25 * double(S.lightPx) * S.lightPx), threads);
  return true;
}

}  // namespace glg
