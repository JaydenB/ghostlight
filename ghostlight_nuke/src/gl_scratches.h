// Scratches on the front glass, with rainbows inside (bokeh scratches). No Nuke dependency.
//
// A chip or a scratch on the outside of the front glass is a mark of gl_glints.h that light passes THROUGH:
// each colour is sent into its own pattern of directions round the light's own. The lens is focused far away, so the mark shows as
// the opening of the iris seen from that point on the glass: a disc that stays where it is, lit only while the light is near it, its
// rainbow sliding through as the light moves. The discs are traced through the loaded lens: on an anamorphic they come out close to
// round after the desqueeze, since the glass sits in front of the squeeze and as near as a mark can be.
//
// Settings: how many, how much they gather in a few places, how deep, how large, how irregular, the seed.
#pragma once
#include "gl_walls.h"

namespace gls {

struct Settings {
  glw::Settings w;             // the format, the lens's settings, the light (its walls are not used)
  float amount = 60.0f;        // scratches on the whole glass
  float cluster = 0.5f;        // 0: anywhere on the glass, 1: gathered in a few small patches
  float depth = 0.5f;          // 0: a faint polish mark (0.08 um), 1: a deep cut (2 um)
  float size = 1.0f;           // x a scratch of 10 to 35 um: larger = finer, denser rainbows, and more light
  float irregular = 0.5f;      // 0: alike, all along one wipe; 1: every size, direction, depth and strength, bent and crossing, some long
  int seed = 0;
};
constexpr double kAreaMm2 = 0.05;     // CALIBRATED by eye: the glass one mark spoils (a scratch 5 mm long and 10 um wide)

// the scratches themselves on a glass of radius R0: P: x and y only
inline std::vector<glt::Mark> scratches(const Settings& S, double R0) {
  auto unit = [](float v) { return double(std::max(0.0f, std::min(1.0f, v))); };
  const int n = std::max(0, std::min(2000, int(std::lround(S.amount)))); const double cl = unit(S.cluster), dp = unit(S.depth), irr = unit(S.irregular), some = std::min(1.0, 2 * irr), size = std::max(0.1f, std::min(8.0f, S.size));
  double cx[5], cy[5], cs[5], wipe;
  { gll::Rng r{uint64_t(S.seed + 1) * 0xA24BAED4963EE407ull}; r.u(); for (int i = 0; i < 5; ++i) { const double a = 2 * M_PI * r.u(), q = 0.8 * R0 * std::sqrt(r.u()); cx[i] = q * std::cos(a); cy[i] = q * std::sin(a); cs[i] = R0 * (0.02 + 0.07 * r.u()); } wipe = M_PI * r.u(); }
  std::vector<glt::Mark> out; out.reserve(size_t(n) * 2);
  for (int i = 0; i < n; ++i) {
    gll::Rng r{uint64_t(S.seed + 1) * 0x9E3779B97F4A7C15ull + uint64_t(i) * 0xD1342543DE82EF95ull}; r.u(); auto vary = [&](double lo, double hi) { return 0.5 * (lo + hi) + some * (hi - lo) * (r.u() - 0.5); };
    const double a = 2 * M_PI * r.u(), q = 0.98 * R0 * std::sqrt(r.u()), w = r.u(); double X = q * std::cos(a), Y = q * std::sin(a);     // it has one place on the glass and one in a patch: more cluster moves more of them over
    const int c = std::min(4, int(5 * r.u() * r.u())); const double gx = r.g(), gy = r.g(); if (w < cl) { X = cx[c] + cs[c] * gx; Y = cy[c] + cs[c] * gy; }
    const double rel = std::exp(0.75 * irr * r.g()), sz = size * rel; const bool cut = r.u() < 1 - 0.55 * some;                        // a cut (its light in one stripe) or a chip
    glt::Mark x; x.n[0] = x.n[1] = 0; x.n[2] = -1; x.t1[0] = 1; x.t1[1] = x.t1[2] = 0; x.t2[1] = 1; x.t2[0] = x.t2[2] = 0; x.P[2] = 0;
    x.th = float(wipe + 0.5 * M_PI * some * (2 * r.u() - 1)); x.len = cut ? float(vary(10, 35) * sz) : 0.0f; x.bend = float(3 * irr * r.g()); x.wid = float(vary(1.6, 4.2) * std::exp(0.35 * irr * r.g()));
    x.depth = float(0.08 * std::exp(std::log(25.0) * dp + 0.7 * irr * r.g())); x.haze = float(vary(0.03, 0.18));
    const double sg = 0.5 + 0.8 * irr, spread = vary(9, 31) * sz, rough = std::min(1.0, 0.35 + 0.65 * dp * vary(0.5, 1.5)); const double share = std::exp(sg * r.g() - 0.5 * sg * sg) * size * std::min(3.0, rel);
    // a long scratch is a row of these along its bend, close enough that their discs melt into one long shape
    const int parts = r.u() < 0.35 * irr ? 4 + int(7 * r.u()) : 1; const double step = 0.85 * std::sqrt(size), turn = 0.16 * irr * r.g(); double along = x.th;
    for (int k = 0; k < parts; ++k) {
      glt::Mark y = x; y.P[0] = X; y.P[1] = Y; y.th = float(along); const double z = parts > 1 ? (k + 0.5) / parts * 2 - 1 : 0; y.share = float(share * (parts > 1 ? 1.8 * std::pow(1 - z * z, 0.7) / parts * 2.2 : 1.0));
      if (parts > 1) { y.soft = float(1.5 * step); y.len *= 1.6f; }
      y.m = std::max(2, std::min(glt::kMaxGrooves, int(2.5 + rough * 6 + 2 * r.u()))); double s = 0;
      for (int g = 0; g < y.m; ++g) {                                    // its grooves: side by side; irregular = also along itself, some far out (fine grain in the rainbow), of uneven strength
        const double far = r.u() < 0.35 * irr ? 2.8 : 1.0, u = spread * far * r.g(), v = spread * far * (cut ? 0.12 + 0.8 * irr * irr + 0.1 * irr : 0.35 + 0.65 * some) * r.g(), ct = std::cos(y.th), st = std::sin(y.th);
        y.x[g] = float(-u * st + v * ct); y.y[g] = float(u * ct + v * st); y.a[g] = float((0.35 + r.u()) * std::exp(0.6 * irr * r.g()) / std::sqrt(far)); s += double(y.a[g]) * y.a[g];
      }
      for (int g = 0; g < y.m; ++g) y.a[g] /= float(std::sqrt(s));
      if (std::hypot(X, Y) < 0.995 * R0) out.push_back(y);
      X += step * std::cos(along); Y += step * std::sin(along); along += turn;
    }
  }
  return out;
}

struct MarkSet { std::vector<glt::Mark> m; std::vector<glt::Disc> d; };

// the marks and their discs: kept while the lens, the iris, the format and the marks stay
inline std::shared_ptr<const MarkSet> markSet(const glc::LensData& L, const Settings& S, const glc::SpectralTable& sp, int threads) {
  static std::mutex lock; static std::vector<double> key; static std::shared_ptr<const MarkSet> kept; const bf::Settings& B = S.w.b;
  std::vector<double> k{double(B.W), double(B.H), double(B.halfX), double(B.fno), double(B.blades), double(B.rotDeg), double(B.clearStop), double(B.bladeCurve), double(B.bladeWear), double(B.bladeSeed),
                        double(S.w.focusMm), double(B.coatPreset), double(B.coatSeed), double(S.amount), double(S.cluster), double(S.depth), double(S.size), double(S.irregular), double(S.seed), double(sp.n)};
  for (const auto& s : L.s) for (size_t v = 0; v < s.size(); ++v) k.push_back(double(s[v]));
  std::lock_guard<std::mutex> lk(lock); if (kept && k == key) return kept;
  auto R = std::make_shared<MarkSet>(); glc::Tracer T; glw::tracer(L, S.w, sp, T); T.lightX = 0.5f * B.W; T.lightY = 0.5f * B.H; T.init();
  glw::Settings Q = S.w; Q.b.fno = 0; Q.b.bladeCurve = Q.b.bladeWear = 0; glc::Tracer Tw; glw::tracer(L, Q, sp, Tw); Tw.lightX = T.lightX; Tw.lightY = T.lightY; Tw.init();
  gll::Settings S0; S0.metal = gll::kBezel; S0.streakDeg = 0; const gll::Model M = gll::model(S0, T);
  const double R0 = T.R0; const int l = sp.n / 2; const double lam = sp.lam[l];
  auto onGlass = [&](double x, double y, double* P) {
    float p[3] = {float(x), float(y), T.sZ[0] - 60.0f}, d[3] = {0, 0, 1}, h[3], n[3]; if (T.isect(0, p, d, h, n) == 0) return false;
    P[0] = x; P[1] = y; P[2] = h[2] - 0.05; return true;
  };
  // where the iris is seen from the glass: a full look from the middle and from beside it, then every mark's own look starts there
  double c0[2] = {0, 0}, hw[2] = {1.2, 1.2}, sl[2] = {0, 0}; bool aimed = false;
  { double P[3]; glt::Disc D; auto mid = [&](double x, double y, double o[4]) { if (!onGlass(x, y, P) || (glt::disc(Tw, T, M, lam, l, P, 0, 0, 1.2, 1.2, 20, B.W, B.H, nullptr, D), D.K == 0)) return false;
      o[0] = D.u0 + 0.5 * D.h * (D.K - 1); o[1] = D.v0 + 0.5 * D.hv * (D.K - 1); o[2] = 0.5 * D.h * (D.K - 1); o[3] = 0.5 * D.hv * (D.K - 1); D = glt::Disc(); return true; };
    double a[4], b[4], c[4]; if (mid(0, 0, a) && mid(0.25 * R0, 0, b) && mid(0, 0.25 * R0, c)) { aimed = true; for (int i = 0; i < 2; ++i) { c0[i] = a[i]; hw[i] = 2.6 * a[2 + i]; } sl[0] = (b[0] - a[0]) / (0.25 * R0); sl[1] = (c[1] - a[1]) / (0.25 * R0); } }
  std::vector<glt::Mark> m = scratches(S, R0); std::vector<glt::Disc> d(m.size()); std::vector<char> on(m.size(), 0);
  std::vector<glc::Tracer> Ts(size_t(threads), T), Tws(size_t(threads), Tw);
  glt::each(int(m.size()), threads, [&](int i, int t) {
    glt::Mark& x = m[size_t(i)]; const double X = x.P[0], Y = x.P[1]; if (!onGlass(X, Y, x.P)) return;
    bool got = aimed && glt::disc(Tws[size_t(t)], Ts[size_t(t)], M, lam, l, x.P, c0[0] + sl[0] * X, c0[1] + sl[1] * Y, hw[0], hw[1], 60, B.W, B.H, nullptr, d[size_t(i)]);
    if (!got && d[size_t(i)].K == 0) got = glt::disc(Tws[size_t(t)], Ts[size_t(t)], M, lam, l, x.P, 0, 0, 1.2, 1.2, 60, B.W, B.H, nullptr, d[size_t(i)]);
    on[size_t(i)] = got;
  });
  for (size_t i = 0; i < m.size(); ++i) if (on[i]) { R->m.push_back(m[i]); R->d.push_back(std::move(d[i])); }
  key = k; kept = R; return R;
}

struct Result { int W = 0, H = 0, seen = 0; std::vector<float> rgb; };

inline bool render(const glc::LensData& L, const Settings& S, Result& R, std::string& err, const std::function<bool()>& aborted = nullptr) {
  const bf::Settings& B = S.w.b; if (B.W < 2 || B.H < 2) { err = "empty format"; return false; }
  const int W = B.W, H = B.H, threads = B.threads > 0 ? B.threads : int(std::max(1u, std::thread::hardware_concurrency()));
  const glc::SpectralTable& sp = glc::spectralTable(B.space, std::max(3, std::min(B.nL, glc::ML))); const glc::SpectralTable& s2 = glc::spectralTable(B.space, 16);
  R = Result(); R.W = W; R.H = H; R.rgb.assign(size_t(W) * H * 3, 0.0f); if (!(S.amount >= 0.5f)) return true;
  glc::Tracer T; glw::tracer(L, S.w, sp, T); double eAxis = 0;
  { glc::Tracer A = T; A.lightX = 0.5f * W; A.lightY = 0.5f * H; A.init(); for (int l = 0; l < A.nL; ++l) eAxis += double(A.directEnergy(l)) * A.cmf[l * 3 + 1]; }
  if (!(eAxis > 1e-12)) { err = "no light gets through this lens on axis"; return false; }
  std::vector<float> cm(size_t(s2.n) * 3);
  for (int c = 0; c < 3; ++c) { double a = 0, b = 0, f = 0; for (int l = 0; l < sp.n; ++l) a += sp.cmf[l * 3 + c]; for (int l = 0; l < s2.n; ++l) { b += s2.cmf[l * 3 + c]; f += s2.cmf[l * 3 + c] * bf::irCut(B.ircut, s2.lam[l], 1.0); }
    for (int l = 0; l < s2.n; ++l) cm[size_t(l) * 3 + c] = float(s2.cmf[l * 3 + c] * (std::fabs(f) > 1e-12 ? a / f : std::fabs(b) > 1e-12 ? a / b : 1.0) * bf::irCut(B.ircut, s2.lam[l], 1.0) * B.light[c]); }
  const double front = 1.0 / (M_PI * double(T.R0) * T.R0) / eAxis, sun = 0.5 * std::max(0.0f, B.lightSizeDeg) * M_PI / 180;
  const double tx = T.tX, ty = T.tY, tz = std::sqrt(std::max(1e-9, 1 - tx * tx - ty * ty)), dist = T.lightDist > 0 ? double(T.lightDist) : 1e7, zL = glw::frontZ(T);
  const double Sx = -dist * tx, Sy = -dist * ty, Sz = zL - dist * tz; std::atomic<bool> stop{false}; std::atomic<int> seen{0}; std::vector<std::vector<float>> loc; loc.resize(size_t(threads));
  // a cut of this width spreads its light over lambda / (pi width), with the long tail a sharp edge has; of this depth it takes 2 (1 - cos(the delay)) out
  // of the beam, evened out over the V of the cut (one single depth would tint the whole disc). A deeper cut has chipped more glass beside it
  auto lobe = [](const glt::Mark& x, const double* o, const double* d, double lamNm) { const double lu = lamNm * 1e-3, s = lu / (M_PI * x.wid), a = o[0] - d[0], b = o[1] - d[1]; const double q = 1 + (a * a + b * b) / (s * s); return 1 / (2 * M_PI * s * s * q * std::sqrt(q)); };
  auto flux = [&](const glt::Mark& x, const double* d, double w0) { return [&x, d, w0, lobe](const double* o, double lamNm) { const double f = 2 * M_PI * 0.52 * x.depth / (lamNm * 1e-3); return w0 * 2 * (1 - std::cos(f) * std::exp(-0.15 * f * f)) * lobe(x, o, d, lamNm); }; };
  auto spoiled = [](const glt::Mark& x) { return kAreaMm2 * std::max(0.4, x.depth / 0.4); };
  const auto set = markSet(L, S, sp, threads);
  glt::each(int(set->m.size()), threads, [&](int i, int t) {
    if (stop || (aborted && aborted())) { stop = true; return; }
    const glt::Mark& x = set->m[size_t(i)]; const glt::Disc& D = set->d[size_t(i)]; double d[3] = {x.P[0] - Sx, x.P[1] - Sy, x.P[2] - Sz}; glt::norm3(d); if (d[2] <= 0.02) return;
    { double u = (d[0] / d[2] - D.u0) / D.h, v = (d[1] / d[2] - D.v0) / D.hv; u = std::max(0.0, std::min(D.K - 1.0, u)); v = std::max(0.0, std::min(D.K - 1.0, v)); double o[3] = {D.u0 + u * D.h, D.v0 + v * D.hv, 1}; glt::norm3(o); if (lobe(x, o, d, 700) < 2e-2) return; }   // the light is too far from it to show
    auto& I = loc[size_t(t)]; if (I.empty()) I.assign(size_t(W) * H * 3, 0.0f); ++seen;
    glt::draw(x, D, d, flux(x, d, front * spoiled(x)), s2.lam, cm.data(), s2.n, 2 * sun, true, W, H, I);
  });
  if (stop) { err = "aborted"; return false; }
  for (const auto& I : loc) if (!I.empty()) for (size_t j = 0; j < R.rgb.size(); ++j) R.rgb[j] += I[j];
  R.seen = seen; return true;
}

}  // namespace gls
