// gl_frame.h: GPU ghosts against the converged CPU renderer, and the per-pixel source mode against lights one by one.
#include "gl_frame.h"
#include "test_lenses.h"
#include <chrono>
#include <algorithm>
using Clk = std::chrono::steady_clock;
static double ms(Clk::time_point a) { return 1000 * std::chrono::duration<double>(Clk::now() - a).count(); }
static double corr(const std::vector<float>& a, const std::vector<float>& b, double* e = nullptr) {
  double n = a.size(), x = 0, y = 0, xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < a.size(); ++i) { x += a[i]; y += b[i]; xx += double(a[i]) * a[i]; yy += double(b[i]) * b[i]; xy += double(a[i]) * b[i]; }
  if (e) *e = x / y;
  return (xy - x * y / n) / std::sqrt((xx - x * x / n) * (yy - y * y / n));
}
int main() {
  int bad = 0; std::string err, g;
  auto check = [&](const char* n, bool ok, const char* fmt, double a, double b, double c) { std::printf("%-44s %s ", n, ok ? "ok  " : "FAIL"); std::printf(fmt, a, b, c); std::printf("\n"); bad += !ok; };
  const bool gpu = glc::gpuAvailable(g);
  auto base = [](int W, int H) { glc::FrameSettings F; F.S.W = W; F.S.H = H; F.S.nL = 8; F.S.lightX = 0.72f * W; F.S.lightY = 0.68f * H; F.scatter.spikes = false; F.aperture.ringing = 0; return F; };
  // 1. GPU against the CPU renderer at 360 rays (no reduced-resolution shortcut on thin cells)
  if (gpu) {
    struct C { const char* n; int lens; double fno; int blades; };
    for (const C& c : {C{"GPU vs CPU: Helios", 0, 2, 0}, C{"GPU vs CPU: Helios f/8 hexagon", 0, 8, 6}, C{"GPU vs CPU: Takumar edit", 4, 1.4, 6}, C{"GPU vs CPU: Mir edit", 2, 2.8, 0}, C{"GPU vs CPU: Sirui 1.33x", 22, 2.8, 9}}) {
      glc::LensData L; glc::parseLens(glc::kPresetData[c.lens], L, err);
      glc::FrameSettings F = base(960, 540); F.S.fno = float(c.fno); F.S.blades = c.blades;
      glc::FrameLayers A, B; glc::FlareFrame f1, f2;
      auto t = Clk::now(); f1.render(L, F, nullptr, A, err); const double tg = ms(t);
      F.gpu = false; F.legacyCpu = true; F.rays = 360; t = Clk::now(); f2.render(L, F, nullptr, B, err); const double tc = ms(t);
      double e; const double r = corr(A.ghosts, B.ghosts, &e);
      char nm[96]; std::snprintf(nm, sizeof nm, "%s (%.0f ms, CPU %.0f s)", c.n, tg, tc / 1000);
      check(nm, std::fabs(e - 1) < 0.01 && r > 0.99, "energy %.4f  correlation %.5f", e, r, 0);
    }
  }
  // 1b. curved and worn blades on both, and the near field keeps the ghosts' light
  if (gpu) {
    glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
    glc::FrameSettings F = base(960, 540); F.S.fno = 5.6f; F.S.blades = 9; F.S.irisRotDeg = 12; F.S.bladeCurve = 0.35f; F.S.bladeWear = 0.6f;
    glc::FrameLayers A, B, C; glc::FlareFrame f;
    f.render(L, F, nullptr, A, err); F.gpu = false; F.legacyCpu = true; F.rays = 360; f.render(L, F, nullptr, B, err);
    double e; double r = corr(A.ghosts, B.ghosts, &e); check("GPU vs CPU: curved, uneven blades", std::fabs(e - 1) < 0.01 && r > 0.99, "energy %.4f  correlation %.5f", e, r, 0);
    F.gpu = true; F.legacyCpu = false; F.rays = 160; F.aperture.ringing = 1; f.render(L, F, nullptr, C, err);
    r = corr(C.ghosts, A.ghosts, &e); check("ringing keeps the light", std::fabs(e - 1) < 0.01 && r > 0.95 && r < 0.99999, "energy %.4f  correlation %.5f", e, r, 0);
    // an iris of the same area whatever its blades
    glc::Settings S = F.S; double a[3]; int k = 0;
    for (auto cw : {std::make_pair(0.0f, 0.0f), std::make_pair(0.5f, 0.0f), std::make_pair(0.3f, 1.0f)}) { S.bladeCurve = cw.first; S.bladeWear = cw.second; glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(0, 8), S); T.init(); a[k++] = glc::irisArea(T, 2000); }
    check("curved / uneven blades keep the f-number's area", std::fabs(a[1] / a[0] - 1) < 0.004 && std::fabs(a[2] / a[0] - 1) < 0.004, "ratios %.4f %.4f", a[1] / a[0], a[2] / a[0], 0);
  }
  // 1c. the CPU backend (gl_cuda.cu on CPU threads) draws the GPU's frame, the aperture's marks and ringing included
  if (gpu) {
    glc::LensData L; glc::parseLens(glc::kPresetData[tl::takumarFit()], L, err);
    glc::FrameSettings F = base(640, 480); F.S.fno = 2.8f; F.S.blades = 8; F.S.lightX = 0.8f * 640; F.S.lightY = 0.75f * 480;
    F.aperture.ringing = 1; F.aperture.dust = 1; F.aperture.scratches = 0.5f;
    glc::FrameLayers A, B, C; glc::FlareFrame f1, f2, f3;
    f1.render(L, F, nullptr, A, err); auto t = Clk::now(); F.gpu = false; f2.render(L, F, nullptr, B, err); const double tc = ms(t);
    F.gpu = true; F.aperture.dust = F.aperture.scratches = 0; f3.render(L, F, nullptr, C, err);
    double e, e2; const double r = corr(A.ghosts, B.ghosts, &e), rc = corr(C.ghosts, A.ghosts, &e2);
    char nm[96]; std::snprintf(nm, sizeof nm, "CPU backend = GPU, dust in the ghosts (CPU %.1f s)", tc / 1000);
    check(nm, std::fabs(e - 1) < 0.002 && r > 0.9999 && B.used.find("CPU") != std::string::npos, "energy %.5f  correlation %.6f", e, r, 0);
    check("the dust shows in the ghosts at 640 x 480", rc < 0.9995, "correlation with a clean aperture %.5f", rc, 0, 0);
  }
  // 1d. coatings (gl_coating.h): the same on both backends; 'uncoated' is the lens data of an uncoated patent lens; Canon FD
  //     takes most of the ghosts' light away and leaves them warm
  if (gpu) {
    glc::LensData L; glc::parseLens(glc::kPresetData[tl::canon095()], L, err);        // Canon 50 f/0.95, uncoated in its lens data
    glc::FrameSettings F = base(640, 360); F.S.fno = 1.4f; F.S.lightX = 0.75f * 640; F.S.lightY = 0.66f * 360;
    glc::FrameLayers A, B, C, D; glc::FlareFrame f1, f2, f3, f4;
    F.S.coat.preset = 2; f1.render(L, F, nullptr, A, err);
    F.gpu = false; f2.render(L, F, nullptr, B, err); F.gpu = true;
    F.S.coat.preset = 1; f3.render(L, F, nullptr, C, err);
    F.S.coat.preset = 0; f4.render(L, F, nullptr, D, err);
    double e, e2; const double r = corr(A.ghosts, B.ghosts, &e), r2 = corr(C.ghosts, D.ghosts, &e2);
    check("Canon FD coatings: CPU backend = GPU", std::fabs(e - 1) < 0.002 && r > 0.9999, "energy %.5f  correlation %.6f", e, r, 0);
    check("'uncoated' = an uncoated lens's own data", std::fabs(e2 - 1) < 1e-6 && r2 > 0.999999, "energy %.6f  correlation %.7f", e2, r2, 0);
    double s[2][3] = {{0, 0, 0}, {0, 0, 0}};
    for (size_t i = 0; i < A.ghosts.size(); ++i) { s[0][i % 3] += A.ghosts[i]; s[1][i % 3] += C.ghosts[i]; }
    const double kept = (s[0][0] + s[0][1] + s[0][2]) / (s[1][0] + s[1][1] + s[1][2]);
    // (two reflections at multicoats under 1% against bare high-index glass at ~7%: a few percent is physical)
    check("Canon FD: ghosts 1-25% of uncoated, warm (R > B)", kept > 0.01 && kept < 0.25 && s[0][0] > 1.1 * s[0][2], "light kept %.3f  R/B %.2f", kept, s[0][0] / s[0][2], 0);
  }
  // 1e. one light panned out of frame: its ghosts fade, no flash where the rims cut its direct beam (they were divided by it)
  {
    glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
    glc::FrameSettings F = base(320, 180); F.S.fno = 2.8f; F.S.lightY = 90; F.S.nL = 5; F.rays = 64;
    double prev = -1, worstUp = 0; bool past = true;
    for (int k = 0; k <= 30; ++k) {                      // from the centre to a frame and a half off the left
      F.S.lightX = float(160 - k * 0.05 * 320); glc::FrameLayers A; glc::FlareFrame f; f.render(L, F, nullptr, A, err);
      double s = 0; for (float v : A.ghosts) s += v;
      if (prev > 0) worstUp = std::max(worstUp, s / prev);
      past = past && s > 0; prev = s;
    }
    check("one light panned out: ghosts only fade, never cut off", worstUp < 1.02 && past, "largest rise x%.3f, still there 1.5 frames out: %g", worstUp, double(past), 0);
  }
  // 1f. focus distance: the same on both backends, and an anamorphic streak (the Sirui's front-cylinder pairs) is as tall
  //     as the light's own out-of-focus image -- the cylinders are flat across, so the streak is that image, spread sideways
  if (const int sirui = tl::sirui50(); gpu && !tl::skip(sirui, "1f. focus distance on the Sirui 50")) {
    glc::LensData L0; glc::parseLens(glc::kPresetData[sirui], L0, err);
    glc::LensData L = L0; L.q.clear(); L.p.clear();
    for (size_t i = 0; i < L0.q.size(); ++i) if (L0.q[i] <= 4 && L0.p[i] <= 4) { L.q.push_back(L0.q[i]); L.p.push_back(L0.p[i]); }
    const int W = 1920, H = 1080; const float halfX = 11.75f, ppm = W / (2 * halfX);
    glc::FrameSettings F = base(W, H); F.S.halfX = halfX; F.S.lightX = 0.62f * W; F.S.lightY = 0.70f * H;
    auto height = [&](const std::vector<float>& g, int col) {       // 5..95% of the light in a 5-px column band
      std::vector<double> p(H, 0.0); double tot = 0;
      for (int y = 0; y < H; ++y) for (int x = col - 2; x <= col + 2; ++x) for (int c = 0; c < 3; ++c) p[y] += g[(size_t(y) * W + x) * 3 + c];
      for (double v : p) tot += v;
      double a = 0; int y5 = -1, y95 = -1;
      for (int y = 0; y < H; ++y) { a += p[y]; if (y5 < 0 && a >= 0.05 * tot) y5 = y; if (y95 < 0 && a >= 0.95 * tot) { y95 = y; break; } }
      return double(y95 - y5);
    };
    const int col = int(F.S.lightX + 3 * ppm);
    for (float fm : {0.0f, 3000.0f, 10000.0f}) {
      F.S.focusMm = fm; F.gpu = true; F.legacyCpu = false;
      glc::FrameLayers A, B; glc::FlareFrame f1, f2;
      f1.render(L, F, nullptr, A, err); F.gpu = false; f2.render(L, F, nullptr, B, err);
      double e; const double r = corr(A.ghosts, B.ghosts, &e);
      // the light's own image at this focus, traced: the direct beam's height on the moved sensor
      glc::Settings S = F.S; glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(0, 8), S); T.init();
      std::vector<float> ys; float o[10];
      for (int j = 0; j < 120; ++j) for (int i = 0; i < 120; ++i) {
        const float u = ((i + 0.5f) / 120 * 2 - 1) * T.R0, v = ((j + 0.5f) / 120 * 2 - 1) * T.R0;
        if (T.traceRay(-1, -1, T.nL / 2, u, v, T.tX, T.tY, 1, o) && o[2] > 0) ys.push_back(o[1]);
      }
      std::sort(ys.begin(), ys.end());
      const double own = (ys[size_t(0.95 * (ys.size() - 1))] - ys[size_t(0.05 * (ys.size() - 1))]) * ppm, hs = height(A.ghosts, col);
      char nm[96]; std::snprintf(nm, sizeof nm, "focus %.0f m: CPU = GPU", fm / 1000);
      check(nm, std::fabs(e - 1) < 0.005 && r > 0.999, "energy %.4f  correlation %.5f", e, r, 0);
      std::snprintf(nm, sizeof nm, "focus %.0f m: streak as tall as the light's blur", fm / 1000);
      check(nm, fm == 0 ? hs <= 3 : std::fabs(hs / own - 1) < 0.2, "streak %.0f px, the light's own image %.1f px", hs, own, 0);
    }
  }
  // 1g. the patent anamorphics (dev/make_presets_cpp.py): every preset parses, the ones with cylinders are the
  //     anamorphics (the panel's 3 m focus default), and the 57-surface Cooke zoom (MS 64) is the same on both backends
  {
    int nAna = 0, nBad = 0, cooke = -1;
    for (int i = 0; i < glc::kPresetCount; ++i) {
      glc::LensData P; if (!glc::parseLens(glc::kPresetData[i], P, err)) { ++nBad; continue; }
      const std::string m = glc::kLensMenu[i];
      const bool named = m.find("anamorphic") != std::string::npos || m.find("Panavision") != std::string::npos || m.find(" 2x") != std::string::npos;
      nAna += glc::isAnamorphic(P); nBad += glc::isAnamorphic(P) != named;
      if (m.find("US9239449) @ 40mm") != std::string::npos) cooke = i;
    }
    check("presets parse; cylinders = anamorphic in the name", nBad == 0, "%.0f presets, %.0f anamorphic, %.0f wrong", double(glc::kPresetCount), double(nAna), double(nBad));
    if (gpu && !tl::skip(cooke, "1g. the 57-surface Cooke zoom on both backends")) {
      glc::LensData L; glc::parseLens(glc::kPresetData[cooke], L, err);
      glc::FrameSettings F = base(640, 536); F.S.halfX = 10.65f; F.S.fno = 3.1f; F.S.focusMm = 3000.0f;
      glc::FrameLayers A, B; glc::FlareFrame f1, f2;
      f1.render(L, F, nullptr, A, err); F.gpu = false; f2.render(L, F, nullptr, B, err);
      double e; const double r = corr(A.ghosts, B.ghosts, &e);
      char nm[96]; std::snprintf(nm, sizeof nm, "Cooke zoom, %d surfaces: CPU backend = GPU", L.N);
      check(nm, L.N > 48 && std::fabs(e - 1) < 0.002 && r > 0.9999, "energy %.5f  correlation %.6f", e, r, 0);
    }
  }
  // 1h. the Cooke zoom at 40 mm (dev/anamorphic_audit.py, 2026-12-08): (a) each meridian focuses on its own -- at the
  //     patent's own focus position, 1965 mm, the planes dev/focus_model_check.py checked against the patent's refocused
  //     lens; (b) a ghost through a 1.2 mm sliver of the 114 mm front element (S15 > S8), which the probe grid found on one
  //     probe and drew 8% short with its tips cut off, against the reference renderer; (c) past the Blink node's 96 paths.
  if (const int cooke = tl::cooke40(); !tl::skip(cooke, "1h. the Cooke zoom at 40 mm (focus per meridian, the sliver ghost, past 96 paths)")) {
    glc::LensData L0; glc::parseLens(glc::kPresetData[cooke], L0, err);
    {
      glc::Settings S; S.W = 646; S.H = 540; S.halfX = 10.65f; S.focusMm = 1965.0f; S.nL = 8;
      glc::Tracer T; glc::fillCommon(T, L0, glc::spectralTable(S.space, S.nL), S);
      glc::LensData Ls; glc::parseLens(glc::kPresetData[0], Ls, err);
      glc::Tracer Ts; S.focusMm = 3000.0f; glc::fillCommon(Ts, Ls, glc::spectralTable(S.space, S.nL), S);
      check("anamorphic focus: a plane per meridian", std::fabs(T.sensorDz / 0.8322f - 1) < 0.01 && std::fabs(T.sensorDzX / 0.2177f - 1) < 0.01 && Ts.sensorDz == Ts.sensorDzX && Ts.sensorDz > 0,
            "y %.4f  x %.4f mm (1965 mm); spherical %.4f", T.sensorDz, T.sensorDzX, Ts.sensorDz);
    }
    glc::FrameSettings F = base(646, 540); F.S.halfX = 10.65f; F.S.fno = 2; F.S.focusMm = 3000; F.S.lightX = 0.1667f * 646; F.S.lightY = 0.8333f * 540;
    {
      glc::LensData L = L0; L.q = {8}; L.p = {15}; L.share = {1.0};
      glc::FrameLayers A, B, C; glc::FlareFrame f1, f2, f3;
      f1.render(L, F, nullptr, A, err);
      F.gpu = false; f2.render(L, F, nullptr, C, err);
      F.legacyCpu = true; F.rays = 360; f3.render(L, F, nullptr, B, err);
      F.gpu = true; F.legacyCpu = false; F.rays = 160;
      double e; const double r = corr(A.ghosts, B.ghosts, &e), e2 = [&] { double x; corr(C.ghosts, B.ghosts, &x); return x; }();
      check("a sliver of a wide front element: = reference", std::fabs(e - 1) < 0.01 && std::fabs(e2 - 1) < 0.01 && r > 0.99, "energy %.4f (CPU backend %.4f)  correlation %.5f", e, e2, r);
    }
    if (gpu) {
      double en[3]; const int cut[3] = {48, 96, int(L0.q.size())};
      for (int i = 0; i < 3; ++i) { F.S.maxGhosts = cut[i]; glc::FrameLayers A; glc::FlareFrame f; f.render(L0, F, nullptr, A, err); en[i] = 0; for (float v : A.ghosts) en[i] += v; }
      char nm[96]; std::snprintf(nm, sizeof nm, "paths: 48 < 96 < all %d", int(L0.q.size()));
      check(nm, L0.q.size() > 1000 && en[0] < en[1] && en[1] < en[2], "light %.4g  %.4g  %.4g", en[0], en[1], en[2]);
    }
  }
  // 1i. a light at a distance (Settings::lightDistMm, 2026-12-15): (a) very far = at infinity; (b) focused at its distance
  //     it is as sharp as a light at infinity with the lens at infinity, per meridian, on the Sirui and the Cooke zoom (real
  //     rays, where Newton's equation left the Cooke's light 10% defocused); (c) the same on both backends; (d) with a size,
  //     an anamorphic's streak is as tall as the light's own image through the vertical focal length (the disc is an
  //     ellipse on the sensor, round desqueezed), not through one focal length both ways
  {
    const int cooke = tl::cooke40(), sirui = tl::sirui50();
    auto spread = [&](const glc::LensData& L, glc::Settings S, double& sx, double& sy) {   // the direct beam's rms, px
      glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(0, 8), S); T.init();
      double w = 0, mx = 0, my = 0, xx = 0, yy = 0; float o[10];
      for (int j = 0; j < 80; ++j) for (int i = 0; i < 80; ++i) {
        const float u = T.pbox[0] + (T.pbox[2] - T.pbox[0]) * (i + 0.5f) / 80, v = T.pbox[1] + (T.pbox[3] - T.pbox[1]) * (j + 0.5f) / 80;
        if (!T.traceRay(-1, -1, T.nL / 2, u, v, T.tX, T.tY, 1, o) || !(o[2] > 0)) continue;
        const double px = T.toPxX(o[0]), py = T.toPxY(o[1]);
        w += o[2]; mx += o[2] * px; my += o[2] * py; xx += o[2] * px * px; yy += o[2] * py * py;
      }
      mx /= w; my /= w; sx = std::sqrt(std::max(0.0, xx / w - mx * mx)); sy = std::sqrt(std::max(0.0, yy / w - my * my));
    };
    for (int lens : {sirui, cooke}) {
      if (tl::skip(lens, "1i. a light at 3 m, focused there (Sirui 50 / Cooke zoom)")) continue;
      glc::LensData L; glc::parseLens(glc::kPresetData[lens], L, err);
      glc::Settings S; S.W = 1280; S.H = 536; S.halfX = lens == sirui ? 11.75f : 10.65f; S.nL = 8; S.lightX = 0.62f * S.W; S.lightY = 0.8333f * S.H;
      double x0, y0, x1, y1, x2, y2, x3, y3;
      spread(L, S, x0, y0);                                            // at infinity, focused there
      S.lightDistMm = 3000; S.focusMm = 3000; spread(L, S, x1, y1);    // at 3 m, focused there
      S.focusMm = 0; spread(L, S, x2, y2);                             // at 3 m, focused at infinity
      S.lightDistMm = 0; S.focusMm = 3000; spread(L, S, x3, y3);       // (the old way: at infinity, Newton's focus at 3 m)
      char nm[96]; std::snprintf(nm, sizeof nm, "a light at 3 m, focused there: sharp (%s)", lens == sirui ? "Sirui" : "Cooke zoom");
      check(nm, x1 < 1.1 * x0 + 0.3 && y1 < 1.1 * y0 + 0.3 && std::max(x2, y2) > 2 * std::max(x0, y0), "rms %.2f px (a light at infinity %.2f; at 3 m with the lens at infinity %.1f)", std::max(x1, y1), std::max(x0, y0), std::max(x2, y2));
    }
    if (!tl::skip(sirui, "1i. a light at a distance, on the Sirui 50")) {
    glc::LensData L0; glc::parseLens(glc::kPresetData[sirui], L0, err);
    const int W = 1280, H = 720; const float halfX = 11.75f, ppm = W / (2 * halfX);
    glc::FrameSettings F = base(W, H); F.S.halfX = halfX; F.S.lightX = 0.62f * W; F.S.lightY = 0.70f * H;
    {
      glc::FrameLayers A, B; glc::FlareFrame f1, f2;
      f1.render(L0, F, nullptr, A, err); F.S.lightDistMm = 1e7f; f2.render(L0, F, nullptr, B, err);
      double e; const double r = corr(A.ghosts, B.ghosts, &e);
      check("a light 10 km away = at infinity", std::fabs(e - 1) < 0.002 && r > 0.999, "energy %.4f  correlation %.5f", e, r, 0);
    }
    F.S.lightDistMm = 3000; F.S.focusMm = 3000;
    if (gpu) {
      glc::FrameLayers A, B; glc::FlareFrame f1, f2;
      F.gpu = true; f1.render(L0, F, nullptr, A, err); F.gpu = false; f2.render(L0, F, nullptr, B, err); F.gpu = true;
      double e; const double r = corr(A.ghosts, B.ghosts, &e);
      check("a light at 3 m: CPU backend = GPU", std::fabs(e - 1) < 0.005 && r > 0.999, "energy %.4f  correlation %.5f", e, r, 0);
    }
    {
      glc::LensData L = L0; L.q.clear(); L.p.clear();                 // the front-cylinder pairs: the streak
      for (size_t i = 0; i < L0.q.size(); ++i) if (L0.q[i] <= 4 && L0.p[i] <= 4) { L.q.push_back(L0.q[i]); L.p.push_back(L0.p[i]); }
      F.S.lightSizeDeg = 0.4f;
      glc::FrameLayers A; glc::FlareFrame f; f.render(L, F, nullptr, A, err);
      const int col = int(F.S.lightX + 3 * ppm);
      std::vector<double> p(H, 0.0); double tot = 0;
      for (int y = 0; y < H; ++y) for (int x = col - 2; x <= col + 2; ++x) for (int c = 0; c < 3; ++c) p[y] += A.ghosts[(size_t(y) * W + x) * 3 + c];
      for (double v : p) tot += v;
      double a = 0; int y5 = -1, y95 = -1;
      for (int y = 0; y < H; ++y) { a += p[y]; if (y5 < 0 && a >= 0.05 * tot) y5 = y; if (y95 < 0 && a >= 0.95 * tot) { y95 = y; break; } }
      glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(0, 8), F.S); T.init(); double fx, fy, sx, sy;
      glc::meridianFocals(T, fx, fy); glc::lightScale(T, sx, sy);
      const double own = 2 * 0.8054 * std::tan(0.2 * M_PI / 180) * sy * ppm;   // a disc's 5..95% height
      check("a 0.4 deg light at 3 m: streak = its height", std::fabs((y95 - y5) / own - 1) < 0.2, "streak %.0f px, the light %.1f px (scale %.1f mm)", double(y95 - y5), own, sy);
      // (e) the light's image scale (lightScale, the disc's): each meridian's focal length at infinity; at 3 m within a few
      //     percent of it (s / (s - f) larger, less where the entrance pupil lies deep: the light's direction is from the front
      //     glass) and the same squeeze, so the disc stays round desqueezed
      glc::FrameSettings G = F; G.S.lightDistMm = 1e7f; G.S.focusMm = 0;
      glc::Tracer Ti; glc::fillCommon(Ti, L, glc::spectralTable(0, 8), G.S); Ti.init(); double ix, iy;
      const bool ok = glc::lightScale(Ti, ix, iy);
      check("the light's image scale: f at infinity, round at 3 m", ok && std::fabs(ix / std::fabs(fx) - 1) < 0.01 && std::fabs(iy / std::fabs(fy) - 1) < 0.01 &&
            std::fabs((sy / sx) / (iy / ix) - 1) < 0.02 && std::fabs(sy / iy - 1) < 0.05,
            "at 10 km x %.4f y %.4f of f;  at 3 m squeeze %.4f of 10 km's", ix / std::fabs(fx), iy / std::fabs(fy), (sy / sx) / (iy / ix));
    }
    }
  }
  // 2. per pixel: one bright pixel equals one light at its centre
  glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
  const int W = 640, H = 360;
  {
    glc::FrameSettings F = base(W, H); F.scatter.spikes = F.scatter.dots = F.scatter.veil = true; F.split = true;
    F.S.fno = 8; F.S.blades = 7;                  // stopped down: no rims in the way (wide open, one light gets its own cat's-eye pupil)
    // (at the frame's centre: one light's brightness is fixed on axis, a source pixel is the image where it is, vignetted)
    F.S.lightX = 320.5f; F.S.lightY = 180.5f; F.energy = 500; F.threshold = 1;
    glc::FrameLayers A, B; glc::FlareFrame f1, f2;
    f1.render(L, F, nullptr, A, err);
    std::vector<float> img(size_t(W) * H * 3, 0.0f); for (int c = 0; c < 3; ++c) img[(180u * W + 320) * 3 + c] = 500;
    F.mode = 1; f2.render(L, F, &img, B, err);
    double e; check("one pixel = one light: ghosts", corr(A.ghosts, B.ghosts, &e) > 0.9999 && std::fabs(e - 1) < 1e-3, "energy %.5f", e, 0, 0);
    const std::vector<float>*a[3] = {&A.spikes, &A.dots, &A.veil}, *b[3] = {&B.spikes, &B.dots, &B.veil}; const char* nm[3] = {"one pixel = one light: spikes", "one pixel = one light: dots", "one pixel = one light: veil"};
    for (int i = 0; i < 3; ++i) { double r = corr(*a[i], *b[i], &e); check(nm[i], r > 0.99999 && std::fabs(e - 1) < 1e-3, "energy %.5f  correlation %.6f", e, r, 0); }
  }
  // 3. clustering keeps the energy, and 64 sources stand in for 1024
  {
    std::vector<float> img(size_t(W) * H * 3, 0.0f);
    double tot = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
      float v = 0; if (std::hypot(x - 430.0, y - 250.0) < 14) v = 60; if (std::hypot(x - 150.0, y - 90.0) < 5) v = 30; if (y == 300 && x > 100 && x < 500) v = 8;
      for (int c = 0; c < 3; ++c) { img[(size_t(y) * W + x) * 3 + c] = v; tot += v; }
    }
    double kept = 0; for (auto& l : glc::clusterSources(img, W, H, 1.0f, 64)) kept += l.rgb[0] + l.rgb[1] + l.rgb[2];
    check("clusters keep the energy", std::fabs(kept / tot - 1) < 1e-5, "kept %.6f", kept / tot, 0, 0);
    if (gpu) {
      glc::FrameSettings F = base(W, H); F.mode = 1; F.threshold = 1; F.S.nL = 5;
      glc::FrameLayers A, B, C; glc::FlareFrame f;
      F.maxSources = 1024; f.render(L, F, &img, A, err);
      F.maxSources = 64; f.render(L, F, &img, B, err);
      F.maxSources = 16; f.render(L, F, &img, C, err);
      double e1, e2; const double r1 = corr(B.ghosts, A.ghosts, &e1), r2 = corr(C.ghosts, A.ghosts, &e2);
      check("64 sources vs 1024", r1 > 0.98 && std::fabs(e1 - 1) < 0.02, "energy %.4f  correlation %.4f", e1, r1, 0);
      check("16 sources vs 1024 (the fastest preview)", r2 > 0.9, "energy %.4f  correlation %.4f", e2, r2, 0);
    }
  }
  // 3b. the anchor grid against every pixel as its own light: the error falls as the anchors get denser
  {
    const int w = 480, h = 270;
    std::vector<float> img(size_t(w) * h * 3, 0.0f);
    for (int k = 0; k < 40; ++k) { const int x = 30 + (k * 97) % 420, y = 40 + (k * 53) % 190; for (int c = 0; c < 3; ++c) img[(size_t(y) * w + x) * 3 + c] = 20.0f + k % 7 * 10 - c * 3; }
    for (int x = 150; x < 330; ++x) for (int c = 0; c < 3; ++c) img[(size_t(200) * w + x) * 3 + c] = 6.0f + c;
    glc::FrameSettings F = base(w, h); F.mode = 1; F.threshold = 1; F.S.nL = 5; F.rays = 100; F.S.fno = 4; F.S.blades = 8;
    glc::LensData Lt; glc::parseLens(glc::kPresetData[tl::takumarFit()], Lt, err);
    glc::FrameLayers R, A1, A2; glc::FlareFrame f;
    F.reference = true; f.render(Lt, F, &img, R, err); F.reference = false;
    double prev = 1e9;
    for (int n : {4, 8, 16}) {
      F.anchors = n; F.hotShare = 0; f.render(Lt, F, &img, A1, err);
      double e, l1 = 0, s = 0; const double r = corr(A1.ghosts, R.ghosts, &e);
      for (size_t i = 0; i < R.ghosts.size(); ++i) { l1 += std::fabs(A1.ghosts[i] - R.ghosts[i]); s += R.ghosts[i]; }
      char nm[64]; std::snprintf(nm, sizeof nm, "anchors %d across vs every pixel (Takumar)", n);
      check(nm, std::fabs(e - 1) < 0.05 && l1 / s < std::min(prev, 0.2), "light %.4f  rel L1 %.4f  correlation %.4f", e, l1 / s, r);
      prev = l1 / s;
    }
    F.anchors = 8; F.hotShare = 0.5f; f.render(Lt, F, &img, A2, err);
    double e, l1 = 0, s = 0; corr(A2.ghosts, R.ghosts, &e);
    for (size_t i = 0; i < R.ghosts.size(); ++i) { l1 += std::fabs(A2.ghosts[i] - R.ghosts[i]); s += R.ghosts[i]; }
    check("anchors 8 + the brightest half as lights", std::fabs(e - 1) < 0.03 && l1 / s < 0.1, "light %.4f  rel L1 %.4f", e, l1 / s, 0);
  }
  // 4. the light's position is solved smoothly: no jumps as it moves (0.25 px steps)
  {
    glc::FrameSettings F = base(W, H);
    glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(0, 8), F.S);
    double worst = 0, px = 0, py = 0, dx = 0;
    for (int i = 0; i < 400; ++i) {
      glc::Tracer A = T; A.lightX = 100 + 0.25f * i; A.lightY = 220; A.init();
      const double step = A.tX - px;
      if (i > 1) worst = std::max(worst, std::fabs(step - dx) / std::fabs(dx));
      dx = step; px = A.tX; py = A.tY;
    }
    check("light direction is smooth in the position", worst < 0.2, "largest step change %.3f of a step", worst, 0, 0);
  }
  std::printf("%s\n", bad ? "FAILURES" : "frame OK");
  return bad;
}
