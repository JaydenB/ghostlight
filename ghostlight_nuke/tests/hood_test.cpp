// The hood / matte box (src/gl_hood.h, and its twin in the generated trace): BodyFlare's, applied to the direct beam and every ghost.
//  1. it never vignettes the frame: for a light anywhere on the frame's edge (41 points a side, corners included, on
//     spherical, wide-angle, zoom and anamorphic lenses), no point of the front disc the ghosts launch from is shadowed --
//     the opening's margin over the whole disc is >= 0 -- and full renders at edge lights equal those without a hood
//     (to the renderer's own run-to-run noise: its pixels are summed by atomic adds, in no fixed order);
//  2. outside the frame it cuts the ghosts, more the deeper it is: 3 degrees beside the frame a 120 mm matte box leaves
//     less than a 60 mm one, which leaves less than a 60 mm round hood (cut for the corners), and every depth cuts more;
//  3. the backends agree with a hood on (GPU / CPU backend / the older CPU renderer: margins on the mesh vs clipped rays);
//  4. the starburst (its own lens, no launch disc) is untouched; the pixel diffraction and veil dim with the direct beam;
//  5. hood 'none' ignores the depth and clearance;
//  6. the generated trace cuts exactly the rays src/gl_hood.h's hoodPasses cuts, so a CPU pass that uses the header
//     (a body flare) shadows the same beam as the ghosts.
#include "gl_frame.h"
#include "test_lenses.h"
#include <chrono>
#include <random>
using Clk = std::chrono::steady_clock;

static double corr(const std::vector<float>& a, const std::vector<float>& b, double* e = nullptr) {
  double n = a.size(), x = 0, y = 0, xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < a.size(); ++i) { x += a[i]; y += b[i]; xx += double(a[i]) * a[i]; yy += double(b[i]) * b[i]; xy += double(a[i]) * b[i]; }
  if (e) *e = x / y;
  return (xy - x * y / n) / std::sqrt((xx - x * x / n) * (yy - y * y / n));
}
static double sum(const std::vector<float>& v) { double s = 0; for (float x : v) s += x; return s; }
static double maxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0; for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, double(std::fabs(a[i] - b[i]))); return a.size() == b.size() ? m : 1e30;
}
static void pool(int n, const std::function<void(int)>& f) {
  std::atomic<int> next{0}; std::vector<std::thread> t;
  auto w = [&]() { for (int i; (i = next++) < n;) f(i); };
  for (unsigned k = 1; k < std::max(2u, std::thread::hardware_concurrency()); ++k) t.emplace_back(w);
  w(); for (auto& x : t) x.join();
}

int main() {
  int bad = 0; std::string err, g;
  auto check = [&](const std::string& n, bool ok, const char* fmt, double a, double b, double c) { std::printf("%-58s %s ", n.c_str(), ok ? "ok  " : "FAIL"); std::printf(fmt, a, b, c); std::printf("\n"); bad += !ok; };
  const bool gpu = glc::gpuAvailable(g);
  std::printf("GPU: %s\n", gpu ? g.c_str() : "none (the GPU checks are skipped)");

  // ---- 1a. the opening clears the whole front disc for every light on the frame's edge (41 a side)
  struct Lens { int i; float halfX, focusMm; };
  for (const Lens& c : {Lens{tl::helios(), 18, 0}, Lens{tl::mir(), 18, 0}, Lens{tl::takumar(), 18, 0}, Lens{tl::nikkor24(), 18, 0},
                        Lens{tl::vivitar28(), 18, 0}, Lens{tl::vivitarZoom28(), 18, 0}, Lens{tl::sirui35(), 11.75f, 3000},
                        Lens{tl::panavisionC(), 12.45f, 3000}, Lens{tl::cooke40(), 12.45f, 3000}, Lens{tl::zeiss50(), 12.45f, 3000}}) {
    if (tl::skip(c.i, "1a. one of the lenses")) continue;
    glc::LensData L; glc::parseLens(glc::kPresetData[c.i], L, err);
    const glc::SpectralTable& sp = glc::spectralTable(0, 16);
    glc::Settings S; S.W = 1920; S.H = 1080; S.halfX = c.halfX; S.focusMm = c.focusMm; S.nL = sp.n;
    const auto t0 = Clk::now();
    glc::Tracer R, B; S.hood = 1; S.hoodDepth = 250; glc::fillCommon(R, L, sp, S);
    S.hood = 2; glc::fillCommon(B, L, sp, S);
    const double fit = std::chrono::duration<double>(Clk::now() - t0).count();
    const int n = 40, N = 4 * (n + 1);
    std::vector<std::array<double, 3>> worst(N);
    std::vector<std::array<double, 2>> sl(N);
    pool(N, [&](int q) {
      const int e = q / (n + 1); const float a = float(q % (n + 1)) / n;
      glc::Tracer A = B; A.lightX = e < 2 ? e * 1920.0f : a * 1920; A.lightY = e < 2 ? a * 1080 : (e - 2) * 1080.0f; A.init();
      const double tz = std::sqrt(1.0 - double(A.tX) * A.tX - double(A.tY) * A.tY), sx = std::fabs(A.tX) / tz, sy = std::fabs(A.tY) / tz, R0 = A.sSA[0];
      // the opening's margin over the whole disc (mm): the disc's far rim against the opening, across, up, and round
      worst[q] = {B.hoodX - (R0 + B.hoodL * sx), B.hoodY - (R0 + B.hoodL * sy), R.hoodX - (R0 + R.hoodL * std::hypot(sx, sy))};
      sl[q] = {sx, sy};
    });
    // a light whose aim failed (a spike 3-4x its neighbours: the Newton solve lost, a bug of its own) is left out, and counted
    double m[3] = {1e9, 1e9, 1e9}; int lost = 0;
    for (int q = 0; q < N; ++q) {
      const int e = q / (n + 1), i = q % (n + 1); double nb = 0;
      for (int j : {i - 1, i + 1}) if (j >= 0 && j <= n) nb = std::max(nb, std::hypot(sl[e * (n + 1) + j][0], sl[e * (n + 1) + j][1]));
      if (std::hypot(sl[q][0], sl[q][1]) > 1.25 * nb) { ++lost; continue; }
      for (int k = 0; k < 3; ++k) m[k] = std::min(m[k], worst[q][k]);
    }
    char nm[160]; std::snprintf(nm, sizeof nm, "frame edge never shadowed (250 mm): %.36s", glc::kLensMenu[c.i]);
    check(nm, m[0] >= 0 && m[1] >= 0 && m[2] >= 0, "least margin box x %.4f y %.4f round %.4f mm", m[0], m[1], m[2]);
    if (lost) std::printf("      (%d of %d edge lights left out: their aim failed)\n", lost, N);
    std::printf("      hood fit %.2f s; round r %.1f mm, matte box %.1f x %.1f mm (front element r %.1f)\n", fit, R.hoodX, B.hoodX, B.hoodY, B.sSA[0]);
  }

  auto base = [](int W, int H) { glc::FrameSettings F; F.S.W = W; F.S.H = H; F.S.nL = 8; F.S.fno = 2.8f; F.scatter.spikes = false; F.aperture.ringing = 0; return F; };
  auto render = [&](const glc::LensData& L, const glc::FrameSettings& F, glc::FrameLayers& O) { glc::FlareFrame f; if (!f.render(L, F, nullptr, O, err)) std::printf("render failed: %s\n", err.c_str()); };

  // ---- 1b. full renders at edge lights equal those without a hood (deepest box and hood), on each backend
  for (int lens : {tl::helios(), tl::vivitar28(), tl::sirui35()}) {
    if (tl::skip(lens, "1b. one of the lenses (Vivitar 28 / Sirui 35)")) continue;
    glc::LensData L; glc::parseLens(glc::kPresetData[lens], L, err);
    const int W = 640, H = 360;
    double worstE = 0, worstPx = 0, noise = 0; int n = 0;
    for (bool dev : {true, false}) {
      if (dev && !gpu) continue;
      for (auto xy : {std::array<float, 2>{float(W), 180}, {0, 0}, {float(W), float(H)}, {320, float(H)}, {0, 250}}) {
        glc::FrameSettings F = base(W, H); F.gpu = dev; F.S.lightX = xy[0]; F.S.lightY = xy[1];
        if (lens == tl::sirui35()) { F.S.halfX = 11.75f; F.S.focusMm = 3000; }
        F.scatter.dots = F.scatter.veil = true; F.scatter.dotGain = 1; F.scatter.veilGain = 0.03f;
        glc::FrameLayers A, A2; render(L, F, A); render(L, F, A2);
        double peak = 0; for (float v : A.ghosts) peak = std::max(peak, double(v));
        noise = std::max(noise, maxDiff(A.ghosts, A2.ghosts) / peak);
        for (int h : {1, 2}) {
          glc::FrameSettings G = F; G.S.hood = h; G.S.hoodDepth = 250;
          glc::FrameLayers B; render(L, G, B);
          worstE = std::max(worstE, std::max(std::fabs(sum(B.ghosts) / sum(A.ghosts) - 1), std::fabs((sum(B.dots) + sum(B.veil)) / (sum(A.dots) + sum(A.veil)) - 1)));
          worstPx = std::max(worstPx, maxDiff(A.ghosts, B.ghosts) / peak);
          ++n;
        }
      }
    }
    char nm[160]; std::snprintf(nm, sizeof nm, "edge lights render as without a hood (%d): %.26s", n, glc::kLensMenu[lens]);
    check(nm, worstE < 1e-6 && worstPx < std::max(4 * noise, 2e-6), "light %.1e, pixel %.1e of the peak (a re-render: %.1e)", worstE, worstPx, noise);
  }

  // ---- 2. 3 degrees beside the frame, the matte box cuts more the deeper it is
  {
    glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
    const int W = 960, H = 540; const double halfX = 18, px = W / (2 * halfX), efl = std::fabs(L.efl);
    const float out = float(W + (std::tan(std::atan(halfX / efl) + 3 * M_PI / 180) * efl - halfX) * px);
    auto ghosts = [&](int hood, float depth) {
      glc::FrameSettings F = base(W, H); F.gpu = gpu; F.S.lightX = out; F.S.lightY = 0.5f * H; F.S.hood = hood; F.S.hoodDepth = depth;
      glc::FrameLayers O; render(L, F, O); return sum(O.ghosts);
    };
    const double none = ghosts(0, 100), r60 = ghosts(1, 60), b60 = ghosts(2, 60), b120 = ghosts(2, 120);
    check("3 deg beside: none > round 60 > matte box 60 > matte box 120", none > r60 && r60 > b60 && b60 > b120,
          "ghost light kept: round 60 mm %.3f, box 60 mm %.3f, box 120 mm %.3f", r60 / none, b60 / none, b120 / none);
    double prev = none; bool down = true; std::string kept;
    for (float d : {20.0f, 40.0f, 80.0f, 160.0f, 250.0f}) { const double v = ghosts(2, d); down = down && v < prev; prev = v; char b[32]; std::snprintf(b, sizeof b, " %.0f:%.3f", d, v / none); kept += b; }
    check("3 deg beside: every deeper matte box keeps less (" + kept.substr(1) + ")", down, "", 0, 0, 0);
  }

  // ---- 3. the backends agree with a hood cutting through the ghosts (6 deg beside the frame)
  if (gpu) {
    glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
    const int W = 960, H = 540; const double halfX = 18, px = W / (2 * halfX), efl = std::fabs(L.efl);
    const float out = float(W + (std::tan(std::atan(halfX / efl) + 6 * M_PI / 180) * efl - halfX) * px);
    for (int hood : {1, 2}) {
      glc::FrameSettings F = base(W, H); F.S.lightX = out; F.S.lightY = 0.62f * H; F.S.hood = hood; F.S.hoodDepth = 60;
      glc::FrameLayers A, B, C, N0; render(L, F, A);
      F.gpu = false; render(L, F, B);
      F.legacyCpu = true; F.rays = 360; render(L, F, C);           // (independent: rays clipped one by one)
      glc::FrameSettings F0 = base(W, H); F0.S.lightX = out; F0.S.lightY = 0.62f * H; render(L, F0, N0);
      double e1, e2; const double r1 = corr(A.ghosts, B.ghosts, &e1), r2 = corr(A.ghosts, C.ghosts, &e2);
      const double cut = sum(A.ghosts) / sum(N0.ghosts);
      const std::string h = hood == 1 ? "round hood 60 mm" : "matte box 60 mm";
      check("6 deg beside, " + h + ": CPU backend = GPU", std::fabs(e1 - 1) < 0.002 && r1 > 0.9999, "energy %.5f  correlation %.6f", e1, r1, 0);
      check("6 deg beside, " + h + ": older CPU renderer = GPU", std::fabs(e2 - 1) < 0.01 && r2 > 0.99, "energy %.4f  correlation %.5f", e2, r2, 0);
      check("6 deg beside, " + h + ": it cuts the ghosts", cut < 0.98, "ghost light kept %.3f", cut, 0, 0);
    }
  }

  // ---- 4. the starburst is untouched; pixel diffraction and veil dim as the direct beam does
  {
    glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
    const int W = 640, H = 360; const double halfX = 18, px = W / (2 * halfX), efl = std::fabs(L.efl);
    const float out = float(W + (std::tan(std::atan(halfX / efl) + 3 * M_PI / 180) * efl - halfX) * px);
    glc::FrameSettings F = base(W, H); F.gpu = gpu; F.S.lightX = out; F.S.lightY = 0.5f * H; F.ghosts = false; F.split = true;
    F.scatter.spikes = F.scatter.dots = F.scatter.veil = true; F.scatter.dotGain = 1; F.scatter.veilGain = 0.03f;
    // the direct beam's share through the box, as the trace sees it; a depth that cuts it partly
    const glc::SpectralTable& sp = glc::spectralTable(0, 8);
    auto direct = [&](int hood, float depth) {
      glc::Settings S = F.S; S.hood = hood; S.hoodDepth = depth; glc::Tracer T; glc::fillCommon(T, L, sp, S); T.init();
      double e = 0; for (int l = 0; l < T.nL; ++l) e += double(T.directEnergy(l)) * T.cmf[l * 3 + 1]; return e;
    };
    const double e0 = direct(0, 100);
    float depth = 0; double kept = 1;
    for (float d : {30.0f, 40.0f, 50.0f, 60.0f, 80.0f}) { kept = direct(2, d) / e0; if (kept > 0.1 && kept < 0.9) { depth = d; break; } }
    glc::FrameLayers A, B; render(L, F, A);
    F.S.hood = 2; F.S.hoodDepth = depth; render(L, F, B);
    const double dk = sum(B.dots) / sum(A.dots), vk = sum(B.veil) / sum(A.veil);
    char nm[160]; std::snprintf(nm, sizeof nm, "matte box %.0f mm, 3 deg beside: the starburst is untouched", depth);
    check(nm, depth > 0 && maxDiff(A.spikes, B.spikes) == 0.0 && sum(A.spikes) > 0, "starburst light %.4g both", sum(A.spikes), 0, 0);
    check("... the pixel diffraction and veil dim with the direct beam", depth > 0 && std::fabs(dk / kept - 1) < 1e-4 && std::fabs(vk / kept - 1) < 1e-4, "direct beam kept %.4f, dots %.4f, veil %.4f", kept, dk, vk);
  }

  // ---- 5. hood 'none' ignores its depth and clearance: what the kernels read (the packed tracer) is the same bytes, and
  //      the frame the same frame (to the renderer's own run-to-run noise: its pixels are summed by atomic adds)
  {
    glc::LensData L; glc::parseLens(glc::kPresetData[0], L, err);
    glc::FrameSettings F = base(640, 360); F.gpu = gpu; F.S.lightX = 720; F.S.lightY = 200; F.scatter.dots = true;
    glc::FrameSettings G = F; G.S.hoodDepth = 37; G.S.hoodClearDeg = 4;
    const glc::SpectralTable& sp = glc::spectralTable(F.S.space, F.S.nL);
    glc::Tracer TA, TB; glc::fillCommon(TA, L, sp, F.S); glc::fillCommon(TB, L, sp, G.S); TA.init(); TB.init();
    int bytes = 0;
    for (size_t i = 0; i < glc::packBytes(); ++i) bytes += reinterpret_cast<const unsigned char*>(&TA)[i] != reinterpret_cast<const unsigned char*>(&TB)[i];
    glc::FrameLayers A, A2, B; render(L, F, A); render(L, F, A2); render(L, G, B);
    double peak = 0; for (float v : A.ghosts) peak = std::max(peak, double(v));
    const double noise = std::max(maxDiff(A.ghosts, A2.ghosts), maxDiff(A.dots, A2.dots)) / peak, d = std::max(maxDiff(A.ghosts, B.ghosts), maxDiff(A.dots, B.dots)) / peak;
    check("hood none: depth and clearance change nothing", bytes == 0 && d <= std::max(4 * noise, 1e-6), "%.0f bytes of the kernels' parameters differ; frame %.1e of the peak (a re-render: %.1e)", double(bytes), d, noise);
  }
  // ---- 6. the trace's hood test (generated: gen/gl_trace.inc) = gl_hood.h's, ray by ray
  {
    struct Case { int lens; float halfX, focusMm; };
    long n = 0, cut = 0, differ = 0, differFar = 0;
    for (const Case& c : {Case{tl::helios(), 18, 0}, Case{tl::nikkor24(), 18, 0}, Case{tl::zeiss50(), 12.45f, 3000}})
      if (!tl::skip(c.lens, "6. one of the lenses (Nikkor-N 24 / Zeiss 50)"))
      for (int type : {1, 2})
        for (float depth : {30.0f, 60.0f, 120.0f, 250.0f}) {
          glc::LensData L; glc::parseLens(glc::kPresetData[c.lens], L, err);
          const glc::SpectralTable& sp = glc::spectralTable(0, 8);
          glc::Settings S; S.W = 1920; S.H = 1080; S.halfX = c.halfX; S.focusMm = c.focusMm; S.nL = sp.n;
          S.hood = type; S.hoodDepth = depth; S.hoodClearDeg = depth == 120.0f ? 2.0f : 0.0f;
          glc::Tracer T; glc::fillCommon(T, L, sp, S); T.init();
          glc::Tracer O = T; O.hoodType = 0;
          const glc::Hood h = glc::hoodOf(T);
          std::mt19937 rng(unsigned(7 + 1000 * c.lens + 100 * type + int(depth)));
          std::uniform_real_distribution<float> U(-1.0f, 1.0f);
          for (int i = 0; i < 20000; ++i) {
            float u, v;
            do { u = U(rng); v = U(rng); } while (u * u + v * v > 1.0f);
            u *= T.R0; v *= T.R0;
            const float tx = 0.4f * U(rng), ty = 0.3f * U(rng);         // up to 26 deg off the axis: in and out of frame
            float a[32], b[32];
            if (O.traceRay(-1, -1, sp.n / 2, u, v, tx, ty, 1, b) != 1) continue;   // stopped by the lens itself
            const bool pass = glc::hoodPasses(h, u, v, tx, ty), traced = T.traceRay(-1, -1, sp.n / 2, u, v, tx, ty, 1, a) == 1;
            ++n; cut += !pass;
            if (pass != traced) { ++differ; differFar += std::fabs(glc::hoodMargin(h, u, v, tx, ty)) > 1e-4f; }
          }
        }
    check("the trace's hood cuts the rays gl_hood.h cuts", differ == 0, "%.0f rays through the lens, %.0f shadowed; %.0f differ", double(n), double(cut), double(differ));
    if (differFar) std::printf("      %ld of them more than 1e-4 mm from the opening's edge\n", differFar);
  }
  std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
  return bad;
}
