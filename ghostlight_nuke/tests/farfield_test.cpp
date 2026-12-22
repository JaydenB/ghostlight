// The starburst (gl_starburst.h: |FFT|^2 of an ideal lens's pupil, its blur per band, with measured tails).
//  1. A perfect lens (glow and fringe 0) against the exact Fraunhofer pattern of the blade polygon, computed independently
//     as a sum over its edges, pixel-averaged and summed over the same wavelengths: the near part (the FFT table) and the
//     tails past its reach. Several f-stops, blade counts and the size factor.
//  2. Wide open the core is solid and round: brightest at the centre, falling every way, no blade star and no split, over
//     the glow, fringe and wide-open f-stop.
//  3. Stopped down the rays come in: even blades give as many rays, odd blades twice as many.
//  4. The time to build it (once per settings) and to lay it into a kernel.
//  5. It is the same whatever the lens: the frame's starburst through different lens prescriptions.
//  6. A drawn crack and strokes wide open, amount by amount: past the table their streaks fade the same whether or not one
//     of them is sharp enough to be found as a ray (they flickered on and off along the slider, up to 2K).
#include "gl_frame.h"
#include "test_lenses.h"
#include <chrono>
#include <cstdio>
static double sincx(double x) { return std::fabs(x) < 1e-9 ? 1.0 : std::sin(M_PI * x) / (M_PI * x); }
// |F(q)|^2 of a polygon (q in cycles / mm)
static double polyF2(const std::vector<std::array<double, 2>>& V, double qx, double qy) {
  double re = 0, im = 0;
  for (size_t k = 0; k < V.size(); ++k) {
    const auto &a = V[k], &b = V[(k + 1) % V.size()];
    const double Lx = b[0] - a[0], Ly = b[1] - a[1], amp = (qx * Ly - qy * Lx) * sincx(qx * Lx + qy * Ly), ph = -M_PI * (qx * (a[0] + b[0]) + qy * (a[1] + b[1]));
    re += amp * std::cos(ph); im += amp * std::sin(ph);
  }
  const double q2 = qx * qx + qy * qy;
  return (re * re + im * im) / (4 * M_PI * M_PI * q2 * q2);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Built { glc::Starburst SB; glc::StarTailRGB T; glc::Kernel K; glc::Tracer Tr; glc::StarSettings St; double msBuild = 0, msKernel = 0; };
static bool build(double fno, int blades, double rot, double size, double open, double glow, double fringe, int hw, int n, double ppmm, Built& o) {
  glc::Settings S; S.fno = float(fno); S.blades = blades; S.irisRotDeg = float(rot); S.W = 1920; S.H = 1080; S.halfX = 18;
  glc::StarSettings& St = o.St; St.fnoOpen = float(open); St.glow = float(glow); St.fringe = float(fringe);
  o.Tr = glc::sbIris(S, St);
  const double t0 = now();
  auto none = [](const std::vector<glc::cf>&, int, int, std::vector<float>&) { return false; };
  if (!glc::buildStarburst(S, St, n, 1.0 / ppmm, size, 8, none, o.SB, nullptr)) return false;
  o.msBuild = 1000 * (now() - t0);
  const glc::SpectralTable& sp = glc::spectralTable(0, 16);
  static glc::ScatterGeom G; G = glc::ScatterGeom(); G.nL = sp.n; G.lam = sp.lam; G.cmf = sp.cmf; G.ppmm = ppmm; G.efl = 50; G.eDir.assign(sp.n, 1.0);
  const double t1 = now();
  glc::starTails(o.SB, G, size, o.T);
  o.K = glc::Kernel(); o.K.init(hw, hw);
  glc::starKernel(o.K, o.SB, o.T, G, size, 8, true);
  o.msKernel = 1000 * (now() - t1);
  return true;
}

int main() {
  int bad = 0;
  const glc::SpectralTable& sp = glc::spectralTable(0, 16);
  double wsum = 0; for (int l = 0; l < sp.n; ++l) wsum += sp.cmf[l * 3 + 1];
  std::printf("-- 1. a perfect lens against the exact pattern of the blade polygon (green channel)\n");
  struct C { double fno; int blades; double rot, size; };
  for (const C& c : {C{11, 7, 10, 1}, C{16, 6, 0, 1}, C{8, 9, 25, 1}, C{11, 8, 5, 1}, C{11, 7, 10, 2.5}, C{4, 6, 0, 1}, C{5.6, 7, 10, 1}}) {
    const int hw = 200; const double ppmm = 1920 / 36.0;
    Built B;
    if (!build(c.fno, c.blades, c.rot, c.size, 2.0, 0, 0, hw, 1024, ppmm, B)) { std::printf("build failed\n"); ++bad; continue; }
    const glc::Tracer& T = B.Tr;
    // the reference: the iris polygon (tips at the rotation) in the entrance pupil, the sensor's y flipped (the kernel is y up)
    std::vector<std::array<double, 2>> V;
    for (int k = 0; k < c.blades; ++k) { const double a = T.irisRot + 2 * M_PI * k / c.blades; V.push_back({T.irisSemi * std::cos(a), T.irisSemi * std::sin(a)}); }
    double area = 0; for (size_t k = 0; k < V.size(); ++k) area += 0.5 * (V[k][0] * V[(k + 1) % V.size()][1] - V[k][1] * V[(k + 1) % V.size()][0]);
    area = std::fabs(area);
    const double px = 1 / ppmm, f = 2.0 * T.fnoOpen * c.size;           // (the ideal lens: pupil radius 1 wide open)
    const double R0 = B.T.reachPx;
    // the reference's pixel average: a ray is about lambda f / (the iris's width) across -- under a pixel stopped wide, so the
    // samples per pixel grow until a ray has a couple across it (3 x 3 on a 0.1 px ray misses it by ~25%)
    const double rayPx = 550e-6 * f * ppmm / (2 * T.irisSemi);
    const int ss = std::max(3, std::min(16, int(std::ceil(1.6 / rayPx))));
    // near: 6 px .. the hand-over; far: past it to the kernel's edge (rows in parallel, summed after)
    struct Acc { double na = 0, nb = 0, fa = 0, fb = 0, n = 0, mx = 0, my = 0, xx = 0, yy = 0, xy = 0; };
    std::vector<Acc> rows(B.K.h);
    glc::parallelFor(B.K.h, 8, [&](int y) {
      Acc& o = rows[y];
      for (int x = 0; x < B.K.w; x += 1) {
        const double dx = x - B.K.cx, dy = y - B.K.cy, r = std::hypot(dx, dy);
        if (r < 6 || r > hw - 2) continue;
        const bool near = r < R0;
        if (!near && ((x + y) & 1)) continue;          // (the far ring: every other pixel is plenty)
        double ref = 0;
        for (int l = 0; l < sp.n; ++l) {
          const double lf = sp.lam[l] * 1e-6 * f; double acc = 0;
          for (int b = 0; b < ss; ++b) for (int a = 0; a < ss; ++a) {
            const double X = (dx + (a + 0.5) / ss - 0.5) * px, Y = (dy + (b + 0.5) / ss - 0.5) * px; acc += polyF2(V, X / lf, -Y / lf);
          }
          ref += acc / (ss * ss) * px * px / (area * lf * lf) * sp.cmf[l * 3 + 1];
        }
        ref /= wsum;
        const double got = B.K.a[(size_t(y) * B.K.w + x) * 3 + 1];
        if (near) {
          o.na += ref; o.nb += got;
          const double A_ = std::log(std::max(ref, 1e-13)), B_ = std::log(std::max(got, 1e-13)); ++o.n; o.mx += A_; o.my += B_; o.xx += A_ * A_; o.yy += B_ * B_; o.xy += A_ * B_;
        } else { o.fa += ref; o.fb += got; }
      }
    });
    double na = 0, nb = 0, fa = 0, fb = 0, n = 0, mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (const Acc& o : rows) { na += o.na; nb += o.nb; fa += o.fa; fb += o.fb; n += o.n; mx += o.mx; my += o.my; xx += o.xx; yy += o.yy; xy += o.xy; }
    const double cor = (xy - mx * my / n) / std::sqrt((xx - mx * mx / n) * (yy - my * my / n));
    const bool farOk = fa <= 0 || std::fabs(fb / fa - 1) < 0.30;
    const bool ok = std::fabs(nb / na - 1) < 0.05 && cor > 0.95 && farOk;
    bad += !ok;
    std::printf("f/%-4g %2d blades rot %2.0f size %.1f  %s near (6..%3.0f px) light %.4f log corr %.4f | tails (to %d px) light %.3f | build %.0f ms, kernel %.0f ms (ref %dx%d / px)\n",
                c.fno, c.blades, c.rot, c.size, ok ? "ok  " : "FAIL", R0, nb / na, cor, hw, fa > 0 ? fb / fa : 0.0, B.msBuild, B.msKernel, ss, ss);
  }

  std::printf("-- 2. wide open: a solid core (brightest at the centre, falling every way), round\n");
  struct W { double open, glow, fringe; int blades; };
  for (const W& w : {W{2, 0.5, 0.5, 6}, W{2, 0, 0, 6}, W{1.4, 1, 1, 7}, W{0.95, 2, 2, 9}, W{2.8, 0.25, 1.5, 5}, W{1.2, 1.5, 0, 8}, W{4, 0.5, 0.5, 6}}) {
    Built B;
    const int hw = 120; const double ppmm = 4096 / 36.0;         // (a 4K back: the cores resolved)
    if (!build(0, w.blades, 10, 1, w.open, w.glow, w.fringe, hw, 1024, ppmm, B)) { std::printf("build failed\n"); ++bad; continue; }
    const glc::Kernel& K = B.K;
    auto at = [&](double x, double y) {                // bilinear, green
      const int i = int(std::floor(x)), j = int(std::floor(y)); const double u = x - i, v = y - j;
      auto g = [&](int p, int q) { return double(K.a[(size_t(q) * K.w + p) * 3 + 1]); };
      return (1 - v) * ((1 - u) * g(i, j) + u * g(i + 1, j)) + v * ((1 - u) * g(i, j + 1) + u * g(i + 1, j + 1));
    };
    const double c0 = at(K.cx, K.cy);
    // falling outward along 72 directions to where it is down to 5% (a ring brighter than the centre would rise); the 5%
    // contour no further out of round than 25%
    bool falls = true; double rMin = 1e9, rMax = 0;
    for (int d = 0; d < 72; ++d) {
      const double a = 2 * M_PI * d / 72, ca = std::cos(a), sa = std::sin(a);
      double prev = c0, r = 0;
      for (r = 0.25; r < hw - 2; r += 0.25) {
        const double v = at(K.cx + r * ca, K.cy + r * sa);
        if (v > prev * 1.02 + 1e-12) { falls = false; break; }
        prev = std::min(prev, v);
        if (v < 0.05 * c0) break;
      }
      rMin = std::min(rMin, r); rMax = std::max(rMax, r);
    }
    const double round = (rMax - rMin) / std::max(1e-9, 0.5 * (rMax + rMin));
    const bool ok = falls && (round < 0.25 || rMax < 3);
    bad += !ok;
    std::printf("wide open f/%-4.3g glow %.2f fringe %.2f %d blades  %s  falls from the centre every way: %s, 5%% contour %.2f..%.2f px (%.0f%% out of round)  build %.0f ms\n",
                w.open, w.glow, w.fringe, w.blades, ok ? "ok  " : "FAIL", falls ? "yes" : "NO", rMin, rMax, 100 * round, B.msBuild);
  }

  std::printf("-- 3. stopped down: the rays (even blades: as many, odd: twice as many)\n");
  for (int N : {5, 6, 7, 8, 9}) {
    Built B;
    if (!build(16, N, 0, 1, 2.0, 0.5, 0.5, 40, 1024, 1920 / 36.0, B)) { std::printf("build failed\n"); ++bad; continue; }
    double amax = 0; for (auto& R : B.T.rays) amax = std::max(amax, R.a[1] * R.s[1]);
    int strong = 0; for (auto& R : B.T.rays) strong += R.a[1] * R.s[1] > 0.2 * amax;
    const int want = N % 2 ? 2 * N : N;
    const bool ok = strong == want;
    bad += !ok;
    std::printf("f/16 %d blades  %s  %d rays (want %d)\n", N, ok ? "ok  " : "FAIL", strong, want);
  }

  std::printf("-- 4. speed (CPU FFT; the GPU does the transforms when it is there)\n");
  for (int n : {512, 1024, 2048}) {
    Built B;
    build(8, 6, 0, 1, 2.0, 0.5, 0.5, 200, n, 1920 / 36.0, B);
    std::printf("n %4d  build %5.0f ms  tails + kernel (401 x 401) %4.0f ms\n", n, B.msBuild, B.msKernel);
  }
  std::printf("-- 5. the same whatever the lens: the frame's starburst through different prescriptions (CPU)\n");
  {
    std::vector<float> ref; std::string err;
    for (int lens : {tl::helios(), tl::takumarFit(), tl::canon095(), tl::nikkor50(), tl::sirui35()}) {
      if (tl::skip(lens, "5. one of the prescriptions (Nikkor 50 / Sirui 35)")) continue;
      glc::LensData L; glc::parseLens(glc::kPresetData[lens], L, err);
      glc::FrameSettings F; glc::Settings& S = F.S; S.W = 640; S.H = 360; S.halfX = 18; S.fno = 5.6f; S.blades = 7; S.irisRotDeg = 10; S.nL = 8;
      S.lightX = 300; S.lightY = 200;
      F.energy = 1e5f; F.sourceGain = 1; F.ghosts = false; F.gpu = false; F.scatter.spikes = true; F.scatter.dots = false; F.scatter.veil = false;
      F.star.marks.dust = 0.5f; F.star.strokes = 0.3f;
      glc::FlareFrame ff; glc::FrameLayers O;
      if (!ff.render(L, F, nullptr, O, err)) { std::printf("render failed: %s\n", err.c_str()); ++bad; continue; }
      if (ref.empty()) { ref = O.spikes; std::printf("%-34.34s  (the reference)\n", L.name.c_str()); continue; }
      double d = 0, m = 0; for (size_t i = 0; i < ref.size(); ++i) { d = std::max(d, double(std::fabs(O.spikes[i] - ref[i]))); m = std::max(m, double(std::fabs(ref[i]))); }
      const bool ok = O.spikes.size() == ref.size() && d <= 1e-6 * m;
      bad += !ok;
      std::printf("%-34.34s  %s  largest difference %.1e of the peak\n", L.name.c_str(), ok ? "ok  " : "FAIL", d / std::max(1e-30, m));
    }
  }
  std::printf("-- 6. a drawn crack's and strokes' streaks well past the table: the strongest over the ring's middle level (faded: ~1)\n");
  for (int W : {480, 1920}) for (int kind = 0; kind < 2; ++kind) for (double v : {0.05, 0.3, 0.7}) {
    glc::Settings S; S.fno = 2; S.blades = 6; S.W = W; S.H = W * 9 / 16; S.halfX = 18;
    glc::StarSettings St; (kind ? St.strokes : St.crack) = float(v); St.glow = St.fringe = 0;
    const double ppmm = W / 36.0; glc::Starburst SB;
    auto none = [](const std::vector<glc::cf>&, int, int, std::vector<float>&) { return false; };
    if (!glc::buildStarburst(S, St, 2048, 1.0 / ppmm, 1, 8, none, SB, nullptr)) { std::printf("build failed\n"); ++bad; continue; }
    glc::ScatterGeom G; G.nL = sp.n; G.lam = sp.lam; G.cmf = sp.cmf; G.ppmm = ppmm; G.efl = 50; G.eDir.assign(sp.n, 1.0);
    glc::StarTailRGB T; glc::starTails(SB, G, 1, T);
    const int r = int(std::max(30.0, 4 * T.reachPx)); glc::Kernel K; K.init(r + 3, r + 3); glc::starKernel(K, SB, T, G, 1, 8, true);
    std::vector<double> a;
    for (int i = 0; i < 2880; ++i) { const double t = 2 * M_PI * i / 2880; a.push_back(K.a[(size_t(K.cy + r * std::sin(t) + 0.5) * K.w + size_t(K.cx + r * std::cos(t) + 0.5)) * 3 + 1]); }
    std::sort(a.begin(), a.end()); double top = 0; for (int i = 0; i < 30; ++i) top += a[a.size() - 1 - i] / 30; top /= a[a.size() / 2];
    const bool ok = top < 1.5; bad += !ok;
    std::printf("%4d wide  %s %.2f  %s  %.2f at %d px, %zu rays found\n", W, kind ? "strokes" : "crack  ", v, ok ? "ok  " : "FAIL", top, r, SB.b[0].rays.size());
  }
  std::printf(bad ? "%d FAILED\n" : "ALL OK\n", bad);
  return bad;
}
