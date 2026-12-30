// The bokeh scratches (gl_scratches.h) and the matte box walls' rainbow tool marks (gl_walls.h, Settings::marks), one engine (gl_glints.h).
//  1. A disc belongs to the glass, not to the light: every lit pixel, for any light, lies inside the discs' own fixed outlines.
//  2. The colours move: the same disc shows another pattern when the light does.
//  3. The same picture on 1 and on 8 threads, and again after another setting; another seed is another picture.
//  4. More amount only adds light; deeper is brighter; full cluster covers less of the frame than none.
//  5. The discs are the iris's shape (round, pentagon, hexagon); stopping down makes them smaller.
//  6. Irregularity 0 is one wipe of equal scratches, 1 every direction and size; size makes the cuts' pattern finer; the parts of a long
//     scratch melt together (no hard disc edges inside it).
//  7. Walls (well into the picture): the dots and the streaks repeat and hold the smooth glow's light; at 0 nothing changes.
#include "gl_frame.h"
#include "bf_core.h"
#include "gl_loops.h"
#include "gl_scratches.h"
#include "test_lenses.h"
#include <cstdarg>
#include <cstdio>
static int bad = 0;
static void check(const char* what, bool ok, const char* fmt, ...) {
  char b[300]; va_list a; va_start(a, fmt); std::vsnprintf(b, sizeof b, fmt, a); va_end(a);
  std::printf("%-66s %s  %s\n", what, ok ? "ok  " : "FAIL", b); bad += !ok;
}
static double sum(const std::vector<float>& v) { double s = 0; for (float x : v) s += x; return s; }
static double diff(const std::vector<float>& a, const std::vector<float>& b) { double d = 0, m = 1e-30; for (size_t i = 0; i < a.size(); ++i) { d = std::max(d, std::fabs(double(a[i]) - b[i])); m = std::max(m, std::fabs(double(a[i]))); } return a.size() == b.size() ? d / m : 1e9; }
int main(int argc, char** argv) {        // [0 or 1]: one of the two lenses, so that both can run at once
  std::string err; const int W = 480, H = 270;
  const int lenses[2] = {tl::helios(), tl::canon095()};
  for (int q = 0; q < 2; ++q) { if (argc > 1 && std::atoi(argv[1]) != q) continue; const int lens = lenses[q];
    glc::LensData L; if (!glc::parseLens(glc::kPresetData[lens], L, err)) { std::printf("FAIL %s\n", err.c_str()); return 1; }
    std::printf("-- %s\n", L.name.c_str());
    gls::Settings S; bf::Settings& B = S.w.b; B.W = W; B.H = H; B.halfX = 18; B.nL = 8; B.blades = 6; B.fno = 5.6f; B.ircut = 0; S.amount = 40; S.cluster = 0; S.seed = 2;
    auto go = [&](double x, double y) { B.lightX = float(x * W); B.lightY = float(y * H); gls::Result R; if (!gls::render(L, S, R, err)) { std::printf("FAIL %s\n", err.c_str()); std::exit(1); } return R.rgb; };
    const auto a = go(0.4, 0.6), a2 = go(0.55, 0.45); const auto& sp = glc::spectralTable(B.space, B.nL); const auto set = gls::markSet(L, S, sp, 8);
    std::vector<char> in(size_t(W) * H, 0);                                    // the discs' own outlines, 2 px wider
    for (size_t m = 0; m < set->d.size(); ++m) for (int j = 0; j + 1 < set->d[m].K; ++j) for (int i = 0; i + 1 < set->d[m].K; ++i) { const auto& D = set->d[m]; const float edge = -0.5f * set->m[m].soft;      // (a long scratch's parts have a soft edge)
     
      float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f; bool on = false; for (int q : {0, 1, D.K, D.K + 1}) { const size_t p = size_t(j) * D.K + i + q; if (D.in[p] < -1e8f) continue; on = on || D.in[p] >= edge; x0 = std::min(x0, D.X[p]); x1 = std::max(x1, D.X[p]); y0 = std::min(y0, D.Y[p]); y1 = std::max(y1, D.Y[p]); }
      if (on) for (int y = std::max(0, int(y0) - 2); y <= std::min(H - 1, int(y1) + 2); ++y) for (int x = std::max(0, int(x0) - 2); x <= std::min(W - 1, int(x1) + 2); ++x) in[size_t(y) * W + x] = 1;
    }
    double out = 0, all = 0; for (const auto* im : {&a, &a2}) for (size_t i = 0; i < in.size(); ++i) { const double v = std::fabs((*im)[i * 3 + 1]); all += v; if (!in[i]) out += v; }
    check("light only inside the discs' fixed outlines, wherever the light is", set->d.size() > 5 && all > 0 && out <= 1e-6 * all, "%d discs, outside %.1e of it", int(set->d.size()), out / std::max(all, 1e-30));
    check("the pattern moves with the light", diff(a, a2) > 0.05, "max diff %.2f", diff(a, a2));
    B.threads = 1; const auto b1 = go(0.4, 0.6); B.threads = 8; S.seed = 3; const auto o = go(0.4, 0.6); S.seed = 2; const auto b8 = go(0.4, 0.6); B.threads = 0;
    check("the same on 1 and 8 threads, and after another seed", diff(a, b1) < 1e-5 && diff(a, b8) < 1e-5 && diff(a, o) > 0.05, "%.1e, %.1e; another seed %.2f", diff(a, b1), diff(a, b8), diff(a, o));
    double low = 0; S.amount = 80; const auto m = go(0.4, 0.6); S.amount = 40; for (size_t i = 0; i < a.size(); ++i) if (i % 3 == 1) low = std::min(low, double(m[i]) - a[i]);
    check("more amount only adds", sum(m) > sum(a) && low > -1e-3 * *std::max_element(a.begin(), a.end()), "light x %.2f, lowest %.1e", sum(m) / sum(a), low);
    double s[4]; for (int i = 0; i < 4; ++i) { S.depth = float(0.05 + 0.3 * i); s[i] = sum(go(0.4, 0.6)); } S.depth = 0.5f;
    check("deeper is brighter", s[0] < s[1] && s[1] < s[2] && s[2] < s[3], "%.3g %.3g %.3g %.3g", s[0], s[1], s[2], s[3]);
    S.irregular = 0; double cx[2]; for (int c = 0; c < 2; ++c) {        // (no long scratches: their parts lie close together at any cluster)
      S.cluster = float(c); const auto st = gls::markSet(L, S, sp, 8); double n = 0, q = 0; for (size_t i = 0; i < st->m.size(); ++i) for (size_t j = 0; j < i; ++j) { const double d = std::hypot(st->m[i].P[0] - st->m[j].P[0], st->m[i].P[1] - st->m[j].P[1]); q += d < 3.0; ++n; } cx[c] = q / std::max(1.0, n); } S.cluster = 0;
    S.irregular = 0.5f; S.cluster = 0; check("cluster gathers the marks", cx[1] > 2 * cx[0], "pairs within 3 mm: %.0f%% -> %.0f%%", 100 * cx[0], 100 * cx[1]);
    double ar[2]; for (int i = 0; i < 2; ++i) { B.fno = i ? 11.0f : 5.6f; const auto st = gls::markSet(L, S, sp, 8); ar[i] = 0; for (const auto& D : st->d) for (float v : D.in) ar[i] += v > 0 ? D.h * D.hv : 0; ar[i] /= std::max<size_t>(1, st->d.size()); }
    check("f/11 discs are smaller than f/5.6 ones", ar[1] < 0.5 * ar[0], "area x %.2f (the iris: 0.26)", ar[1] / ar[0]);
    double sh[3]; const int bl[3] = {0, 5, 6}; for (int i = 0; i < 3; ++i) { B.fno = 8; B.blades = bl[i]; const auto st = gls::markSet(L, S, sp, 8); size_t m = 0; for (size_t k = 0; k < st->m.size(); ++k) if (std::hypot(st->m[k].P[0], st->m[k].P[1]) < std::hypot(st->m[m].P[0], st->m[m].P[1])) m = k;
      const auto& D = st->d[m]; double n = 0, x = 0, y = 0, r = 0; for (int p = 0; p < D.K * D.K; ++p) if (D.in[size_t(p)] >= 0) { ++n; x += p % D.K; y += p / D.K; } x /= n; y /= n; for (int p = 0; p < D.K * D.K; ++p) if (D.in[size_t(p)] >= 0) r = std::max(r, std::hypot((p % D.K - x) * D.h, (p / D.K - y) * D.hv)); sh[i] = n * D.h * D.hv / (M_PI * r * r); } B.blades = 6;
    check("a disc is the iris's shape: round, 5 blades, 6 blades", sh[0] > 0.93 && std::fabs(sh[1] - 0.757) < 0.05 && std::fabs(sh[2] - 0.827) < 0.05, "fills %.3f, %.3f, %.3f of its circle (circle 1, pentagon 0.757, hexagon 0.827)", sh[0], sh[1], sh[2]);
    B.fno = 5.6f; S.amount = 400; double tw[2], sz[2], reach[2]; int lone[2];        // the recipe itself: the spread of the directions and sizes, the longest scratches
    for (int i = 0; i < 2; ++i) { S.irregular = float(i); const auto v = gls::scratches(S, 20); double c = 0, s2 = 0, q = 0, q2 = 0; int n = 0; lone[i] = 0; for (const auto& x : v) { c += std::cos(2 * x.th); s2 += std::sin(2 * x.th); lone[i] += x.soft > 0; if (x.len > 0) { ++n; q += std::log(x.len); q2 += std::log(x.len) * std::log(x.len); } }
      tw[i] = std::hypot(c, s2) / v.size(); sz[i] = std::sqrt(std::max(0.0, q2 / n - q * q / n / n)); } S.irregular = 0.5f;
    check("irregularity spreads direction and size, adds long scratches", tw[0] > 0.999 && tw[1] < 0.5 && sz[1] > sz[0] + 0.3 && lone[0] == 0 && lone[1] > 0, "lined up %.2f -> %.2f, sizes +-%.2f -> %.2f, long parts %d -> %d", tw[0], tw[1], sz[0], sz[1], lone[0], lone[1]);
    for (int i = 0; i < 2; ++i) { S.size = i ? 3.0f : 1.0f; double r = 0, n = 0; for (const auto& x : gls::scratches(S, 20)) for (int g = 0; g < x.m; ++g) { r += std::hypot(x.x[g], x.y[g]); ++n; } reach[i] = r / n; } S.size = 1; S.amount = 40;
    check("size x 3 spreads the cuts x 3 (rainbows x 3 finer)", std::fabs(reach[1] / reach[0] - 3) < 0.05, "x %.2f", reach[1] / reach[0]);
    glw::Settings Q; Q.b = B; Q.b.fno = 4; Q.shape = {glw::kMatteBox, 120, 0.7f, 80, glw::kSatin, 8}; Q.raysM = 3;   // walls well into the picture Q.b.lightX = 0.25f * W; Q.b.lightY = 0.6f * H;
    auto wall = [&](float k) { Q.marks = k; glw::Result R; if (!glw::render(L, Q, R, err)) { std::printf("FAIL %s\n", err.c_str()); std::exit(1); } return R.rgb; };
    const auto w0 = wall(0), w1 = wall(1), w2 = wall(1), wh = wall(0.5f); double half = 0, pk = 1e-30; for (size_t i = 0; i < w0.size(); ++i) { half = std::max(half, std::fabs(double(wh[i]) - 0.5 * (double(w0[i]) + w1[i]))); pk = std::max(pk, std::fabs(double(w1[i]))); }
    check("walls: the marks repeat, 0.5 is half way", diff(w1, w2) < 1e-5 && half < 1e-4 * pk, "%.1e, %.1e", diff(w1, w2), half / pk);
    check("walls: the dots hold the smooth glow's light", std::fabs(sum(w1) / sum(w0) - 1) < 0.25, "x %.2f", sum(w1) / std::max(1e-30, sum(w0)));
    Q.marks = 0; auto ruled = [&](float k, int seed) { Q.streaks = k; Q.markSeed = seed; glw::Result R; if (!glw::render(L, Q, R, err)) { std::printf("FAIL %s\n", err.c_str()); std::exit(1); } return R.rgb; };
    const auto r0 = ruled(0, 1), r1 = ruled(1, 0), r2 = ruled(1, 0), r3 = ruled(1, 1); double most = 0; for (float v : r1) most = std::max(most, double(v));
    check("walls: streaks 0 is the plain glow (the threads' sums rounded)", diff(r0, w0) < 1e-6, "%.1e", diff(r0, w0));
    double lit = 0, moved = 0; for (size_t i = 1; i < r1.size(); i += 3) if (r1[i] > 1e-5 * most) { ++lit; moved += std::fabs(double(r1[i]) - r3[i]) > 0.1 * r1[i]; } moved /= std::max(1.0, lit);      // (pixel by pixel: the walls' mirror spot is far brighter than the rest)
    check("walls: the streaks repeat; another seed differs", diff(r1, r2) < 1e-5 && moved > 0.1, "%.1e; %.0f%% of the lit pixels change by a tenth or more", diff(r1, r2), 100 * moved);
    check("walls: the streaks hold the smooth glow's light", std::fabs(sum(r1) / sum(w0) - 1) < 0.3, "x %.2f", sum(r1) / std::max(1e-30, sum(w0)));
  }
  std::printf(bad ? "%d FAILED\n" : "all ok\n", bad); return bad != 0;
}
