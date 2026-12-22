// The glass marks (gl_marks.h): steady, seam-free, the same at any frame size, and the physics they are built on.
#include <cstdio>
#include "gl_marks.h"
using V = std::vector<float>;
static int bad = 0;
static void say(const char* n, bool ok, const char* f, double a, double b = 0, double c = 0) { char s[200]; std::snprintf(s, sizeof s, f, a, b, c); std::printf("%-46s %s  %s\n", n, ok ? "ok  " : "FAIL", s); bad += !ok; }
static double sum(const V& a) { double s = 0; for (float v : a) s += v; return s; }
static V run(const glg::Settings& S) { V o; glg::render(S, o); return o; }
static double diff(const V& a, const V& b) { double d = 0; for (size_t i = 0; i < a.size(); ++i) d += std::fabs(double(a[i]) - b[i]); return d / std::max(1e-12, sum(a)); }
int main() {
  glg::Settings S; S.g.W = 960; S.g.H = 540; S.g.fno = 2; S.g.blades = 6; S.g.space = 1; S.g.lightX = 610.3f; S.g.lightY = 352.7f; S.star.fnoOpen = 2;
  const int W = S.g.W, H = S.g.H; const V a = run(S);
  { glg::Settings T = S; T.threads = 3; say("the same picture on any number of threads", diff(a, run(T)) < 1e-5, "%.1e of the light", diff(a, run(T))); }
  { bool fin = true; for (float v : a) fin = fin && std::isfinite(v); say("finite, and lit", fin && sum(a) > 0, "%.3g of the light focused", sum(a) / 3e5); }
  { // a smooth pan: the change of the change from one small step to the next stays small (a flicker or a pop would not)
    double worst = 0, step = 0; V p0, p1; for (int i = 0; i < 40; ++i) { glg::Settings T = S; T.g.lightX = 300 + 0.1f * i; V p = run(T); if (i > 1) { double d = 0, e = 0; for (size_t k = 0; k < p.size(); ++k) { d += std::fabs(double(p[k]) - 2.0 * p1[k] + p0[k]); e += std::fabs(double(p[k]) - p1[k]); } worst = std::max(worst, d / sum(p)); step = std::max(step, e / sum(p)); } p0 = std::move(p1); p1 = std::move(p); }
    say("a 0.1 px a frame pan: no flicker", worst < 0.35 * step && step < 0.1, "a step changes %.4f of the light, unevenly by %.4f", step, worst); }
  { // half the size, the same picture
    glg::Settings T = S; T.g.W *= 2; T.g.H *= 2; T.g.lightX *= 2; T.g.lightY *= 2; const V b = run(T); V c(a.size()); for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) { double s = 0; for (int j = 0; j < 4; ++j) s += b[((size_t(2 * y + (j >> 1))) * W * 2 + 2 * x + (j & 1)) * 3 + k]; c[(size_t(y) * W + x) * 3 + k] = float(s); }
    say("twice the frame size: the same light", std::fabs(sum(c) / sum(a) - 1) < 0.01, "%.4f x the light", sum(c) / sum(a)); }
  { // one straight mark: a line at right angles to it through the light, inside its own disc, which stays put as the light moves
    glg::Settings T = S; T.curve = 0; T.count = 1; double in = 1, gap = 0; int n = 0;
    double x0 = 1e9, x1 = -1e9; for (int i = 0; i < 80; ++i) { T.g.lightX = 480 + 6.0f * (i - 40); T.g.lightY = 270; T.seed = 3; const V b = run(T); double m = 0, cx = 0; for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const double v = b[(size_t(y) * W + x) * 3 + 1]; m += v; cx += v * x; } if (m > 1e-6) { cx /= m; x0 = std::min(x0, cx); x1 = std::max(x1, cx); ++n; } }
    say("one mark's streak stays in its disc as the light moves", n == 0 || x1 - x0 < 1.15 * 0.01 * T.length * W, "its middle moves %.0f px while the light moves %.0f (seen at %.0f positions)", n ? x1 - x0 : 0, 6.0 * n, n); }
  { double l[3]; int i = 0; for (float f : {2.0f, 4.0f, 8.0f}) { glg::Settings T = S; T.g.fno = f; const V b = run(T); int n = 0; for (int k = 0; k < W * H; ++k) n += b[size_t(k) * 3 + 1] > 1e-4; l[i++] = n; }
    say("stopping down shortens the streaks", l[1] < 0.75 * l[0] && l[2] < 0.75 * l[1], "lit pixels %.0f, %.0f, %.0f at f/2, 4, 8", l[0], l[1], l[2]); }
  { glg::Settings T = S; T.at = {{S.g.lightX - 9, S.g.lightY, 0.5}, {S.g.lightX + 9, S.g.lightY, 0.5}}; const V b = run(T); T.at.clear(); T.g.lightX = S.g.lightX - 9; V c = run(T); T.g.lightX = S.g.lightX + 9; const V d = run(T); for (size_t k = 0; k < c.size(); ++k) c[k] = 0.5f * (c[k] + d[k]);
    say("motion blur is the average along the path", diff(c, b) < 1e-4, "%.1e of the light apart", diff(c, b)); }
  { double off = 0; for (float x : {-900.0f, -400.0f, 1400.0f, 2200.0f}) { glg::Settings T = S; T.g.lightX = x; const V b = run(T); bool fin = true; for (float v : b) fin = fin && std::isfinite(v) && v > -1e3f; off += !fin; } glg::Settings T = S; T.count = 0; T.length = 40; const V z = run(T); T.count = 200; T.g.W = 64; T.g.H = 36; run(T); say("far outside the frame, no marks, a tiny frame", off == 0 && sum(z) == 0, "%.0f bad", off); }
  std::printf("%s\n", bad ? "FAILURES" : "all passed"); return bad;
}
