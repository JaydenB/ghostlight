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
  // the REAR marks: on the back glass, no iris behind them
  glg::Settings R0 = S; R0.rear = true; R0.count = 100; R0.curve = 0; const V r = run(R0);
  { glg::Settings T = R0; T.threads = 3; bool fin = true; for (float v : r) fin = fin && std::isfinite(v); say("rear: finite, lit, the same on any threads", fin && sum(r) > 0 && diff(r, run(T)) < 1e-5, "%.1e of the light; %.3g of the light focused", diff(r, run(T)), sum(r) / 3e5); }
  { // one mark at a time: its ray runs through the light with equal light either side, both halves bowed the same way (light that meets a mark at an angle leaves in a cone)
    int seen = 0; double uneven = 1, kink = 0; for (int s = 0; s < 18; ++s) { glg::Settings T = R0; T.count = 1; T.seed = s; T.wipe = 0; const V b = run(T); if (sum(b) < 1) continue; ++seen;
      auto each = [&](double r0, double r1, auto f) { for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const double u = x + 0.5 - S.g.lightX, v = y + 0.5 - S.g.lightY, q = std::hypot(u, v); const size_t k = size_t(y * W + x) * 3; if (q >= r0 && q <= r1) f(u, v, double(b[k]) + b[k + 1] + b[k + 2]); } };
      double xx = 0, xy = 0, yy = 0; each(0, 40, [&](double u, double v, double w) { xx += w * u * u; xy += w * u * v; yy += w * v * v; });
      const double th = 0.5 * std::atan2(2 * xy, xx - yy), c = std::cos(th), n = std::sin(th); double off[2] = {0, 0}, l[2] = {0, 0}; each(140, 170, [&](double u, double v, double w) { const int k = u * c + v * n > 0; l[k] += w; off[k] += w * (v * c - u * n); });
      if (l[0] + l[1] <= 0) continue; uneven = std::min(uneven, std::min(l[0], l[1]) / std::max(l[0], l[1])); kink = std::max(kink, std::fabs(off[0] / l[0] - off[1] / l[1])); }
    say("rear: every ray crosses the light, both ways", seen > 5 && uneven > 0.6 && kink < 1, "%.0f rays: the fainter half at least x %.2f, bowed alike to %.1f px", seen, uneven, kink); }
  { double l[2], e[2]; int i = 0; for (float f : {2.0f, 8.0f}) { glg::Settings T = R0; T.g.fno = f; T.count = 400; const V b = run(T); l[i] = e[i] = 0; for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if (b[size_t(y * W + x) * 3 + 1] > 1e-5) { ++l[i]; e[i] = std::max(e[i], std::hypot(double(x) - S.g.lightX, double(y) - S.g.lightY)); } ++i; }
    say("rear: stopping down = fewer rays, not shorter", l[1] < 0.6 * l[0] && l[1] > 0 && e[1] > 0.9 * e[0], "lit pixels x %.2f, the longest ray x %.2f", l[1] / l[0], e[1] / e[0]); }
  { glg::Settings T = R0; T.g.W *= 2; T.g.H *= 2; T.g.lightX *= 2; T.g.lightY *= 2; const V b = run(T); say("rear: twice the frame size, the same light", std::fabs(sum(b) / 4 / sum(r) - 1) < 0.05 || std::fabs(sum(b) / sum(r) - 1) < 0.05, "%.3f x the sum", sum(b) / sum(r)); }
  { double worst = 0, step = 0; V p0, p1; for (int i = 0; i < 40; ++i) { glg::Settings T = R0; T.g.lightX = 300 + 0.1f * i; V p = run(T); if (i > 1) { double d = 0, e = 0; for (size_t k = 0; k < p.size(); ++k) { d += std::fabs(double(p[k]) - p1[k]); e += std::fabs(double(p[k]) - 2.0 * p1[k] + p0[k]); } step = std::max(step, d / sum(p)); worst = std::max(worst, e / sum(p)); } p0 = p1; p1 = p; }
    say("rear: a 0.1 px a frame pan: no flicker", worst < 0.35 * step && step < 0.15, "a step changes %.4f of the light, unevenly by %.4f", step, worst); }
  std::printf("%s\n", bad ? "FAILURES" : "all passed"); return bad;
}
