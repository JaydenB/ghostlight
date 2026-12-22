// The matte box flare's walls (gl_walls.h).
//  1. The walls stay put when the iris, the focus or the light move, and parallel walls (wall angle 0) are parallel.
//  2. The wall angle: the front edges stay where cut-in puts them, the walls lean by the angle asked, none opens past the
//     slope of the beam that meets its front edge, and none cuts into the front glass.
//  3. Which light the walls catch: parallel side walls show nothing with the light in the middle; opened ones light both
//     sides, the same on each, at the light's height. An opened box shows a copy above a light above the middle.
//  4. Stopping down never brings the band further into the frame.
//  5. The light leaving the frame, by its angle off axis: opened walls' band only fades on the way out and is nearly gone past
//     40 deg; parallel walls stay lit longer; walls leaning in light up outside and are dark with the light well inside.
#include "gl_frame.h"
#include "bf_core.h"
#include "gl_loops.h"
#include "gl_walls.h"
#include "test_lenses.h"
#include <cstdarg>
#include <cstdio>
static int bad = 0;
static void check(const char* what, bool ok, const char* fmt, ...) {
  char b[300]; va_list a; va_start(a, fmt); std::vsnprintf(b, sizeof b, fmt, a); va_end(a);
  std::printf("%-66s %s  %s\n", what, ok ? "ok  " : "FAIL", b); bad += !ok;
}
int main() {
  std::string err;
  const int W = 480, H = 270;
  for (int lens : {tl::helios(), tl::takumarFit(), tl::canon095()}) {
    glc::LensData L; if (!glc::parseLens(glc::kPresetData[lens], L, err)) { std::printf("FAIL %s\n", err.c_str()); return 1; }
    std::printf("-- %s\n", L.name.c_str());
    glw::Settings S; bf::Settings& B = S.b; B.W = W; B.H = H; B.halfX = 18; B.nL = 8; B.blades = 6; B.fno = 0; B.lightX = W / 2; B.lightY = H / 2;
    for (int c = 0; c < 3; ++c) B.light[c] = 1e5f;
    S.shape = {glw::kMatteBox, 120, 0.35f, 60, glw::kMachinedAcross, 0}; S.raysM = 2; S.smoothPx = 1.5f;
    auto far = [](const glw::Box& a, const glw::Box& b) { double d = std::fabs(double(a.q.size()) - double(b.q.size())) * 1e3; if (a.q.size() == b.q.size()) for (size_t i = 0; i < a.q.size(); ++i) for (int k = 0; k < 4; ++k) for (int c = 0; c < 3; ++c) d = std::max(d, std::fabs(a.q[i].c[k][c] - b.q[i].c[k][c])); return d; };
    const glw::Box B0 = glw::boxFor(L, S);
    double R0; { glc::Tracer T; glw::tracer(L, S, glc::spectralTable(0, 8), T); R0 = T.R0; }
    { glw::Settings Q = S; Q.b.fno = 8; Q.b.bladeWear = 1; Q.focusMm = 600; Q.b.lightX = 30; Q.b.lightY = 250; const double d = far(B0, glw::boxFor(L, Q));
      check("the walls stay put: f/8, focused at 0.6 m, the light in a corner", d < 1e-6, "they move %.2e mm", d); }
    { double lean = 0; for (size_t i = 0; i < B0.q.size(); i += 2) lean = std::max(lean, std::fabs(B0.q[i].n[2])); check("wall angle 0: parallel walls", lean < 1e-9, "lean %.1e", lean); }
    for (float open : {6.0f, 60.0f}) {
      glw::Settings Q = S; Q.shape.open = open; const glw::Box Bo = glw::boxFor(L, Q);
      double most = 0, least = 90, moved = 0, in = 1e9;
      for (size_t i = 0; i < Bo.q.size(); i += 2) {                       // (every other quad is a flag)
        const bool rl = std::fabs(Bo.q[i].n[0]) > std::fabs(Bo.q[i].n[1]); const int ax = rl ? 0 : 1;
        const double an = std::asin(std::fabs(Bo.q[i].n[2])) * 180 / M_PI; most = std::max(most, an); least = std::min(least, an);
        moved = std::max(moved, std::fabs(std::fabs(Bo.q[i].c[2][ax]) - std::fabs(B0.q[i].c[2][ax]))); in = std::min(in, std::fabs(Bo.q[i].c[0][ax]) - std::min(R0, std::fabs(B0.q[i].c[2][ax])));
      }
      if (open < 10) check("wall angle 6: the front edges stay, the walls lean by it", moved < 1e-6 && most <= 6.0001 && most > 5.9 && least > 1, "%.1f to %.1f deg, front edges move %.1e mm", least, most, moved);
      else check("wall angle 60: held under the picture's own angle", most < 45, "%.1f deg", most);
      check("the walls clear the front glass", in > -1e-6, "%.3f mm", in);
    }
    // the light at the middle's height + a third: the side bands, mean level in the outer 8% at its height, and above it
    auto level = [&](const glw::Settings& Q, double out[4]) {
      glw::Result R; if (!glw::render(L, Q, R, err)) { std::printf("FAIL render: %s\n", err.c_str()); ++bad; return; }
      auto mean = [&](int x0, int x1, int y0, int y1) { double a = 0; int n = 0; for (int y = std::max(0, y0); y < std::min(H, y1); ++y) for (int x = x0; x < x1; ++x) { a += R.rgb[(size_t(y) * W + x) * 3 + 1]; ++n; } return a / std::max(1, n); };
      const int ly = int(Q.b.lightY); out[0] = mean(0, W * 8 / 100, ly - 8, ly + 9); out[1] = mean(W - W * 8 / 100, W, ly - 8, ly + 9);
      out[2] = mean(int(Q.b.lightX) - 15, int(Q.b.lightX) + 16, H * 85 / 100, H); out[3] = R.share;
    };
    glw::Settings Q = S; Q.b.lightY = H * 0.62f; Q.shape.flags = 0; double p[4], o[4], s8[4];
    level(Q, p); Q.shape.open = 6; level(Q, o);
    check("light in the middle: opened side walls light up, parallel ones don't", std::min(o[0], o[1]) > 20 * std::max(1e-9, std::max(p[0], p[1])), "%.3g %.3g against %.3g %.3g", o[0], o[1], p[0], p[1]);
    check("the same on both sides", std::fabs(o[0] - o[1]) < 0.15 * (o[0] + o[1]), "%.3g and %.3g", o[0], o[1]);
    check("a copy above a light above the middle: opened walls only", o[2] > 20 * std::max(1e-9, p[2]), "%.3g against %.3g", o[2], p[2]);
    // stopping down: the band's inner edge (the first column over 15% of its brightest, from the middle out)
    double last = 0; bool outward = true; std::string line;
    for (float f : {0.0f, 4.0f, 8.0f}) {
      Q.b.fno = f; glw::Result R; if (!glw::render(L, Q, R, err)) { ++bad; break; }
      const int ly = int(Q.b.lightY); std::vector<double> c(W, 0); for (int x = 0; x < W; ++x) for (int y = ly - 5; y <= ly + 5; ++y) c[x] += R.rgb[(size_t(y) * W + x) * 3 + 1];
      const double pk = *std::max_element(c.begin() + W / 2, c.end()); int e = W / 2; while (e < W && c[e] < 0.15 * pk) ++e;
      const double at = double(e) / W; outward = outward && at >= last - 0.004; last = at; char t[60]; std::snprintf(t, sizeof t, " %.3f", at); line += t;
    }
    // the light leaving on the left, the right band's level away from the light's height
    double half; { glc::Tracer T; glw::tracer(L, S, glc::spectralTable(0, 8), T); half = std::atan(double(glc::hoodEdgeSlopes(T, B.halfX, B.halfX * H / W)[0])) * 180 / M_PI; }      // the frame's edge, deg
    auto fade = [&](float open, int finish, std::vector<double> deg) {
      glw::Settings F = S; F.shape = {glw::kMatteBox, 120, 0.30f, 80, finish, open}; F.b.lightY = H * 0.66f; std::vector<double> v;
      for (double a0 : deg) { F.b.lightX = float(W * (0.5 - 0.5 * std::tan(a0 * M_PI / 180) / std::tan(half * M_PI / 180))); glw::Result R; if (!glw::render(L, F, R, err)) { ++bad; break; }
        double a = 0; for (int y = H / 10; y < H * 45 / 100; ++y) for (int c = int(W * 0.88); c < int(W * 0.985); ++c) a += R.rgb[(size_t(y) * W + c) * 3 + 1]; v.push_back(a); }
      const double pk = std::max(1e-12, *std::max_element(v.begin(), v.end())); for (double& q : v) q /= pk; return v; };
    auto say = [](const std::vector<double>& v) { std::string o; for (double q : v) { char t[20]; std::snprintf(t, sizeof t, " %.3f", q); o += t; } return o; };
    const std::vector<double> xs{0.35 * half, 0.7 * half, half, half + 8, 40, 45}; const auto fo = fade(9, glw::kFlocked, xs), fp = fade(0, glw::kFlocked, xs), fi = fade(-7, glw::kSatin, xs);
    bool falls = true; const size_t top = size_t(std::max_element(fo.begin(), fo.end()) - fo.begin()); for (size_t i = top + 1; i < fo.size(); ++i) falls = falls && fo[i] <= fo[i - 1] + 0.02;
    check("the light leaves: opened walls only fade, nearly gone outside", falls && top < 2 && fo[4] < 0.06 && fo[5] < 0.04, "at%s deg:%s", say(xs).c_str(), say(fo).c_str());
    check("the light outside: parallel walls stay lit longer", fp[3] > 2 * fo[3], "%s", say(fp).c_str());
    check("walls leaning in: lit from outside, dark from well inside", fi[3] > 5 * fi[0] && fi[3] > 0.4, "%s", say(fi).c_str());
    check("stopping down: the band starts further out, or stays", outward, "at%s of the width (wide open, f/4, f/8)", line.c_str());
  }
  std::printf(bad ? "%d FAILED\n" : "walls: all passed\n", bad);
  return bad;
}
