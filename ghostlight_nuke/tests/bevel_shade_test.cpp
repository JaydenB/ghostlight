// The Soviet ring and the barrel's shade (src/gl_loops.h, 2026-12-18): the retaining ring sits on the bevel, leaving a hair
// of it uncovered, and its bore hides that hair from the light on the light's side. Seen whole -- an overscanned frame, 100 mm
// wide, the Helios 44-2 at f/2 --:
//  1. on axis nothing is shaded: the ring is whole and centred on the light (its light's centre within 3% of its radius);
//  2. 3 degrees off axis the ring is already a sharp half on the lens's axis side of the light (a half ring's light centre is
//     0.64 of its radius off; here more than 0.5, with less than 60% of the on-axis light left);
//  3. 10 degrees off axis the same half;
//  4. the half follows the light round: the light 10 degrees up, its centre moves down (toward the axis) the same way.
#include "gl_loops.h"
#include "test_lenses.h"
#include <cmath>

int main() {
  int bad = 0;
  const int lens = tl::helios();
  glc::LensData L; std::string err;
  if (!glc::parseLens(glc::kPresetData[lens], L, err)) { std::printf("FAIL: lens: %s\n", err.c_str()); return 1; }
  const int W = 400, H = 400; const double halfX = 50, f = 58.0;            // (px per mm: W / 2 / halfX)
  struct Out { double e, cx, cy, r; };
  auto ring = [&](double degX, double degY) {
    gll::Settings Q; bf::Settings& B = Q.b; Q.loops = false; Q.bevel = true; Q.raysM = 1.0f;
    B.W = W; B.H = H; B.halfX = float(halfX); B.fno = 2; B.blades = 6; B.nL = 16;
    const double px = W / 2.0 / halfX;
    B.lightX = float(W / 2.0 + f * std::tan(degX * M_PI / 180) * px); B.lightY = float(H / 2.0 + f * std::tan(degY * M_PI / 180) * px);
    gll::Result R; std::string e; if (!gll::render(L, Q, R, e)) { std::printf("FAIL: render: %s\n", e.c_str()); std::exit(1); }
    double s = 0, sx = 0, sy = 0, sr = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
      const float* p = &R.loops[(size_t(y) * W + x) * 3]; const double v = p[0] + p[1] + p[2]; if (!(v > 0)) continue;
      const double dx = x + 0.5 - B.lightX, dy = y + 0.5 - B.lightY; s += v; sx += v * dx; sy += v * dy; sr += v * std::hypot(dx, dy);
    }
    return Out{s, sx / s, sy / s, sr / s};
  };
  auto say = [&](const char* what, bool ok, double a, double b) { std::printf("%-58s %s  %.3f  %.3f\n", what, ok ? "ok  " : "FAIL", a, b); bad += !ok; };
  const Out a = ring(0, 0), h = ring(1, 0), t = ring(3, 0), r = ring(10, 0), u = ring(0, 10);
  say("on axis: whole, centred on the light (centre / radius)", std::hypot(a.cx, a.cy) < 0.03 * a.r, std::hypot(a.cx, a.cy) / a.r, a.r);
  std::printf("%-58s info  %.3f  %.3f\n", "1 deg right (shift / radius, light)", -h.cx / h.r, h.e / a.e);
  say("3 deg right: a sharp half on the axis side (shift / radius, light)", -t.cx > 0.5 * t.r && t.e < 0.6 * a.e, -t.cx / t.r, t.e / a.e);
  say("10 deg right: the same half (shift / radius, light)", -r.cx > 0.5 * r.r && r.e < 0.6 * a.e, -r.cx / r.r, r.e / a.e);
  say("10 deg up: the half follows (shift / radius, light)", -u.cy > 0.5 * u.r && u.e < 0.6 * a.e, -u.cy / u.r, u.e / a.e);
  std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
  return bad ? 1 : 0;
}
