// The Soviet ring and the barrel's shade (src/gl_loops.h, 2026-12-18): the metal in front of the front glass (its retaining
// ring, the filter thread) hides the light from the half of the bevel nearest it. Seen whole -- an overscanned frame, 100 mm
// wide, the Helios 44-2 at f/2 --:
//  1. on axis nothing is shaded: the ring is whole and centred on the light (its light's centre within 3% of its radius);
//  2. 10 degrees off axis the ring is an arc on the lens's axis side of the light: its light's centre moves toward the axis
//     by more than a quarter of the ring's radius, and less than 75% of the on-axis light is left;
//  3. the arc follows the light round: the light 10 degrees up, its centre moves down (toward the axis) the same way.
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
  const Out a = ring(0, 0), r = ring(10, 0), u = ring(0, 10);
  say("on axis: whole, centred on the light (centre / radius)", std::hypot(a.cx, a.cy) < 0.03 * a.r, std::hypot(a.cx, a.cy) / a.r, a.r);
  say("10 deg right: an arc on the axis side (shift / radius, light)", -r.cx > 0.25 * r.r && r.e < 0.75 * a.e, -r.cx / r.r, r.e / a.e);
  say("10 deg up: the arc follows (shift / radius, light)", -u.cy > 0.25 * u.r && u.e < 0.75 * a.e, -u.cy / u.r, u.e / a.e);
  std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
  return bad ? 1 : 0;
}
