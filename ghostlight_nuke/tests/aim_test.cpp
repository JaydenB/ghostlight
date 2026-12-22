// A smooth move of the light is a smooth move of the flare, in the frame and far outside it, on every built-in lens:
//  1. the light's direction (gl_core.h, AimMap): 9 positions 0.018 mm apart along three paths out to 3 frame widths; what
//     isn't a parabola is wobble, in pixels of a 4096-wide frame (before the map: up to 3,500 far out, 8 in the frame);
//  2. it is still the right one: the direct beam lands on the light's pixel wherever the lens lets it through;
//  3. the barrel's random rays (gl_loops.h) are the same from frame to frame: no new grain at a hair's move of the light.
#include "gl_core.h"
#include "gl_loops.h"
#include <atomic>
#include <cstdio>
#include <thread>
using namespace glc;
static int bad = 0;
static void check(const char* what, bool ok, const std::string& d) { std::printf("%-58s %s   %s\n", what, ok ? "ok " : "FAILED", d.c_str()); bad += !ok; }
int main() {
  struct Out { std::string name; double in = 0, out = 0, land = 0; int seen = 0; };
  std::vector<Out> R(static_cast<size_t>(kPresetCount)); std::atomic<int> next{0}; std::vector<std::thread> T; std::string e;
  for (unsigned w = 0; w < std::max(1u, std::thread::hardware_concurrency()); ++w) T.emplace_back([&] { for (int q; (q = next++) < kPresetCount;) {
    LensData L; std::string err; if (!parseLens(kPresetData[q], L, err)) continue; Out& o = R[size_t(q)]; o.name = L.name;
    Settings S; S.W = 4096; S.H = 2304; S.halfX = 18; S.fno = L.fnoOpen; const double px = L.efl * 4096 / 36;
    auto tr = std::make_unique<Tracer>(); fillCommon(*tr, L, spectralTable(S.space, std::max(3, std::min(S.nL, ML))), S);
    auto dir = [&](double x, double y, double v[2]) { tr->lightX = float(x * S.W); tr->lightY = float(y * S.H); tr->init(); const double z = std::sqrt(std::max(1e-9, 1.0 - double(tr->tX) * tr->tX - double(tr->tY) * tr->tY)); v[0] = std::atan2(double(tr->tX), z) * px; v[1] = std::atan2(double(tr->tY), z) * px; };
    const double P[3][4] = {{-2.5, .6667, 3.5, .6667}, {-1.7, -1.2, 2.7, 1.97}, {-2.0, -.9, 3.0, 2.2}};
    for (const auto& p : P) for (int k = 0; k < 14; ++k) {
      const double dx = p[2] - p[0], dy = p[3] - p[1], h = .018 / std::hypot(dx * 36, dy * 20.25), c = (k + .37) / 14, X = p[0] + c * dx, Y = p[1] + c * dy; double v[9][2], r = 0;
      for (int i = 0; i < 9; ++i) dir(X + (i - 4) * h * dx, Y + (i - 4) * h * dy, v[i]);
      for (int d = 0; d < 2; ++d) { double a0 = 0, a1 = 0, a2 = 0; for (int i = 0; i < 9; ++i) { const double t = i - 4; a0 += v[i][d]; a1 += t * v[i][d]; a2 += t * t * v[i][d]; }
        const double A = (a0 * 708 - a2 * 60) / 2772, C = (a2 * 9 - a0 * 60) / 2772, B = a1 / 60; for (int i = 0; i < 9; ++i) { const double t = i - 4; r = std::max(r, std::fabs(v[i][d] - (A + B * t + C * t * t))); } }
      double& m = X >= 0 && X <= 1 && Y >= 0 && Y <= 1 ? o.in : o.out; m = std::max(m, r);
    }
    for (int i = 0; i < 15; ++i) {                                          // where the beam lands (48 x 48 rays through the iris)
      tr->lightX = float((.1 + .2 * (i % 5)) * S.W); tr->lightY = float((.1 + .4 * (i / 5)) * S.H); tr->init(); float X, Y, ch[2] = {0, 0}, b[4], t[8]; tr->aimTarget(X, Y);
      if (tr->chiefRay(tr->tX, tr->tY, ch) == 0 || tr->pupilBox(tr->tX, tr->tY, ch[0], ch[1], b) == 0) continue;   // (past what the lens covers)
      double x = 0, y = 0; int n = 0; for (int j = 0; j < 48 * 48; ++j) if (tr->traceRay(-1, -1, tr->nL / 2, b[0] + (b[2] - b[0]) * (j % 48 + .5f) / 48, b[1] + (b[3] - b[1]) * (j / 48 + .5f) / 48, tr->tX, tr->tY, 2, t) == 1) { x += t[0]; y += t[1]; ++n; }
      if (n > 200) { o.land = std::max(o.land, std::hypot(x / n - X, y / n - Y) * 4096 / 36); ++o.seen; }
    }
  } });
  for (auto& t : T) t.join();
  const Out *i = &R[0], *o = &R[0], *l = &R[0]; int seen = 0; for (const Out& r : R) { if (r.in > i->in) i = &r; if (r.out > o->out) o = &r; if (r.land > l->land) l = &r; seen += r.seen; }
  char b[300];
  std::snprintf(b, sizeof b, "worst %.3f px of 4K (%s), %d lenses", i->in, i->name.c_str(), kPresetCount); check("light in the frame: its direction moves smoothly", i->in < 0.05, b);
  std::snprintf(b, sizeof b, "worst %.3f px of 4K (%s)", o->out, o->name.c_str()); check("light far outside it: the same", o->out < 0.1, b);
  std::snprintf(b, sizeof b, "worst %.1f px of 4K (%s), %d positions", l->land, l->name.c_str(), seen); check("the direct beam lands on the light's pixel", l->land < 16 && seen > 10 * kPresetCount, b);
  for (int k = 0; k < 3; ++k) {                                             // on each lens that shows it with the light well outside the frame
    const char* n[3] = {"barrel loops: the same rays, frame to frame", "Soviet ring: the same", "Lip Ring: the same"}; const double most[3] = {4, 1.5, 25}; double worst = 0;   // (few rays, 0.1 M; dealt out anew: 22, 2.1, 100)
    int lenses = 0; std::string which;
    for (int q = 0; q < kPresetCount; q += 3) {
      LensData L; if (!parseLens(kPresetData[q], L, e)) continue; gll::Settings Q; bf::Settings& B = Q.b; B.W = 480; B.H = 270; B.fno = L.fnoOpen; Q.loops = k == 0; Q.bevel = k == 1; Q.lip = k == 2; Q.raysM = 0.1f;
      B.lightX = -0.3f * B.W; B.lightY = 0.67f * B.H; gll::Result a, c; if (!gll::render(L, Q, a, e)) continue; B.lightX += 0.2f * B.W / 4096; if (!gll::render(L, Q, c, e)) continue;
      double s = 0, d = 0, m = 0; for (size_t j = 0; j < a.loops.size(); ++j) { const double u = a.loops[j] + a.glow[j], v = c.loops[j] + c.glow[j]; s += u * u; d += (u - v) * (u - v); m += u; }
      if (a.loopShare + a.glowShare < 1e-5) continue; const double r = 100 * std::sqrt(d / s); ++lenses; if (r > worst) { worst = r; which = L.name; }
    }
    std::snprintf(b, sizeof b, "at most %.1f%% new when the light moves 0.2 px of 4K (%d lenses; %s)", worst, lenses, which.c_str()); check(n[k], worst < most[k] && lenses > 0, b);
  }
  std::printf(bad ? "aim: %d FAILED\n" : "aim: all passed\n", bad); return bad != 0;
}
