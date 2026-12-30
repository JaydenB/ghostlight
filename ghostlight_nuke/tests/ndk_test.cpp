// The GhostLight plugin inside Nuke's real libDDImage, outside Nuke: a synthetic plate op feeds it,
// rows are pulled through validate / request / engine as Nuke does, and the result is compared
// with the standalone core (gl_core.h, already checked against the CPU raster renderer).
#include "DDImage/Iop.h"
#include "DDImage/Row.h"
#include "DDImage/Format.h"
#include "DDImage/Memory.h"
#include "DDImage/Allocators.h"
#include "gl_frame.h"
#include "bf_core.h"
#include "gl_loops.h"
#include "test_lenses.h"
#include <chrono>

using namespace DD::Image;
extern "C" void ghostlight_test_set(Op* op, const char* k, double v);

class Plate : public Iop {
 public:
  Format fmt;
  float value = 0.25f;
  bool spots = false;               // two bright spots, the only place alpha is on
  float at(int x, int y, int c) const {
    if (!spots) return value;
    const bool a = (x - 430) * (x - 430) + (y - 250) * (y - 250) < 30, b = x == 200 && y == 120;
    if (c == 3) return a || b ? 1.0f : 0.0f;
    return a ? 40.0f - 8 * c : b ? 900.0f : 3.0f;       // 3.0: bright, but masked out
  }
  explicit Plate(Node* n) : Iop(n) {}
  const char* Class() const override { return "TestPlate"; }
  const char* node_help() const override { return "test"; }
  int minimum_inputs() const override { return 0; }
  int maximum_inputs() const override { return 0; }
  void _validate(bool) override {
    info_.full_size_format(fmt); info_.format(fmt);
    info_.set(0, 0, fmt.width(), fmt.height());
    info_.channels(Mask_RGBA);
    set_out_channels(Mask_All);
  }
  void _request(int, int, int, int, ChannelMask, int) override {}
  void engine(int y, int x, int r, ChannelMask c, Row& row) override {
    foreach (z, c) { const int k = z == Chan_Red ? 0 : z == Chan_Green ? 1 : z == Chan_Blue ? 2 : 3; float* o = row.writable(z); for (int i = x; i < r; ++i) o[i] = at(i, y, k); }
  }
};

static Op* makeOp(const char* name) {
  for (int i = 0;; ++i) {
    const Op::Description* d = Op::Description::find(i);
    if (!d) break;
    if (d->name && std::string(d->name) == name) return d->constructor(nullptr);
  }
  return nullptr;
}

extern "C" void ghostlight_test_settings(Op* op, glc::FrameSettings* out);
extern "C" int ghostlight_test_path(Op* op, double* xy, int max);
extern "C" void ghostlight_test_body_settings(Op* op, bf::Settings* out);
extern "C" void ghostlight_test_loop_settings(Op* op, int kind, gll::Settings* out);   // kind 1 bevel, 0 loops, 2 Lip Ring

struct Case { const char* name; int lens; double fstop; int blades; double lx, ly; int output; double light; int wave; int device, source; bool spikes, dots, veil, layers; int pairOff; };

// NDK_PART=3,7: only those of the numbered parts below (the first checks always run), so that a run can be split; unset = all
static bool part(int k) { const char* e = std::getenv("NDK_PART"); return !e || !*e || ("," + std::string(e) + ",").find("," + std::to_string(k) + ",") != std::string::npos; }
extern "C" int run_test() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Memory::initialize();
  Allocators::createDefaultAllocators();
  const int W = 640, H = 360;
  int failures = 0;
  const int TK = tl::takumarFit(), SIRUI = tl::sirui50(), MIRF = tl::mirFit(), C095 = tl::canon095();
  const Case cases[] = {
      {"Helios, defaults, GPU", 0, 2.0, 6, 0.72 * W, 0.68 * H, 0, 0.0, 7, 0, 0, true, false, false, false, -1},
      {"Helios, defaults, CPU", 0, 2.0, 6, 0.72 * W, 0.68 * H, 0, 0.0, 4, 1, 0, true, false, false, false, -1},
      {"Takumar edit, f/5.6, dots + veil", TK, 5.6, 6, 0.30 * W, 0.75 * H, 0, 0.0, 4, 0, 0, true, true, true, false, -1},
      {"Sirui, flare only, layers", SIRUI, 2.8, 9, 0.62 * W, 0.60 * H, 1, 0.0, 4, 0, 0, true, true, true, true, -1},
      {"Mir edit, light 0.53 deg", MIRF, 2.8, 0, 0.66 * W, 0.70 * H, 0, 0.53, 4, 0, 0, true, false, false, false, -1},
      {"Helios, one pair off", 0, 2.0, 6, 0.72 * W, 0.68 * H, 1, 0.0, 4, 0, 0, false, false, false, false, 0},
      {"Takumar edit, dusty worn asphere", TK, 5.6, 8, 0.30 * W, 0.75 * H, 0, 0.0, 4, 0, 0, true, false, false, false, -2},
      {"per pixel from alpha (anchor grid)", 0, 2.0, 6, 0, 0, 0, 0.0, 4, 0, 1, true, true, true, false, -1},
      {"per pixel, grouped lights", 0, 2.0, 6, 0, 0, 0, 0.0, 4, 0, 1, true, true, true, false, -3},
      {"per pixel, sources output", 0, 2.0, 6, 0, 0, 2, 0.0, 4, 0, 1, true, false, false, true, -1},
      {"Canon 50 f/0.95, Canon FD coatings", C095, 1.4, 8, 0.70 * W, 0.66 * H, 0, 0.0, 4, 0, 0, true, false, false, false, -4},
      {"Helios, matte box 60 mm, 6 deg right", 0, 2.8, 6, 1.19 * W, 0.55 * H, 1, 0.0, 4, 0, 0, true, true, true, false, -5},
  };
  std::vector<float> first;
  for (const Case& c : cases) {
    if (tl::skip(c.lens, c.name)) continue;
    Plate* plate = new Plate(nullptr);
    plate->fmt = Format(W, H);
    plate->spots = c.source == 1;
    Op* op = makeOp("GhostLight");
    if (!op) { std::printf("GhostLight not registered\n"); return 100; }
    op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", c.lens); set("fstop", c.fstop); set("blades", c.blades); set("lightX", c.lx); set("lightY", c.ly); set("output", c.output);
    set("light_size", c.light); set("wavelengths", c.wave); set("device", c.device); set("source", c.source);
    set("spikes", c.spikes); set("dots", c.dots); set("veil", c.veil); set("layers", c.layers);
    if (c.pairOff == -3) set("per_pixel", 0);
    if (c.pairOff == -4) { set("coating", 2); set("coating_seed", 3); }
    if (c.pairOff == -5) { set("hood", 2); set("hood_depth", 60); set("hood_clearance", 0); }
    if (c.pairOff == -2) { set("dust", 0.6); set("wear", 0.5); set("curve", 0.2); set("onion", 1); }
    if (c.pairOff >= 0) set(("pair_" + std::to_string(c.pairOff)).c_str(), 0);
    Iop* iop = dynamic_cast<Iop*>(op);
    const auto t0 = std::chrono::steady_clock::now();
    iop->validate(true);
    const Channel lay[2] = {Channel(21), Channel(32)};      // ghosts.green, source.red (ghostlight_test_set)
    ChannelSet want(Mask_RGBA);
    if (c.layers) { want += lay[0]; want += lay[1]; }
    iop->request(0, 0, W, H, want, 1);
    std::vector<float> got(size_t(W) * H * 4), lg(size_t(W) * H), ls(size_t(W) * H);
    for (int y = 0; y < H; ++y) {
      Row row(0, W);
      iop->get(y, 0, W, want, row);
      for (int x = 0; x < W; ++x) {
        const size_t i = size_t(y) * W + x;
        got[i * 4 + 0] = row[Chan_Red][x]; got[i * 4 + 1] = row[Chan_Green][x]; got[i * 4 + 2] = row[Chan_Blue][x]; got[i * 4 + 3] = row[Chan_Alpha][x];
        if (c.layers) { lg[i] = row[lay[0]][x]; ls[i] = row[lay[1]][x]; }
      }
    }
    const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000;
    // the same frame from the renderer alone
    glc::LensData L; std::string err;
    glc::parseLens(glc::kPresetData[c.lens], L, err);
    glc::FrameSettings F;
    ghostlight_test_settings(op, &F);
    std::vector<float> img(size_t(W) * H * 3);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) img[(size_t(y) * W + x) * 3 + k] = plate->at(x, y, k) * plate->at(x, y, 3);
    glc::FlareFrame ff; glc::FrameLayers O;
    if (!ff.render(L, F, c.source ? &img : nullptr, O, err)) { std::printf("%s: %s\n", c.name, err.c_str()); ++failures; continue; }
    double maxd = 0, sum = 0, alpha = 0, layer = 0;
    for (size_t p = 0; p < size_t(W) * H; ++p) {
      const int x = int(p % W), y = int(p / W);
      auto v = [&](const std::vector<float>& a, int ch) { return a.empty() ? 0.0 : double(a[p * 3 + ch]); };
      for (int ch = 0; ch < 3; ++ch) {
        // (the renderer's parts are at gain 1: the node applies its gains as it serves rows; the veil's default is 0.03)
        const double fl = c.output == 2 ? v(O.source, ch) : v(O.ghosts, ch) + v(O.spikes, ch) + v(O.dots, ch) + glc::ScatterSettings().veilGain * v(O.veil, ch);
        const double wantv = (c.output == 0 ? plate->at(x, y, ch) : 0.0) + fl;
        const double dd = std::fabs(got[p * 4 + ch] - wantv) / std::max(1.0, std::fabs(wantv));
        maxd = std::max(maxd, dd);
        sum += fl;
      }
      alpha = std::max(alpha, std::fabs(got[p * 4 + 3] - (c.output ? 0.0 : double(plate->at(x, y, 3)))));
      if (c.layers) layer = std::max(layer, std::max(std::fabs(lg[p] - v(O.ghosts, 1)), std::fabs(ls[p] - v(O.source, 0))) / std::max(1.0, v(O.ghosts, 1)));
    }
    bool ok = maxd < 1e-4 && alpha < 1e-6 && sum > 0 && layer < 1e-4;
    if (c.pairOff >= 0) {               // switching a pair off removes light
      double a = 0, b = 0; glc::FrameSettings G = F; G.pairOn.clear(); glc::FrameLayers Q; ff.render(L, G, nullptr, Q, err);
      for (float v : O.ghosts) a += v; for (float v : Q.ghosts) b += v;
      ok = ok && a < 0.999 * b;
    }
    if (c.pairOff == -5) {              // the node's hood knobs reach the renderer, and the box cuts the ghosts
      double a = 0, b = 0; glc::FrameSettings G = F; G.S.hood = 0; glc::FrameLayers Q; glc::FlareFrame f2; f2.render(L, G, nullptr, Q, err);
      for (float v : O.ghosts) a += v; for (float v : Q.ghosts) b += v;
      ok = ok && F.S.hood == 2 && F.S.hoodDepth == 60.0f && a < 0.98 * b && a > 0;
      std::printf("  (matte box keeps %.3f of the ghost light)\n", b > 0 ? a / b : 0.0);
    }
    std::printf("%-34s %s  max rel diff vs renderer %.1e  alpha err %.0e  layers %.0e  flare sum %.4g  %.0f ms  %s\n", c.name, ok ? "ok  " : "FAIL", maxd, alpha, layer, sum, ms, O.used.c_str());
    failures += ok ? 0 : 1;
  }
  // exposure and the gains are applied as rows are served: the frame is not rendered again
  if (part(1)) {
    Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
    Op* op = makeOp("GhostLight"); op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", tl::takumarFit()); set("fstop", 2.8); set("lightX", 0.7 * W); set("lightY", 0.6 * H); set("wavelengths", 4); set("spikes", 1); set("dots", 1); set("veil", 1);
    Iop* iop = dynamic_cast<Iop*>(op);
    auto pull = [&](std::vector<float>& o) {
      const auto t = std::chrono::steady_clock::now();
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); o.assign(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000;
    };
    std::vector<float> a, b;
    const double t1 = pull(a);
    set("exposure", 1); set("ghost_gain", 0.5); set("spike_gain", 3); set("dot_gain", 0); set("veil_gain_x", 2);
    const double t2 = pull(b);
    glc::FrameSettings F; ghostlight_test_settings(op, &F);
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[tl::takumarFit()], L, err);
    glc::FlareFrame ff; glc::FrameLayers O; ff.render(L, F, nullptr, O, err);
    double maxd = 0;
    for (size_t i = 0; i < b.size(); ++i) {
      const double want = 2.0 * (0.5 * O.ghosts[i] + 3.0 * O.spikes[i] + 0.0 * O.dots[i] + 0.06 * O.veil[i]);
      maxd = std::max(maxd, std::fabs(b[i] - want) / std::max(1.0, std::fabs(want)));
    }
    const bool ok = maxd < 1e-4 && t2 < 0.2 * t1;
    std::printf("%-34s %s  max rel diff %.1e  first frame %.0f ms, after the change %.0f ms\n", "exposure and gains: no new render", ok ? "ok  " : "FAIL", maxd, t1, t2);
    failures += ok ? 0 : 1;
  }
  // motion blur: a still light renders exactly as without it; a moving one is the average of the renders along its path
  if (part(2)) {
    Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
    Op* op = makeOp("GhostLight"); op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", 0); set("fstop", 2.0); set("lightX", 0.7 * W); set("lightY", 0.6 * H); set("wavelengths", 4);
    set("spikes", 1); set("dots", 0); set("veil", 0); set("output", 1);
    Iop* iop = dynamic_cast<Iop*>(op);
    auto pull = [&](std::vector<float>& o) {
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); o.assign(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
    };
    std::vector<float> off, still, moving;
    pull(off);
    set("motion_blur", 1);
    pull(still);
    double d0 = 0;                    // (relative: the checkbox re-renders the frame, and the GPU's sums differ at ~1e-6)
    for (size_t i = 0; i < off.size(); ++i) d0 = std::max(d0, std::fabs(double(off[i]) - still[i]) / std::max(1.0, std::fabs(double(off[i]))));
    double xy[64]; const int n0 = ghostlight_test_path(op, xy, 32);
    const bool ok0 = d0 < 1e-4 && n0 == 0;
    std::printf("%-34s %s  max rel diff %.1e  samples %d\n", "motion blur, still light", ok0 ? "ok  " : "FAIL", d0, n0);
    failures += ok0 ? 0 : 1;
    glc::FrameSettings F; ghostlight_test_settings(op, &F);
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[0], L, err);
    glc::FlareFrame ff;
    // straight, an arc (the light swinging round the frame centre), radial (running in toward it), and both (a spiral):
    // each against the true shutter, 128 renders along the same path
    struct M { const char* name; double dx, dy, rot; };
    const double lx = 0.7 * W, ly = 0.6 * H, cx = 0.5 * W, cy = 0.5 * H;
    const M moves[] = {{"motion blur, straight", 40, -20, 0}, {"motion blur, curved (an arc)", 0, 0, 30},
                       {"motion blur, radial (toward centre)", -0.6 * (lx - cx), -0.6 * (ly - cy), 0},
                       {"motion blur, spiral", -0.4 * (lx - cx), -0.4 * (ly - cy), 25}};
    for (const M& mv : moves) {
      set("mb_dx", mv.dx); set("mb_dy", mv.dy); set("mb_rot", mv.rot);
      pull(moving);
      const int n = ghostlight_test_path(op, xy, 32);
      auto at = [&](double u, double& x, double& y) {
        const double a = u * mv.rot * M_PI / 180, rx = lx - cx, ry = ly - cy;
        x = cx + rx * std::cos(a) - ry * std::sin(a) + u * mv.dx; y = cy + rx * std::sin(a) + ry * std::cos(a) + u * mv.dy;
      };
      auto along = [&](int m, std::vector<double>& o, const double* pts) {
        o.assign(off.size(), 0.0);
        for (int i = 0; i < m; ++i) {
          glc::FrameSettings G = F; double x, y;
          if (pts) { x = pts[2 * i]; y = pts[2 * i + 1]; } else at((i + 0.5) / m - 0.5, x, y);
          G.S.lightX = float(x); G.S.lightY = float(y);
          glc::FrameLayers O; if (!ff.render(L, G, nullptr, O, err)) { std::printf("  a render failed: %s\n", err.c_str()); return; }
          for (size_t k = 0; k < o.size(); ++k) o[k] += (double(O.ghosts[k]) + O.spikes[k]) / m;
        }
      };
      // (the true shutter: renders at most 0.3 px apart along the path -- 128 over an 80 px path beaded by ~4% on its own)
      double plen = 0; { double ax, ay; at(-0.5, ax, ay); for (int i = 1; i <= 64; ++i) { double bx, by; at(-0.5 + i / 64.0, bx, by); plen += std::hypot(bx - ax, by - ay); ax = bx; ay = by; } }
      const int md = std::max(128, int(std::ceil(plen / 0.3)));
      std::vector<double> dense, plain;
      along(md, dense, nullptr); along(n, plain, xy);
      double eNode = 0, ePlain = 0, peakA = 0, peakB = 0, sumB = 0, sumD = 0;
      for (size_t k = 0; k < dense.size(); ++k) {
        eNode += std::fabs(moving[k] - dense[k]); ePlain += std::fabs(plain[k] - dense[k]);
        peakA = std::max(peakA, double(off[k])); peakB = std::max(peakB, double(moving[k])); sumB += moving[k]; sumD += dense[k];
      }
      // the fill between renders brings them close to the continuous shutter (much closer than their plain average) and
      // keeps the energy; the streak spreads the peak
      const bool ok = n >= 2 && eNode < 0.5 * ePlain && eNode / sumD < 0.03 && std::fabs(sumB / sumD - 1) < 0.01 && peakB < peakA;
      std::printf("%-34s %s  error vs a %d-render shutter %.4f (plain average of the %d renders %.4f)  energy %.4f  peak %.3g -> %.3g\n",
                  mv.name, ok ? "ok  " : "FAIL", md, eNode / sumD, n, ePlain / sumD, sumB / sumD, peakA, peakB);
      failures += ok ? 0 : 1;
    }
  }
  // the body flare (bf_core.h, BodyFlare's renderer): served as the ghosts' parts + the body x its gain, the body exactly
  // BodyFlare's render; its gain renders nothing; a ghost knob doesn't re-render it; off, the node is as it was without it
  if (part(3)) {
    Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
    Op* op = makeOp("GhostLight"); op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", 0); set("fstop", 2.0); set("lightX", 1.19 * W); set("lightY", 0.5 * H);   /* 7 mm right of the frame: the throat's plume */ set("wavelengths", 4);
    set("spikes", 1); set("dots", 0); set("veil", 0); set("output", 1);
    Iop* iop = dynamic_cast<Iop*>(op);
    auto pull = [&](std::vector<float>& o) {
      const auto t = std::chrono::steady_clock::now();
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); o.assign(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000;
    };
    std::vector<float> off, on, gained, ghostChanged, offAgain;
    pull(off);
    set("body_flare", 1); set("body_rays", 2048);
    const double tOn = pull(on);
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[0], L, err);
    bf::Settings S; ghostlight_test_body_settings(op, &S);
    bf::Result R; bf::render(L, S, R, err);
    double d1 = 0, bodySum = 0, offSum = 0;
    for (size_t i = 0; i < on.size(); ++i) {
      const double want = off[i] + R.rgb[i];
      d1 = std::max(d1, std::fabs(on[i] - want) / std::max(1.0, std::fabs(want)));
      bodySum += R.rgb[i]; offSum += off[i];
    }
    const bool ok1 = d1 < 1e-4 && bodySum > 0 && R.wallShare > 0.005;      // (the starburst holds the light's core: the body is a few % of the frame)
    std::printf("%-34s %s  max rel diff vs ghosts + BodyFlare %.1e  %.2f%% of the beam off the walls  %.0f ms\n", "body flare on (Helios, 7 mm right)", ok1 ? "ok  " : "FAIL", d1, 100 * R.wallShare, tOn);
    failures += ok1 ? 0 : 1;
    set("body_gain", 2.5); set("exposure", 1);
    const double tGain = pull(gained);
    double d2 = 0;
    for (size_t i = 0; i < on.size(); ++i) { const double want = 2.0 * (off[i] + 2.5 * R.rgb[i]); d2 = std::max(d2, std::fabs(gained[i] - want) / std::max(1.0, std::fabs(want))); }
    const bool ok2 = d2 < 1e-4 && tGain < 0.2 * tOn;
    std::printf("%-34s %s  max rel diff %.1e  %.0f ms (first %.0f ms)\n", "body gain + exposure: no new render", ok2 ? "ok  " : "FAIL", d2, tGain, tOn);
    failures += ok2 ? 0 : 1;
    set("body_gain", 1); set("exposure", 0); set("spikes", 0);           // a ghost-side change: the body comes from its cache
    const double tGhost = pull(ghostChanged);
    std::vector<float> noSpikes; { set("body_flare", 0); pull(noSpikes); set("body_flare", 1); }
    double d3 = 0;
    for (size_t i = 0; i < on.size(); ++i) { const double want = noSpikes[i] + R.rgb[i]; d3 = std::max(d3, std::fabs(ghostChanged[i] - want) / std::max(1.0, std::fabs(want))); }
    const bool ok3 = d3 < 1e-4 && tGhost < 0.6 * tOn;
    std::printf("%-34s %s  max rel diff %.1e  %.0f ms (with the body render %.0f ms)\n", "ghost knob: the body from cache", ok3 ? "ok  " : "FAIL", d3, tGhost, tOn);
    failures += ok3 ? 0 : 1;
    set("spikes", 1); set("body_flare", 0);
    pull(offAgain);
    double d4 = 0;
    for (size_t i = 0; i < off.size(); ++i) d4 = std::max(d4, std::fabs(double(off[i]) - offAgain[i]));
    set("body_flare", 1); set("source", 1);                               // per pixel: no body flare
    std::vector<float> px1, px2; pull(px1); set("body_flare", 0); pull(px2);
    double d5 = 0;
    for (size_t i = 0; i < px1.size(); ++i) d5 = std::max(d5, std::fabs(double(px1[i]) - px2[i]));
    const bool ok4 = d4 == 0 && d5 == 0;
    std::printf("%-34s %s  off again: max diff %.1e; per pixel, on vs off: %.1e\n", "body flare off / per pixel: none", ok4 ? "ok  " : "FAIL", d4, d5);
    failures += ok4 ? 0 : 1;
    // under a matte box: the ghosts and the body flare are cut by one opening (the body = BodyFlare's render under it)
    set("source", 0); set("body_flare", 1); set("hood", 2); set("hood_depth", 60); set("hood_clearance", 0);
    std::vector<float> boxed, boxedOff; pull(boxed);
    bf::Settings S2; ghostlight_test_body_settings(op, &S2);
    bf::Result R2; bf::render(L, S2, R2, err);
    set("body_flare", 0); pull(boxedOff);
    glc::FrameSettings F; ghostlight_test_settings(op, &F);
    glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(F.S.space, std::max(3, std::min(F.S.nL, glc::ML))), F.S);
    double d6 = 0, body2 = 0;
    for (size_t i = 0; i < boxed.size(); ++i) {
      const double want = boxedOff[i] + R2.rgb[i];
      d6 = std::max(d6, std::fabs(boxed[i] - want) / std::max(1.0, std::fabs(want))); body2 += R2.rgb[i];
    }
    const bool ok5 = d6 < 1e-4 && S2.hood == 2 && S2.hoodDepth == 60.0f && T.hoodType == 2 && R2.hood[0] == 2 &&
                     float(R2.hood[2]) == T.hoodX && float(R2.hood[3]) == T.hoodY && body2 < bodySum;
    std::printf("%-34s %s  max rel diff %.1e  opening %.3f x %.3f mm, the ghosts' %.3f x %.3f  body light kept %.3f\n", "matte box 60 mm: one hood for both",
                ok5 ? "ok  " : "FAIL", d6, R2.hood[2], R2.hood[3], T.hoodX, T.hoodY, bodySum > 0 ? body2 / bodySum : 0.0);
    failures += ok5 ? 0 : 1;
  }
  // the lens barrel (gl_loops.h): the node = itself without it + the ring x its gain + the loops x theirs + (checked) the soft
  // white x its own; the gains and the soft white's checkbox render nothing; off, the node is as it was; not per pixel; the
  // focus, the hood and motion blur carry them
  if (part(4)) {
    Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
    Op* op = makeOp("GhostLight"); op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", 0); set("fstop", 2.0); set("lightX", 0.5 * W); set("lightY", 0.96 * H); set("wavelengths", 4); set("light_size", 0.53);
    set("spikes", 1); set("dots", 0); set("veil", 0); set("output", 1); set("barrel_rays", 1);
    Iop* iop = dynamic_cast<Iop*>(op);
    auto pull = [&](std::vector<float>& o) {
      const auto t = std::chrono::steady_clock::now();
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); o.assign(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000;
    };
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[0], L, err);
    gll::Result V, M;                                          // the bevel's, the metal's
    auto trace = [&]() { gll::Settings S; ghostlight_test_loop_settings(op, 1, &S); gll::render(L, S, V, err); ghostlight_test_loop_settings(op, 0, &S); gll::render(L, S, M, err); return S; };
    auto worst = [&](const std::vector<float>& got, const std::vector<float>& base, double gv, double gm, double gvs, double gms, double ex) {
      double d = 0; for (size_t i = 0; i < got.size(); ++i) { const double want = ex * (base[i] + gv * V.loops[i] + gm * M.loops[i] + gvs * V.glow[i] + gms * M.glow[i]); d = std::max(d, std::fabs(got[i] - want) / std::max(1.0, std::fabs(want))); } return d; };
    auto say = [&](const char* n, bool ok, const std::string& s) { std::printf("%-34s %s  %s\n", n, ok ? "ok  " : "FAIL", s.c_str()); failures += ok ? 0 : 1; };
    auto str = [](const char* f, auto... a) { char b[300]; std::snprintf(b, sizeof b, f, a...); return std::string(b); };
    std::vector<float> off, on, o2, o3; pull(off);
    set("bevel_ring", 1); set("metal_loops", 1); const double tOn = pull(on);
    const gll::Settings S = trace(); double d = worst(on, off, 1, 1, 0, 0, 1);
    say("bevel ring + metal loops (Helios)", d < 1e-3 && V.loopShare > 0.005 && M.loopShare > 0.0002 && S.satinUm == 0.4f, str("max rel diff vs ghosts + ring + loops %.1e  ring %.2f%%  loops %.3f%%", d, 100 * V.loopShare, 100 * M.loopShare));
    set("bevel_soft", 1); set("bevel_soft_gain", 2); set("loops_soft", 1); set("loops_soft_gain", 3); set("bevel_gain", 0.5); set("exposure", 1); const double t2 = pull(o2);
    d = worst(o2, off, 0.5, 1, 2, 3, 2);
    say("soft whites, gains: no new render", d < 1e-3 && t2 < 0.1 * tOn, str("max rel diff %.1e  soft %.2f%%  %.0f ms (first %.0f ms)", d, 100 * (V.glowShare + M.glowShare), t2, tOn));
    {   // the soft whites' tool marks, a dissolve: leaving 0 traces them as well (the rest unchanged); any other value only mixes
      auto worstM = [&](const std::vector<float>& got, double mv, double mm) {
        double d = 0; for (size_t i = 0; i < got.size(); ++i) {
          const double want = 2 * (off[i] + 0.5 * V.loops[i] + M.loops[i] + 2 * (V.glow[i] + mv * V.marks[i]) + 3 * (M.glow[i] + mm * M.marks[i]));
          d = std::max(d, std::fabs(got[i] - want) / std::max(1.0, std::fabs(want))); }
        return d; };
      std::vector<float> o4;
      set("bevel_soft_marks", 1); set("loops_soft_marks", 1); const double t1 = pull(o3); const gll::Settings Sg = trace();
      const bool have = V.marks.size() == o3.size() && M.marks.size() == o3.size(); double tm = 0, sm = 0;
      if (have) for (size_t i = 0; i < o3.size(); ++i) { tm += V.glow[i] + V.marks[i] + M.glow[i] + M.marks[i]; sm += V.glow[i] + M.glow[i]; }
      d = have ? worstM(o3, 1, 1) : 1;
      say("soft whites as tool marks", d < 1e-3 && Sg.glints && have && tm > 0.7 * sm && tm < 1.2 * sm,
          str("max rel diff vs ghosts + the facets' trace %.1e  tool marks / smooth %.3f", d, sm > 0 ? tm / sm : 0.0));
      set("bevel_soft_marks", 0.5); set("loops_soft_marks", 0.25); const double t2b = pull(o4); d = have ? worstM(o4, 0.5, 0.25) : 1;
      say("tool marks dissolve: no new render", d < 1e-3 && t2b < 0.1 * t1, str("max rel diff %.1e  %.0f ms (first %.0f ms)", d, t2b, t1));
      set("bevel_soft_marks", 0); set("loops_soft_marks", 0); pull(o4); trace();
      d = 0; for (size_t i = 0; i < o4.size(); ++i) d = std::max(d, std::fabs(double(o4[i]) - o2[i]));
      say("tool marks 0: as before", d == 0, str("max diff %.1e", d));
    }
    set("bevel_soft_gain", 0); set("loops_soft_gain", 0); set("loops_gain", 0); set("bevel_gain", 0); set("exposure", 0); pull(o2);      // all on, gains 0
    set("bevel_ring", 0); set("metal_loops", 0); set("bevel_soft", 0); set("loops_soft", 0); set("loops_gain", 1); set("bevel_gain", 1);
    set("bevel_soft_gain", 1); set("loops_soft_gain", 1); pull(o3);                                                                   // all off
    d = 0; for (size_t i = 0; i < off.size(); ++i) d = std::max({d, std::fabs(double(off[i]) - o2[i]), std::fabs(double(off[i]) - o3[i])});
    say("both off / gains 0: as before", d == 0, str("max diff %.1e", d));
    set("bevel_ring", 1); set("metal_loops", 1); set("source", 1); pull(o2); set("bevel_ring", 0); set("metal_loops", 0); pull(o3);
    d = 0; for (size_t i = 0; i < o2.size(); ++i) d = std::max(d, std::fabs(double(o2[i]) - o3[i]));
    say("per pixel: none", d == 0, str("max diff %.1e", d));
    const double all = V.loopShare + V.glowShare + M.loopShare + M.glowShare;
    set("source", 0); set("focus_distance", 1.0); set("hood", 2); set("hood_depth", 60); pull(off);
    for (const char* k : {"bevel_ring", "metal_loops", "bevel_soft", "loops_soft"}) set(k, 1);
    set("bevel_marks", 1); pull(on);
    const gll::Settings S1 = trace(); const double boxed = V.loopShare + V.glowShare + M.loopShare + M.glowShare; d = worst(on, off, 1, 1, 1, 1, 1);
    say("focused at 1 m, matte box, scratches", d < 1e-3 && S1.focusMm == 1000.0f && S1.b.hood == 2 && S1.bevelMarks == gll::kAcross && boxed < all, str("max rel diff %.1e  kept %.3f of the light", d, boxed / all));
    set("hood", 0); set("focus_distance", 0); set("bevel_marks", 0); trace(); set("motion_blur", 1); set("mb_dx", 40); pull(on);
    for (const char* k : {"bevel_ring", "metal_loops", "bevel_soft", "loops_soft"}) set(k, 0);
    pull(off);
    double s = 0, s1 = 0; bool fin = true; for (size_t i = 0; i < on.size(); ++i) { s += double(on[i]) - off[i]; fin &= std::isfinite(on[i]); s1 += double(V.loops[i]) + V.glow[i] + M.loops[i] + M.glow[i]; }
    say("motion blur carries them", fin && std::fabs(s / s1 - 1) < 0.1, str("energy / the still's %.3f", s / s1));
  }
  // the Lip Ring (shown on the Vivitar zoom at 28.6 mm: the Helios has no lip light): its own element on the same tracer -- ghosts + gain x the trace, a gain renders nothing, solo, off = as before
  if (!tl::skip(tl::vivitarZoom28(), "the Lip Ring's own checks (on the Vivitar zoom)")) {
    Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
    Op* op = makeOp("GhostLight"); op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", tl::vivitarZoom28()); set("fstop", 2.9); set("lightX", 0.45 * W); set("lightY", 0.66 * H); set("wavelengths", 4); set("light_size", 0);
    set("spikes", 0); set("dots", 0); set("veil", 0); set("output", 1); set("barrel_rays", 1);
    Iop* iop = dynamic_cast<Iop*>(op);
    auto pull = [&](std::vector<float>& o) {
      const auto t = std::chrono::steady_clock::now();
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); o.assign(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000;
    };
    auto say = [&](const char* n, bool ok, const std::string& s) { std::printf("%-34s %s  %s\n", n, ok ? "ok  " : "FAIL", s.c_str()); failures += ok ? 0 : 1; };
    auto str = [](const char* f, auto... a) { char b[300]; std::snprintf(b, sizeof b, f, a...); return std::string(b); };
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[tl::vivitarZoom28()], L, err);
    std::vector<float> off, on, o2, o3; pull(off);
    set("lip_ring", 1); const double tOn = pull(on);
    gll::Settings S; ghostlight_test_loop_settings(op, 2, &S); gll::Result R; const bool rok = gll::render(L, S, R, err);
    auto worst = [&](const std::vector<float>& got, const std::vector<float>& base, double g, double ex) {
      double d = 0; for (size_t i = 0; i < got.size(); ++i) { const double want = ex * (base[i] + g * (R.loops[i] + R.glow[i])); d = std::max(d, std::fabs(got[i] - want) / std::max(1.0, std::fabs(want))); } return d; };
    double d = worst(on, off, 1, 1);
    say("Lip Ring (Vivitar stand-in)", rok && d < 1e-3 && S.lip && !S.loops && !S.bevel && S.lipFrac == 0.83f && R.loopShare + R.glowShare > 0.002,
        str("max rel diff vs ghosts + lip %.1e  lip %.3f%%", d, 100 * (R.loopShare + R.glowShare)));
    set("lip_gain", 2.5); set("exposure", 1); const double t2 = pull(o2); d = worst(o2, off, 2.5, 2);
    say("Lip Ring gain: no new render", d < 1e-3 && t2 < 0.1 * tOn, str("max rel diff %.1e  %.0f ms (first %.0f ms)", d, t2, tOn));
    set("exposure", 0); set("lip_gain", 1); set("lip_solo", 1); pull(o2);
    double e = 0, g = 0; for (size_t i = 0; i < o2.size(); ++i) { e = std::max(e, std::fabs(double(o2[i]) - (R.loops[i] + R.glow[i])) / std::max(1.0, double(o2[i]))); g += off[i]; }
    say("Lip Ring solo: only the lip", e < 1e-3 && g > 0, str("max rel diff vs the lip alone %.1e", e));
    set("lip_solo", 0); set("lip_size", 0.7); pull(o3); ghostlight_test_loop_settings(op, 2, &S);
    double inner = 0, inner0 = 0; const int cx = W / 2, cy = H / 2, rr = int(0.22 * std::min(W, H));     // a smaller lip: light comes in nearer the centre
    for (int y = cy - rr; y < cy + rr; ++y) for (int x = cx - rr; x < cx + rr; ++x) for (int k = 0; k < 3; ++k) { const size_t i = (size_t(y) * W + x) * 3 + k; inner += o3[i] - off[i]; inner0 += on[i] - off[i]; }
    say("Lip Ring size: smaller lip, smaller disc", S.lipFrac == 0.7f && inner > inner0 + 1e-6, str("light inside %.0f px of centre: %.3g at 0.70, %.3g at 0.83", double(rr), inner, inner0));
    set("lip_size", 0.83); set("lip_ring", 0); pull(o3);
    d = 0; for (size_t i = 0; i < off.size(); ++i) d = std::max(d, std::fabs(double(off[i]) - o3[i]));
    say("Lip Ring off: as before", d == 0, str("max diff %.1e", d));
    set("lip_ring", 1); set("source", 1); pull(o2); set("lip_ring", 0); pull(o3);
    d = 0; for (size_t i = 0; i < o2.size(); ++i) d = std::max(d, std::fabs(double(o2[i]) - o3[i]));
    say("Lip Ring per pixel: none", d == 0, str("max diff %.1e", d));
  }
  // every lens in the menu, light in and out of the frame: finite, not negative, and no empty barrel
  if (part(5)) {
    int bad = 0, n = 0; double worstMs = 0; const char* who = "";
    for (int i = 0; i < glc::kPresetCount; ++i) {
      glc::LensData L; std::string err; if (!glc::parseLens(glc::kPresetData[i], L, err)) { ++bad; continue; }
      double any = 0;
      for (double y : {0.5, 0.85, 1.2}) {
        gll::Settings S; S.b.W = 192; S.b.H = 108; S.b.lightX = 96; S.b.lightY = float(y * 108); S.b.ircut = bf::kNoFilter; S.metal = gll::kBoth; S.bevel = true; S.bevelMarks = i % 2; S.raysM = 0.1f;
        gll::Result R; if (!gll::render(L, S, R, err)) { std::printf("lens %d: %s\n", i, err.c_str()); ++bad; continue; }
        for (auto* I : {&R.loops, &R.glow}) for (float v : *I) if (!std::isfinite(v)) { ++bad; break; }
        any += R.loopShare + R.glowShare; ++n; if (1000 * R.seconds > worstMs) { worstMs = 1000 * R.seconds; who = glc::kLensMenu[i]; }
      }
      if (!(any > 0)) { std::printf("no barrel light at all: %s\n", glc::kLensMenu[i]); ++bad; }
    }
    std::printf("%-34s %s  %d renders, slowest %.0f ms (%s)\n", "ring and loops in every lens", bad ? "FAIL" : "ok  ", n, worstMs, who); failures += bad ? 1 : 0;
  }
  // the Lip Ring in every lens: a lip found, finite, no light below zero; how many show light in the frame (the lip's place is INFERRED)
  if (part(6)) {
    int bad = 0, dark = 0; double worstMs = 0; const char* who = "";
    for (int i = 0; i < glc::kPresetCount; ++i) {
      glc::LensData L; std::string err; if (!glc::parseLens(glc::kPresetData[i], L, err)) { ++bad; continue; }
      double any = 0;
      for (double y : {0.85, 1.2}) {
        gll::Settings S; S.b.W = 192; S.b.H = 108; S.b.lightX = 96; S.b.lightY = float(y * 108); S.b.ircut = bf::kNoFilter; S.loops = false; S.lip = true; S.raysM = 0.1f;
        gll::Result R; if (!gll::render(L, S, R, err)) { std::printf("lip, lens %d (%s): %s\n", i, glc::kLensMenu[i], err.c_str()); ++bad; continue; }
        // finite, and no light below zero: a pixel's three channels add up to >= 0 (a saturated rainbow is out of the RGB gamut,
        // so one channel alone may dip below zero)
        for (auto* I : {&R.loops, &R.glow}) for (size_t q = 0; q + 2 < I->size(); q += 3) {
          const float* c = &(*I)[q]; if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2]) || c[0] + c[1] + c[2] < -1e-12f) { ++bad; break; }
        }
        any += R.loopShare + R.glowShare; if (1000 * R.seconds > worstMs) { worstMs = 1000 * R.seconds; who = glc::kLensMenu[i]; }
      }
      if (!(any > 0)) ++dark;
    }
    std::printf("%-34s %s  %d lenses, %d with no lip light in frame, slowest %.0f ms (%s)\n", "Lip Ring in every lens", bad ? "FAIL" : "ok  ",
                glc::kPresetCount, dark, worstMs, who); failures += bad ? 1 : 0;
  }
  // the metal aperture rings (gl_rings.h): the node = itself without them + the metal's light x its gain; the gain renders
  // nothing; off, the node is as it was; not with the anchor grid; motion blur carries them
  if (part(7)) {
    Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
    Op* op = makeOp("GhostLight"); op->set_input(0, plate);
    auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
    set("lens", 0); set("fstop", 5.6); set("blades", 8); set("lightX", 0.68 * W); set("lightY", 0.7 * H); set("wavelengths", 4);
    set("spikes", 1); set("dots", 0); set("veil", 0); set("output", 1);
    Iop* iop = dynamic_cast<Iop*>(op);
    auto pull = [&](std::vector<float>& o) {
      const auto t = std::chrono::steady_clock::now();
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); o.assign(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000;
    };
    auto worst = [](const std::vector<float>& a, const std::function<double(size_t)>& want) { double d = 0; for (size_t i = 0; i < a.size(); ++i) { const double w = want(i); d = std::max(d, std::fabs(a[i] - w) / std::max(1.0, std::fabs(w))); } return d; };
    std::vector<float> off, on, gained, again, mb, mbOff;
    pull(off); set("aperture_rings", 1); const double tOn = pull(on);
    glc::FrameSettings F; ghostlight_test_settings(op, &F);
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[0], L, err);
    glc::FlareFrame ff; glc::FrameLayers O; ff.render(L, F, nullptr, O, err);
    double metal = 0; for (float v : O.rings) metal += v;
    const double d1 = worst(on, [&](size_t i) { return double(off[i]) + O.rings[i]; });
    const bool ok1 = d1 < 1e-3 && metal > 0 && F.rings.on;
    std::printf("%-34s %s  max rel diff vs the node without + the metal %.1e  %.0f ms\n", "aperture rings on (Helios, f/5.6)", ok1 ? "ok  " : "FAIL", d1, tOn);
    failures += ok1 ? 0 : 1;
    set("ring_gain", 3); set("exposure", 1); const double tGain = pull(gained);
    const double d2 = worst(gained, [&](size_t i) { return 2.0 * (off[i] + 3.0 * (on[i] - off[i])); });
    const bool ok2 = d2 < 1e-3 && tGain < 0.2 * tOn;
    std::printf("%-34s %s  max rel diff %.1e  %.0f ms (first %.0f ms)\n", "ring gain + exposure: no new render", ok2 ? "ok  " : "FAIL", d2, tGain, tOn);
    failures += ok2 ? 0 : 1;
    set("ring_gain", 1); set("exposure", 0); set("aperture_rings", 0); pull(again);
    const double d3 = worst(again, [&](size_t i) { return double(off[i]); });
    set("source", 1); set("per_pixel", 1); set("anchors", 4); set("aperture_rings", 1);
    glc::FrameSettings G1; ghostlight_test_settings(op, &G1); set("per_pixel", 0); glc::FrameSettings G2; ghostlight_test_settings(op, &G2);
    const bool ok3 = d3 < 1e-4 && !G1.rings.on && G2.rings.on;
    std::printf("%-34s %s  off again: max diff %.1e\n", "rings off; not with the anchor grid", ok3 ? "ok  " : "FAIL", d3);
    failures += ok3 ? 0 : 1;
    set("source", 0); set("motion_blur", 1); set("mb_dx", 30); pull(mb); set("aperture_rings", 0); pull(mbOff);
    double mbMetal = 0, low = 0; for (size_t i = 0; i < mb.size(); ++i) { mbMetal += double(mb[i]) - mbOff[i]; low = std::min(low, double(mb[i]) - mbOff[i]); }
    const bool ok4 = std::fabs(mbMetal / metal - 1) < 0.1;
    std::printf("%-34s %s  the metal's light, moving / still %.3f\n", "aperture rings with motion blur", ok4 ? "ok  " : "FAIL", mbMetal / metal);
    failures += ok4 ? 0 : 1;
    // the glass marks alone: their own lens, the gain rendering nothing, and across a moving shutter the same light, spread
    set("motion_blur", 0); set("mb_dx", 0); set("fstop", 2); set("glass_marks", 1); set("marks_solo", 1);
    std::vector<float> a, b, c, e; const double tm = pull(a); set("marks_gain", 2); const double tg = pull(b); set("marks_gain", 1); set("lens", 1); pull(c); set("lens", 0);
    set("motion_blur", 1); set("mb_dx", 30); pull(e);
    double sa = 0, se = 0, ma = 0, me = 0; for (size_t i = 0; i < a.size(); ++i) { sa += a[i]; se += e[i]; ma = std::max(ma, double(a[i])); me = std::max(me, double(e[i])); }
    const double dg = worst(b, [&](size_t i) { return 2.0 * a[i]; }), dl = worst(c, [&](size_t i) { return double(a[i]); });
    const bool ok5 = sa > 0 && dg < 1e-5 && dl < 1e-6 && std::fabs(se / sa - 1) < 0.1 && me < 0.8 * ma;
    std::printf("%-34s %s  gain x2 %.1e (%.0f ms, first %.0f ms)  another lens %.1e  moving / still: light %.3f, peak %.2f\n", "glass marks", ok5 ? "ok  " : "FAIL", dg, tg, tm, dl, se / sa, me / ma);
    failures += ok5 ? 0 : 1;
  }
  // every element's checkbox and solo (Helios, all fifteen on), at two lights, as no one light shows them all: in the frame at f/2
  // (the bevel's ring), and just right of it at f/4 (the edge flare, the iris metal). At each: solo = that element's own
  // layer, rendering nothing new; two solos add up; clearing them = the full frame; each checkbox takes exactly its element
  // out; a soloed element shows with its checkbox off. Every element shows at one of the two at least.
  if (part(8)) {
    constexpr int NE = 15;
    static const char* const on[NE] = {"ghosts_on", "spikes", "dots", "veil", "aperture_rings", "body_flare", "bevel_ring", "bevel_soft", "metal_loops", "loops_soft", "lip_ring",
                                       "box_flare", "glass_marks", "bokeh_scratches", "rear_marks"};
    static const char* const solo[NE] = {"ghosts_solo", "spikes_solo", "dots_solo", "veil_solo", "rings_solo", "body_solo", "bevel_solo", "bevel_soft_solo",
                                         "loops_solo", "loops_soft_solo", "lip_solo", "box_solo", "marks_solo", "bokeh_solo", "rear_marks_solo"};
    static const char* const nm[NE] = {"ghosts", "starburst", "pixel diffraction", "veil", "aperture rings", "edge flare", "bevel rainbow", "bevel soft white",
                                       "barrel loops", "loops soft white", "Lip Ring", "matte box / barn door flare", "front glass marks", "front glass scratches", "rear glass marks"};
    static const int layerOf[NE] = {0, 1, 2, 3, 6, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    struct Pos { const char* name; double fstop, lx, ly; } pos[2] = {{"in the frame, f/2", 2.0, 0.36, 0.66}, {"just right of the frame, f/4", 4.0, 1.04, 0.5}};
    bool shows[NE] = {};
    const size_t N = size_t(W) * H * 3;
    for (const Pos& P : pos) {
      Plate* plate = new Plate(nullptr); plate->fmt = Format(W, H); plate->value = 0.0f;
      Op* op = makeOp("GhostLight"); op->set_input(0, plate);
      auto set = [&](const char* k, double v) { ghostlight_test_set(op, k, v); };
      set("lens", 0); set("fstop", P.fstop); set("lightX", P.lx * W); set("lightY", P.ly * H); set("wavelengths", 4); set("light_size", 0.53);
      set("output", 1); set("layers", 1); set("barrel_rays", 1); set("body_rays", 1024); set("box_rays", 2);
      for (const char* k : on) set(k, 1);
      Iop* iop = dynamic_cast<Iop*>(op);
      ChannelSet want = Mask_RGB; for (int i = 0; i < 3 * 16; ++i) want += Channel(20 + i);
      auto pull = [&](std::vector<float>& o, std::vector<std::vector<float>>* lay) {
        const auto t = std::chrono::steady_clock::now();
        iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, want, 1); o.assign(N, 0.0f);
        if (lay) lay->assign(16, std::vector<float>(N, 0.0f));
        for (int y = 0; y < H; ++y) {
          Row row(0, W); iop->get(y, 0, W, want, row);
          for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) {
            const size_t i = (size_t(y) * W + x) * 3 + k; o[i] = row[Channel(Chan_Red + k)][x];
            if (lay) for (int L = 0; L < 16; ++L) (*lay)[L][i] = row[Channel(20 + 3 * L + k)][x];
          }
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000;
      };
      auto rel = [&](const std::vector<float>& a, const std::vector<float>& b) { double d = 0; for (size_t i = 0; i < N; ++i) d = std::max(d, std::fabs(double(a[i]) - b[i]) / std::max(1.0, std::fabs(double(b[i])))); return d; };
      auto say = [&](const std::string& n, bool ok, const std::string& s) { std::printf("%-34s %s  %s\n", n.c_str(), ok ? "ok  " : "FAIL", s.c_str()); failures += ok ? 0 : 1; };
      auto str = [](const char* f, auto... a) { char b[400]; std::snprintf(b, sizeof b, f, a...); return std::string(b); };
      std::printf("-- the light %s\n", P.name);
      std::vector<float> full, o; std::vector<std::vector<float>> lay, lay2;
      const double tFull = pull(full, &lay);
      std::vector<float> sum(N, 0.0f); std::string here;
      for (int e = 0; e < NE; ++e) {
        double s = 0; for (size_t i = 0; i < N; ++i) { sum[i] += lay[layerOf[e]][i]; s += lay[layerOf[e]][i]; }
        if (s > 0) { shows[e] = true; here += std::string(here.empty() ? "" : ", ") + nm[e]; }
      }
      say("15 elements: layers add up", rel(full, sum) < 1e-5, str("max rel diff %.1e  %.0f ms  showing: %s", rel(full, sum), tFull, here.c_str()));
      double worst = 0, slow = 0; std::string bad;
      for (int e = 0; e < NE; ++e) {
        set(solo[e], 1); const double t = pull(o, nullptr); set(solo[e], 0);
        const double d = rel(o, lay[layerOf[e]]); worst = std::max(worst, d); slow = std::max(slow, t);
        if (d > 1e-5 || t > 0.25 * tFull) bad += std::string(" ") + nm[e];
      }
      say("solo: each alone, no render (15)", bad.empty(), str("max rel diff vs its layer %.1e  slowest %.0f ms (all 15 %.0f ms)%s", worst, slow, tFull, bad.empty() ? "" : ("  bad:" + bad).c_str()));
      set(solo[0], 1); set(solo[5], 1); set(solo[8], 1); pull(o, nullptr);
      std::vector<float> three(N); for (size_t i = 0; i < N; ++i) three[i] = lay[layerOf[0]][i] + lay[layerOf[5]][i] + lay[layerOf[8]][i];
      const double d2 = rel(o, three);
      set(solo[0], 0); set(solo[5], 0); set(solo[8], 0); const double t3 = pull(o, nullptr); const double d3 = rel(o, full);
      say("three solos add; cleared = before", d2 < 1e-5 && d3 < 1e-6 && t3 < 0.25 * tFull, str("ghosts + edge flare + barrel loops %.1e  cleared %.1e  %.0f ms", d2, d3, t3));
      worst = 0; bad.clear();
      for (int e = 0; e < NE; ++e) {
        set(on[e], 0); pull(o, &lay2);
        // (against the full frame at each pixel: taking a bright layer out of a float sum leaves that sum's rounding)
        double d = 0, lsum = 0;
        for (size_t i = 0; i < N; ++i) {
          d = std::max(d, std::fabs(double(o[i]) - (double(full[i]) - lay[layerOf[e]][i])) / std::max(1.0, std::fabs(double(full[i]))));
          lsum += std::fabs(lay2[layerOf[e]][i]);
        }
        worst = std::max(worst, d);
        if (d > 1e-5 || lsum != 0) bad += std::string(" ") + nm[e];
        set(on[e], 1);
      }
      say("each checkbox off: just it (15)", bad.empty(), str("max diff vs the frame less its layer %.1e of the frame%s", worst, bad.empty() ? "" : ("  bad:" + bad).c_str()));
      worst = 0; bad.clear();
      for (int e = 0; e < NE; ++e) {
        set(on[e], 0); set(solo[e], 1); pull(o, nullptr); set(solo[e], 0); set(on[e], 1);
        const double d = rel(o, lay[layerOf[e]]); worst = std::max(worst, d); if (d > 1e-3) bad += std::string(" ") + nm[e];
      }
      say("solo shows it unchecked (15)", bad.empty(), str("max rel diff vs its layer %.1e%s", worst, bad.empty() ? "" : ("  bad:" + bad).c_str()));
    }
    std::string missing; for (int e = 0; e < NE; ++e) if (!shows[e]) missing += std::string(" ") + nm[e];
    std::printf("%-34s %s  %s\n", "every element shows at one light", missing.empty() ? "ok  " : "FAIL", missing.empty() ? "all fifteen" : ("none from:" + missing).c_str());
    failures += missing.empty() ? 0 : 1;
  }
  std::printf("%s\n", failures ? "FAILURES" : "ALL OK");
  return failures;
}
