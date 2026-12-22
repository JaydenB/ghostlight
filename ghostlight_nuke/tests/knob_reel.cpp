// The knob review reel (2026-12-17): the plugin inside Nuke's real libDDImage, as tests/ndk_test.cpp runs it, driven by a job
// file so that every knob can be swept and each step written out -- tools/knob_reel/reel.py makes the GIFs (a slider under
// each picture). Knobs are set by name through knobs() itself (ghostlight_test_set_any), so every knob the node has is
// reachable without a list here.
//
//   job file (KNOB_REEL=<file>), one command a line:
//     size W H              the plate's format (a new node: every knob back to its default)
//     spots                 the plate: two bright spots with alpha (for the per-pixel source); default: black
//     lights                the plate: four bulbs (3, 7, 11 and 15 bright) and a tube light (19), with alpha, on black
//     set <knob> <value>    a knob (XY / colour knobs: <knob>.<index>)
//     get <knob>            print "value <knob> <v>" (its current value; "unknown <knob>" if none)
//     frame <out.f32>       pull the picture (RGB, H x W x 3 float, row 0 = Nuke y 0) and write it
//   prints "ms <time>" for each frame, "error <out.f32>" for one the node failed, "unknown <knob>" for a knob the node does not have
#include "DDImage/Iop.h"
#include "DDImage/Row.h"
#include "DDImage/Format.h"
#include "DDImage/Memory.h"
#include "DDImage/Allocators.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace DD::Image;
extern "C" int ghostlight_test_set_any(Op* op, const char* k, int index, double v);
extern "C" int ghostlight_test_get_any(Op* op, const char* k, int index, double* v);

class Plate : public Iop {
 public:
  Format fmt;
  bool spots = false, lights = false;
  static bool tube(float x, float y, int W, int H) {       // a sloping line, about a pixel thick
    const float t = (x / W - 0.60f) / 0.28f; return t >= 0 && t <= 1 && std::fabs(y - (0.70f + 0.10f * t) * H) < 0.6f;
  }
  float lit(int x, int y, int c) const {
    static const float B[4][6] = {{0.16f, 0.72f, 3, 1.0f, 0.55f, 0.25f}, {0.30f, 0.40f, 7, 0.45f, 0.7f, 1.0f}, {0.46f, 0.62f, 11, 1.0f, 0.8f, 0.55f}, {0.80f, 0.42f, 15, 0.8f, 0.9f, 1.0f}};
    const int W = fmt.width(), H = fmt.height(); const float r2 = 2.2f * 2.2f;
    for (const auto& b : B) { const float dx = x - std::floor(b[0] * W), dy = y - std::floor(b[1] * H); if (dx * dx + dy * dy < r2) return c == 3 ? 1.0f : b[2] * b[3 + c]; }
    if (tube(float(x), float(y), W, H)) return c == 3 ? 1.0f : c == 0 ? 19.0f : c == 1 ? 13.0f : 9.0f;
    return 0.0f;
  }
  float at(int x, int y, int c) const {
    if (lights) return lit(x, y, c);
    if (!spots) return 0.0f;
    const int W = fmt.width(), H = fmt.height();
    const int ax = int(0.68 * W), ay = int(0.62 * H), bx = int(0.31 * W), by = int(0.33 * H);
    const bool a = (x - ax) * (x - ax) + (y - ay) * (y - ay) < 30, b = x == bx && y == by;
    if (c == 3) return a || b ? 1.0f : 0.0f;
    return a ? 40.0f - 8 * c : b ? 900.0f : 0.02f;
  }
  explicit Plate(Node* n) : Iop(n) {}
  const char* Class() const override { return "ReelPlate"; }
  const char* node_help() const override { return "reel"; }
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

extern "C" int run_test() {
  Memory::initialize();
  Allocators::createDefaultAllocators();
  const char* job = std::getenv("KNOB_REEL");
  if (!job) { std::printf("set KNOB_REEL to a job file\n"); return 1; }
  std::ifstream in(job); if (!in) { std::printf("no job file %s\n", job); return 1; }
  int W = 640, H = 360; Plate* plate = nullptr; Op* op = nullptr; Iop* iop = nullptr; int bad = 0;
  auto fresh = [&]() { plate = new Plate(nullptr); plate->fmt = Format(W, H); op = makeOp("GhostLight"); op->set_input(0, plate); iop = dynamic_cast<Iop*>(op); };
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line); std::string c; if (!(s >> c) || c[0] == '#') continue;
    if (c == "size") { s >> W >> H; fresh(); }
    else if (!op) { fresh(); }
    if (c == "spots") plate->spots = true;
    else if (c == "lights") plate->lights = true;
    else if (c == "set") {
      std::string k; double v; s >> k >> v; int idx = 0; const size_t dot = k.find('.');
      if (dot != std::string::npos) { idx = std::atoi(k.c_str() + dot + 1); k = k.substr(0, dot); }
      const int r = ghostlight_test_set_any(op, k.c_str(), idx, v);
      if (r <= 0) { std::printf("unknown %s\n", k.c_str()); ++bad; }
    } else if (c == "get") {
      std::string k; s >> k; int idx = 0; const size_t dot = k.find('.');
      std::string base = dot != std::string::npos ? k.substr(0, dot) : k; if (dot != std::string::npos) idx = std::atoi(k.c_str() + dot + 1);
      double v = 0; const int r = ghostlight_test_get_any(op, base.c_str(), idx, &v);
      if (r > 0) std::printf("value %s %.9g\n", k.c_str(), v); else std::printf("unknown %s\n", k.c_str());
      std::fflush(stdout);
    } else if (c == "frame") {
      std::string out; s >> out; const auto t = std::chrono::steady_clock::now();
      iop->invalidate(); iop->validate(true); iop->request(0, 0, W, H, Mask_RGB, 1); std::vector<float> o(size_t(W) * H * 3, 0.0f);
      for (int y = 0; y < H; ++y) { Row row(0, W); iop->get(y, 0, W, Mask_RGB, row); for (int x = 0; x < W; ++x) for (int k = 0; k < 3; ++k) o[(size_t(y) * W + x) * 3 + k] = row[Channel(Chan_Red + k)][x]; }
      if (iop->hasError()) { std::printf("error %s\n", out.c_str()); ++bad; }      // (a render the GPU didn't finish)
      std::ofstream(out, std::ios::binary).write(reinterpret_cast<const char*>(o.data()), o.size() * 4);
      std::printf("ms %.0f %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1000, out.c_str()); std::fflush(stdout);
    }
  }
  return bad;
}
