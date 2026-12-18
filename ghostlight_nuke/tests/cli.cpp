// Standalone GhostLight renderer: the plugin's core without Nuke, for tests.
//   cli <lens: preset index | path to lens data> <out.f32> key=value ...
// keys: W H halfX lightX lightY fno blades rot clear nL space ghosts grid kmax light gain
//       energy raw aimTX aimTY (degrees; sets aimMode 1) bare rr threads noghosts
// Writes H x W x 3 float32 (row 0 = Nuke y 0, or the top with rr=1); prints the direct beam's
// luminance, the solved light direction and the time.
#include "gl_core.h"
#include <chrono>
#include <fstream>
#include <map>

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: cli <preset|file> <out.f32> key=value...\n"); return 2; }
  std::string text, err, a1 = argv[1];
  if (!a1.empty() && a1.find_first_not_of("0123456789") == std::string::npos) {
    const int i = std::atoi(a1.c_str());
    if (i < 0 || i >= glc::kPresetCount) { std::fprintf(stderr, "no preset %d\n", i); return 2; }
    text = glc::kPresetData[i];
  } else {
    std::ifstream f(a1); std::stringstream ss; ss << f.rdbuf(); text = ss.str();
  }
  glc::LensData L;
  if (!glc::parseLens(text, L, err)) { std::fprintf(stderr, "lens: %s\n", err.c_str()); return 3; }
  glc::Settings S;
  for (int i = 3; i < argc; ++i) {
    std::string kv = argv[i]; const size_t e = kv.find('=');
    if (e == std::string::npos) continue;
    const std::string k = kv.substr(0, e); const double v = std::atof(kv.c_str() + e + 1);
    if (k == "W") S.W = int(v); else if (k == "H") S.H = int(v); else if (k == "halfX") S.halfX = float(v);
    else if (k == "lightX") S.lightX = float(v); else if (k == "lightY") S.lightY = float(v);
    else if (k == "fno") S.fno = float(v); else if (k == "blades") S.blades = int(v); else if (k == "rot") S.irisRotDeg = float(v);
    else if (k == "clear") S.clearStop = int(v); else if (k == "nL") S.nL = int(v); else if (k == "space") S.space = int(v);
    else if (k == "ghosts") S.maxGhosts = int(v); else if (k == "grid") S.grid = int(v); else if (k == "kmax") S.kmax = int(v);
    else if (k == "light") S.lightSizeDeg = float(v); else if (k == "gain") S.ghostGain = float(v);
    else if (k == "energy") S.lightEnergy = float(v);
    else if (k == "raw") S.raw = int(v); else if (k == "bare") S.bare = int(v); else if (k == "rr") S.rrMode = int(v);
    else if (k == "threads") S.threads = int(v); else if (k == "noghosts") S.ghosts = v == 0;
    else if (k == "aimTX") { S.aimMode = 1; S.aimTX = float(std::sin(v * M_PI / 180)); }
    else if (k == "aimTY") { S.aimMode = 1; S.aimTY = float(std::sin(v * M_PI / 180)); }
    else { std::fprintf(stderr, "unknown key %s\n", k.c_str()); return 2; }
  }
  std::vector<float> out;
  double e = 0;
  const auto t0 = std::chrono::steady_clock::now();
  if (!glc::renderFrame(L, S, out, err, nullptr, &e)) { std::fprintf(stderr, "render: %s\n", err.c_str()); return 4; }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::ofstream o(argv[2], std::ios::binary);
  o.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
  std::printf("eDirLum %.9g seconds %.3f lens %s ghosts %d\n", e, sec, L.name.c_str(), std::min(int(L.q.size()), S.maxGhosts));
  return 0;
}
