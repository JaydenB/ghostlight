// Ghosts through gl_frame.h (GPU or CPU):  frame_cli <preset> <out.f32> key=value ...
#include "gl_frame.h"
#include <chrono>
#include <fstream>
#include <map>
int main(int argc, char** argv) {
  std::map<std::string, double> a;
  for (int i = 3; i < argc; ++i) { std::string s = argv[i]; auto e = s.find('='); a[s.substr(0, e)] = std::atof(s.c_str() + e + 1); }
  auto g = [&](const char* k, double d) { auto it = a.find(k); return it == a.end() ? d : it->second; };
  glc::LensData L; std::string err, used;
  if (!glc::parseLens(glc::kPresetData[std::atoi(argv[1])], L, err)) { std::printf("%s\n", err.c_str()); return 2; }
  glc::GhostJob J; glc::Settings& S = J.S;
  S.W = int(g("W", 1920)); S.H = int(g("H", 1080)); S.halfX = float(g("halfX", 18)); S.fno = float(g("fno", 0)); S.blades = int(g("blades", 0));
  S.irisRotDeg = float(g("rot", 0)); S.nL = int(g("nL", 16)); S.maxGhosts = int(g("ghosts", 48)); S.lightSizeDeg = float(g("light", 0)); S.bare = int(g("bare", 0));
  J.gpu = g("gpu", 1) != 0; J.rays = int(g("rays", 160));
  const int n = int(g("lights", 1));
  for (int i = 0; i < n; ++i) {
    glc::Light l; const double t = n > 1 ? double(i) / (n - 1) : 0.0;
    l.x = float(S.W * (g("x", 0.72) - 0.5 * t)); l.y = float(S.H * (g("y", 0.68) - 0.3 * t * t));
    for (int c = 0; c < 3; ++c) l.rgb[c] = float(1e5 / n);
    J.lights.push_back(l);
  }
  std::vector<float> out(size_t(S.W) * S.H * 3, 0.0f);
  glc::AimTable aim;
  for (int rep = 0; rep < int(g("reps", 1)); ++rep) {
    std::fill(out.begin(), out.end(), 0.0f);
    const auto t0 = std::chrono::steady_clock::now();
    if (!glc::renderGhosts(L, J, aim, out, err, used)) { std::printf("failed: %s\n", err.c_str()); return 3; }
    std::printf("%s  %.1f ms  %s\n", L.name.c_str(), 1000 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), used.c_str());
  }
  std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<const char*>(out.data()), out.size() * 4);
}
