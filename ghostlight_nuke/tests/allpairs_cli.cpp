// Every two-reflection path of a lens, not only the preset's ranked list (dev/anamorphic_audit.py):
//   allpairs_cli <preset> <out prefix> key=value...     keys: W H halfX x y fno focus nL
// writes <prefix>_all.f32 (the sum of every path), <prefix>_list.f32 (the preset's own list, as the node renders it)
// and <prefix>_pairs.csv: p, q, rank in the list (-1: not in it), light on the frame, brightest pixel, pixels lit.
#include "gl_frame.h"
#include <map>
#include <fstream>
#include <sstream>
int main(int argc, char** argv) {
  std::map<std::string, double> a; std::string only;
  for (int i = 3; i < argc; ++i) { std::string s = argv[i]; auto e = s.find('='); if (e == std::string::npos) continue; if (s.substr(0, e) == "only") only = s.substr(e + 1); else a[s.substr(0, e)] = std::atof(s.c_str() + e + 1); }
  auto g = [&](const char* k, double d) { auto it = a.find(k); return it == a.end() ? d : it->second; };
  glc::LensData L0; std::string err;
  if (!glc::parseLens(glc::kPresetData[std::atoi(argv[2 - 1])], L0, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
  const std::string pre = argv[2];
  glc::FrameSettings F; glc::Settings& S = F.S;
  S.W = int(g("W", 960)); S.H = int(g("H", 540)); S.halfX = float(g("halfX", 18)); S.lightX = float(g("x", 0.5) * S.W); S.lightY = float(g("y", 0.5) * S.H);
  S.fno = float(g("fno", 0)); S.focusMm = float(g("focus", 0)); S.nL = int(g("nL", 16)); S.space = 1; S.maxGhosts = glc::MG;
  F.scatter.spikes = false; F.aperture.ringing = float(g("ringing", 0)); F.rays = int(g("rays", 160)); F.meshPx = float(g("meshPx", 1.5)); F.gpu = g("gpu", 1) != 0; F.legacyCpu = g("legacy", 0) != 0;
  const int wx0 = int(g("wx0", 0)), wx1 = int(g("wx1", -1)), wy0 = int(g("wy0", 0)), wy1 = int(g("wy1", -1));     // a window, rows counted from the top
  if (!only.empty()) {                     // only=p:q,p:q ...: these paths alone, each saved as <prefix>_S<p>_S<q>.f32
    std::stringstream os(only); std::string k;
    while (std::getline(os, k, ',')) {
      const int p = std::atoi(k.c_str()), q = std::atoi(k.c_str() + k.find(':') + 1);
      glc::LensData L = L0; L.q = {q}; L.p = {p}; L.share = {1.0};
      glc::FrameLayers A; glc::FlareFrame f; if (!f.render(L, F, nullptr, A, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
      std::ofstream(pre + "_S" + std::to_string(p) + "_S" + std::to_string(q) + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(A.ghosts.data()), A.ghosts.size() * 4);
      double e = 0; for (float v : A.ghosts) e += v; std::printf("S%d>S%d sum %.6g  (%s)\n", p, q, e, A.used.c_str());
    }
    return 0;
  }
  const size_t n = size_t(S.W) * S.H * 3;
  auto save = [&](const std::string& f, const std::vector<float>& v) { std::ofstream(f, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), v.size() * 4); };
  { glc::FrameLayers A; glc::FlareFrame f; if (!f.render(L0, F, nullptr, A, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; } save(pre + "_list.f32", A.ghosts); }
  std::map<std::pair<int, int>, int> rank; for (size_t i = 0; i < L0.q.size(); ++i) rank[{L0.p[i], L0.q[i]}] = int(i);
  std::vector<double> all(n, 0.0); std::ofstream csv(pre + "_pairs.csv"); csv << "p,q,rank,energy,peak,lit,winE,winPeak\n";
  int done = 0;
  for (int p = 1; p < L0.N; ++p) for (int q = 0; q < p; ++q) {
    if (p == L0.stop || q == L0.stop) continue;
    glc::LensData L = L0; L.q = {q}; L.p = {p}; L.share = {1.0};
    glc::FrameLayers A; glc::FlareFrame f; if (!f.render(L, F, nullptr, A, err)) { std::fprintf(stderr, "S%d>S%d: %s\n", p, q, err.c_str()); continue; }
    double e = 0, pk = 0, we = 0, wpk = 0; long lit = 0;
    for (size_t i = 0; i < n; i += 3) {
      const double v = A.ghosts[i] + A.ghosts[i + 1] + A.ghosts[i + 2]; e += v; pk = std::max(pk, v); lit += v > 0; all[i] += A.ghosts[i]; all[i + 1] += A.ghosts[i + 1]; all[i + 2] += A.ghosts[i + 2];
      const int x = int((i / 3) % S.W), yt = S.H - 1 - int((i / 3) / S.W);
      if (x >= wx0 && x <= wx1 && yt >= wy0 && yt <= wy1) { we += v; wpk = std::max(wpk, v); }
    }
    auto it = rank.find({p, q});
    csv << p << "," << q << "," << (it == rank.end() ? -1 : it->second) << "," << e << "," << pk << "," << lit << "," << we << "," << wpk << "\n";
    if (++done % 200 == 0) { std::fprintf(stderr, "%d paths\n", done); }
  }
  std::vector<float> o(n); for (size_t i = 0; i < n; ++i) o[i] = float(all[i]); save(pre + "_all.f32", o);
  std::printf("%d paths\n", done);
  return 0;
}
