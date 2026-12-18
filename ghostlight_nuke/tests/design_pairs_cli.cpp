// Each ghost path of a lens file alone, measured (tools/anamorphic_design: is there a nose, a horizontal and a vertical
// streak, and which paths make them):
//   design_pairs_cli <lens blob> <out.csv> key=value...   keys: W H halfX x y fno focus dist light nL coat coatSeed first last
// One row per path in the blob's list: p, q, rank, energy, peak, centroid cx cy (px, rows from the top), the light-weighted
// spread along x and y (px), the major axis's angle (deg from horizontal) and its spread, the minor's, and the share of
// the light within 8 px of the brightest pixel. A test tool: the node is not changed.
#include "gl_frame.h"
#include <map>
#include <fstream>
#include <sstream>
#include <cmath>
int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "design_pairs_cli <lens blob> <out.csv> key=value...\n"); return 2; }
  std::map<std::string, double> a;
  for (int i = 3; i < argc; ++i) { std::string s = argv[i]; auto e = s.find('='); if (e != std::string::npos) a[s.substr(0, e)] = std::atof(s.c_str() + e + 1); }
  auto g = [&](const char* k, double d) { auto it = a.find(k); return it == a.end() ? d : it->second; };
  glc::LensData L0; std::string err;
  { std::ifstream in(argv[1]); std::stringstream ss; ss << in.rdbuf(); if (!glc::parseLens(ss.str(), L0, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; } }
  glc::FrameSettings F; glc::Settings& S = F.S;
  S.W = int(g("W", 960)); S.H = int(g("H", 540)); S.halfX = float(g("halfX", 18)); S.lightX = float(g("x", 0.5) * S.W); S.lightY = float(g("y", 0.5) * S.H);
  S.space = 1; S.fno = float(g("fno", 0)); S.focusMm = float(g("focus", 0)); S.lightDistMm = float(g("dist", 0)); S.lightSizeDeg = float(g("light", 0));
  S.nL = int(g("nL", 16)); S.maxGhosts = glc::MG; S.coat.preset = int(g("coat", 0)); S.coat.seed = int(g("coatSeed", 0));
  F.energy = 1e5f; F.sourceGain = 1.0f;
  F.scatter.spikes = false; F.aperture.ringing = 0.0f; F.rays = int(g("rays", 160)); F.meshPx = 1.5f; F.gpu = g("gpu", 1) != 0;
  const int first = int(g("first", 0)), last = int(g("last", 1e9));
  std::ofstream csv(argv[2]); csv << "p,q,rank,energy,peak,cx,cy,sx,sy,angle,major,minor,core\n";
  const size_t n = size_t(S.W) * S.H;
  for (size_t r = size_t(first); r < L0.q.size() && int(r) <= last; ++r) {
    glc::LensData L = L0; L.q = {L0.q[r]}; L.p = {L0.p[r]}; L.share = {1.0};
    glc::FrameLayers A; glc::FlareFrame f;
    if (!f.render(L, F, nullptr, A, err)) { std::fprintf(stderr, "S%d>S%d: %s\n", L0.p[r], L0.q[r], err.c_str()); continue; }
    if (A.ghosts.size() != n * 3) continue;
    double e = 0, pk = 0, sx = 0, sy = 0; size_t ipk = 0;
    for (size_t i = 0; i < n; ++i) {
      const double v = double(A.ghosts[3 * i]) + A.ghosts[3 * i + 1] + A.ghosts[3 * i + 2]; if (v <= 0) continue;
      const double x = double(i % S.W) + 0.5, y = double(S.H - 1 - int(i / S.W)) + 0.5;
      e += v; sx += v * x; sy += v * y; if (v > pk) { pk = v; ipk = i; }
    }
    double cx = 0, cy = 0, xx = 0, yy = 0, xy = 0, core = 0;
    if (e > 0) {
      cx = sx / e; cy = sy / e;
      const double px = double(ipk % S.W) + 0.5, py = double(S.H - 1 - int(ipk / S.W)) + 0.5;
      for (size_t i = 0; i < n; ++i) {
        const double v = double(A.ghosts[3 * i]) + A.ghosts[3 * i + 1] + A.ghosts[3 * i + 2]; if (v <= 0) continue;
        const double x = double(i % S.W) + 0.5 - cx, y = double(S.H - 1 - int(i / S.W)) + 0.5 - cy;
        xx += v * x * x; yy += v * y * y; xy += v * x * y;
        if (std::hypot(x + cx - px, y + cy - py) <= 8.0) core += v;
      }
      xx /= e; yy /= e; xy /= e; core /= e;
    }
    const double tr = 0.5 * (xx + yy), det = std::sqrt(std::max(0.0, 0.25 * (xx - yy) * (xx - yy) + xy * xy));
    const double ang = 0.5 * std::atan2(2 * xy, xx - yy) * 180.0 / M_PI;
    csv << L0.p[r] << "," << L0.q[r] << "," << r << "," << e << "," << pk << "," << cx << "," << cy << "," << std::sqrt(xx) << "," << std::sqrt(yy) << ","
        << ang << "," << std::sqrt(tr + det) << "," << std::sqrt(std::max(0.0, tr - det)) << "," << core << "\n";
  }
  return 0;
}
