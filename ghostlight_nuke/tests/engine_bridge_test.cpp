// The engine's lens loader + ghostlight/src/nuke_bridge.cpp against blob.py, the node's own converter: every
// .lens given is loaded by the engine (OpticalSystem::load), written as the node's lens data by nuke_lens_text,
// read back by the node's parseLens, and compared with blob.py's text for the same file (made with no ghost
// paths: engine_bridge_ref.py). Also checks the default path list (every pair but the stop) parses.
//   engine_bridge_test <ref dir> <a.lens> [b.lens ...]      (run by engine_bridge_test.sh)
#include "optical_system.h"
#include "nuke_bridge.h"
#include "nlohmann/json.hpp"
#include "gl_core.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
static std::string base(const std::string& p) {
  const size_t a = p.find_last_of('/');
  return a == std::string::npos ? p : p.substr(a + 1);
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: engine_bridge_test <ref dir> <lens>...\n"); return 2; }
  const char* COL[29] = {"z", "R", "K", "form", "roll", "sa", "coat", "layers", "tint_r", "tint_g", "tint_b",
                         "strength", "glass", "g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7",
                         "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"};
  int bad = 0, n = 0;
  double worst_z = 0, worst_efl = 0, worst_roll = 0;
  for (int a = 2; a < argc; ++a) {
    const std::string path = argv[a], name = base(path);
    OpticalSystem sys;
    if (!sys.load(path.c_str())) { std::printf("  %-70s engine can't load it\n", name.c_str()); ++bad; continue; }
    float nominal = 0.0f;
    try {
      const auto j = nlohmann::json::parse(slurp(path));
      if (j.contains("metadata") && j["metadata"].contains("nominal_f_number") && j["metadata"]["nominal_f_number"].is_number())
        nominal = j["metadata"]["nominal_f_number"].get<float>();
    } catch (...) {}
    std::string text, err;
    const std::vector<NukeGhostPath> none;
    const bool made = nuke_lens_text(sys, text, &err, nominal, &none);
    const std::string ref = slurp(std::string(argv[1]) + "/" + name + ".txt");
    const bool refused = ref.rfind("SKIP", 0) == 0;
    if (!made || refused) {                                  // both must refuse it, or neither
      ++n;
      if (made != !refused) ++bad;
      std::printf("  %-70s %s: bridge \"%s\", blob.py \"%s\"\n", name.c_str(), made == !refused ? "ok, both refuse it" : "DIFFER",
                  made ? "made it" : err.c_str(), refused ? ref.substr(5, ref.size() - 6).c_str() : "made it");
      continue;
    }
    glc::LensData E, P;
    std::string e1, e2;
    if (!glc::parseLens(text, E, e1)) { std::printf("  %-70s node can't read the bridge's text: %s\n", name.c_str(), e1.c_str()); ++bad; continue; }
    if (!glc::parseLens(ref, P, e2)) { std::printf("  %-70s node can't read blob.py's text: %s\n", name.c_str(), e2.c_str()); ++bad; continue; }
    std::string why;
    if (E.N != P.N || E.stop != P.stop) why = "surfaces " + std::to_string(E.N) + "/" + std::to_string(P.N) + ", stop " + std::to_string(E.stop) + "/" + std::to_string(P.stop);
    const double defl = std::fabs(E.efl - P.efl) / std::fabs(P.efl);
    if (why.empty() && (defl > 2e-5 || std::fabs(E.fnoOpen - P.fnoOpen) > 2e-4 * P.fnoOpen || std::fabs(E.mEP - P.mEP) > 2e-4 * std::fabs(P.mEP)))
      why = "paraxial efl " + std::to_string(E.efl) + "/" + std::to_string(P.efl) + " fno " + std::to_string(E.fnoOpen) + "/" + std::to_string(P.fnoOpen) + " mEP " + std::to_string(E.mEP) + "/" + std::to_string(P.mEP);
    worst_efl = std::max(worst_efl, defl);
    for (int k = 0; why.empty() && k < E.N; ++k)
      for (int c = 0; c < 29 && why.empty(); ++c) {
        const double x = E.s[k][c], y = P.s[k][c];
        double tol = 1e-6 + 2e-6 * std::fabs(y);                 // the engine holds floats
        if (c == 0) { tol = 2e-4 + 1e-6 * std::fabs(y); worst_z = std::max(worst_z, std::fabs(x - y)); }   // z: float sums
        if (c == 4) { tol = 1e-3; worst_roll = std::max(worst_roll, std::fabs(x - y)); }                     // degrees, through the matrix
        if (c >= 21) tol = 1e-6 * std::fabs(y) + 1e-30;          // asphere terms are tiny
        if (std::fabs(x - y) > tol)
          why = "surface " + std::to_string(k) + " " + COL[c] + ": engine " + std::to_string(x) + ", blob.py " + std::to_string(y);
      }
    if (why.empty() && E.notes != P.notes) why = "notes differ";
    glc::LensData D;
    std::string all, e3;
    if (why.empty() && (!nuke_lens_text(sys, all, &err, nominal) || !glc::parseLens(all, D, e3) ||
                        int(D.q.size()) != (E.N - 1) * (E.N - 2) / 2))
      why = "default path list: " + (e3.empty() ? err : e3);
    ++n;
    if (!why.empty()) ++bad;
    std::printf("  %-70s %s\n", name.c_str(), why.empty() ? "ok" : why.c_str());
  }
  std::printf("%d lenses compared, %d differ; worst z %.2g mm, focal length %.2g (relative), roll %.2g deg\n", n, bad, worst_z, worst_efl, worst_roll);
  std::printf(bad ? "engine bridge FAILED\n" : "engine bridge OK\n");
  return bad ? 1 : 0;
}
