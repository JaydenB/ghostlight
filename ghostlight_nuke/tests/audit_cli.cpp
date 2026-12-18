// The node's optics laid open for an independent check (dev/anamorphic_audit.py):
//   audit_cli dump <preset> key=value...          the tracer's own surface table and aim, as JSON
//   audit_cli rays <preset> key=value...          stdin: "q p li ux uy tx ty clip" per line -> "ok x y w" per line
//   audit_cli mc <preset> <rank | p:q> <rays> <out.f32> key=value...
//        one ghost by brute force: random points on the launch disc, each ray's light dropped on the pixel it lands in
//        (no mesh, no interpolation), in the renderer's units. out: H x W x 3 f32, rows as the renderer's.
// keys: W H halfX x y fno focus nL space
#include "gl_frame.h"
#include <map>
#include <random>
#include <iostream>
#include <fstream>
#include <thread>
#include <cstring>

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "audit_cli dump|rays|mc <preset> ...\n"); return 2; }
  const std::string mode = argv[1];
  std::map<std::string, double> a;
  int first = mode == "mc" ? 6 : mode == "probe" ? 4 : 3;   // survey: 3
  for (int i = first; i < argc; ++i) { std::string s = argv[i]; auto e = s.find('='); if (e != std::string::npos) a[s.substr(0, e)] = std::atof(s.c_str() + e + 1); }
  auto g = [&](const char* k, double d) { auto it = a.find(k); return it == a.end() ? d : it->second; };
  glc::LensData L; std::string err;
  if (!glc::parseLens(glc::kPresetData[std::atoi(argv[2])], L, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
  glc::Settings S; S.W = int(g("W", 1920)); S.H = int(g("H", 1080)); S.halfX = float(g("halfX", 18)); S.lightX = float(g("x", 0.5) * S.W); S.lightY = float(g("y", 0.5) * S.H);
  S.fno = float(g("fno", 0)); S.focusMm = float(g("focus", 0)); S.nL = int(g("nL", 16)); S.space = int(g("space", 1)); S.maxGhosts = glc::MG;
  glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(S.space, S.nL), S); T.init();
  if (mode == "dump") {
    std::printf("{\"name\": \"%s\", \"N\": %d, \"stop\": %d, \"efl\": %.9g, \"fnoOpen\": %.9g, \"fno\": %.9g, \"irisSemi\": %.9g, \"R0\": %.9g, \"tX\": %.9g, \"tY\": %.9g, "
                "\"sensorDz\": %.9g, \"sensorDzX\": %.9g, \"squeeze\": %.9g, \"halfX\": %.9g, \"halfY\": %.9g, \"nL\": %d,\n", glc::kLensMenu[std::atoi(argv[2])], T.nS, T.stopIdx, L.efl, L.fnoOpen, T.fno, T.irisSemi, T.R0, T.tX, T.tY,
                T.sensorDz, T.sensorDzX, glc::squeeze(T), T.halfX, T.halfY, T.nL);
    std::printf(" \"lam\": ["); for (int l = 0; l < T.nL; ++l) std::printf("%s%.9g", l ? ", " : "", T.lam[l]); std::printf("],\n \"surfaces\": [\n");
    for (int k = 0; k < T.nS; ++k) {
      std::printf("  {\"z\": %.9g, \"R\": %.9g, \"K\": %.9g, \"form\": %d, \"roll\": %.9g, \"sa\": %.9g, \"coat\": %d, \"nd\": %.9g, \"terms\": [", T.sZ[k], T.sR[k], T.sK[k], T.sForm[k], T.sRoll[k], T.sSA[k], T.sCoat[k],
                  glc::glassIndex(L.s[k], 587.5618));
      for (int t = 0; t < glc::NT; ++t) std::printf("%s%.9g", t ? ", " : "", T.sT[k * glc::NT + t]);
      std::printf("], \"n\": [");
      for (int l = 0; l < T.nL; ++l) std::printf("%s%.9g", l ? ", " : "", T.sN[k * glc::ML + l]);
      std::printf("]}%s\n", k + 1 < T.nS ? "," : "");
    }
    std::printf(" ],\n \"ghosts\": [");
    for (int i = 0; i < T.nG; ++i) std::printf("%s[%d, %d, %.6g]", i ? ", " : "", T.gQ[i], T.gP[i], L.share[i]);
    std::printf("]}\n");
    return 0;
  }
  if (mode == "rays") {
    int q, p, li, clip; float ux, uy, tx, ty, o[10];
    while (std::cin >> q >> p >> li >> ux >> uy >> tx >> ty >> clip) {
      const int ok = T.traceRay(q, p, li, ux, uy, tx, ty, clip, o);
      std::printf("%d %.9g %.9g %.9g\n", ok, ok ? o[0] : 0.0f, ok ? o[1] : 0.0f, ok ? o[2] : 0.0f);
    }
    return 0;
  }
  if (mode == "probe") {      // audit_cli probe <preset> <p:q> key=value...: the box the probe grid finds against the true footprint
    const int gp = std::atoi(argv[3]), gq = std::atoi(std::strchr(argv[3], ':') + 1);
    float o[10];
    for (int n : {20, 40, 67, 102, 128}) {
      int i0 = 1 << 30, j0 = 1 << 30, i1 = -1, j1 = -1, hits = 0; float px0 = 1e9f, px1 = -1e9f;
      for (int li : {0, T.nL - 1}) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        float ux = (float(i) + 0.5f) / float(n) * 2.0f - 1.0f, uy = (float(j) + 0.5f) / float(n) * 2.0f - 1.0f;
        if (ux * ux + uy * uy > 1.0f) continue;
        ux *= T.R0; uy *= T.R0;
        if (T.traceRay(gq, gp, li, ux, uy, T.tX, T.tY, 6, o) == 0 || o[2] <= 0.0f) continue;
        bool in = true; for (int c = 0; c < int(o[3]); c++) if (o[4 + 2 * c] * o[4 + 2 * c] + o[5 + 2 * c] * o[5 + 2 * c] > T.irisSemi * T.irisSemi) in = false;
        if (!in) continue;
        i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j); ++hits;
        const float px = (o[0] / (2 * T.halfX) + 0.5f) * S.W; px0 = std::min(px0, px); px1 = std::max(px1, px);
      }
      const float cell = 2.0f * T.R0 / n; auto mm = [&](float i) { return ((i + 0.5f) / float(n) * 2.0f - 1.0f) * T.R0; };
      if (i1 < 0) { std::printf("probe %3d: NOT FOUND\n", n); continue; }
      std::printf("probe %3d: %4d hits, box x %.2f..%.2f y %.2f..%.2f mm (cell %.2f), landings span %.0f px\n", n, hits, mm(i0) - 1.5f * cell, mm(i1) + 1.5f * cell, mm(j0) - 1.5f * cell, mm(j1) + 1.5f * cell, cell, px1 - px0);
    }
    {   // the node's own two looks (gl_gpu.h), on the host
      const int n = int(g("probe", 102)), n2 = int(g("refine", 24));
      int q[8] = {1 << 30, 1 << 30, -(1 << 30), -(1 << 30), 1 << 30, 1 << 30, -(1 << 30), -(1 << 30)}; float b[4];
      auto look = [&](int n, const float* bx, int* r) {
        for (int li : {0, T.nL - 1}) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
          const float ux = bx[0] + (float(i) + 0.5f) / float(n) * (bx[2] - bx[0]), uy = bx[1] + (float(j) + 0.5f) / float(n) * (bx[3] - bx[1]);
          if (T.traceRay(gq, gp, li, ux, uy, T.tX, T.tY, 6, o) == 0 || o[2] <= 0.0f) continue;
          bool in = true; for (int c = 0; c < int(o[3]); c++) if (o[4 + 2 * c] * o[4 + 2 * c] + o[5 + 2 * c] * o[5 + 2 * c] > T.irisSemi * T.irisSemi) in = false;
          if (!in) continue;
          const int px = int(T.toPxX(o[0])), py = int(T.toPxY(o[1]));
          r[0] = std::min(r[0], i); r[1] = std::min(r[1], j); r[2] = std::max(r[2], i); r[3] = std::max(r[3], j);
          r[4] = std::min(r[4], px); r[5] = std::min(r[5], py); r[6] = std::max(r[6], px); r[7] = std::max(r[7], py);
        }
      };
      const float full[4] = {-T.R0, -T.R0, T.R0, T.R0}; look(n, full, q);
      if (q[2] >= q[0]) {
        const float cell = 2.0f * T.R0 / n; auto mm = [&](float i) { return ((i + 0.5f) / float(n) * 2.0f - 1.0f) * T.R0; };
        for (int c = 0; c < 2; ++c) { b[c] = std::max(mm(float(q[c])) - 1.5f * cell, -T.R0); b[2 + c] = std::min(mm(float(q[2 + c])) + 1.5f * cell, T.R0); }
        std::printf("node, probe %d: index box %d..%d, %d..%d  box x %.3f..%.3f y %.3f..%.3f  px %d..%d, %d..%d\n", n, q[0], q[2], q[1], q[3], b[0], b[2], b[1], b[3], q[4], q[6], q[5], q[7]);
        for (int round = 0; round < glc::kLooks && glc::probeNarrow(q); ++round) {
          int r[8] = {1 << 30, 1 << 30, -(1 << 30), -(1 << 30), 1 << 30, 1 << 30, -(1 << 30), -(1 << 30)};
          look(n2, b, r); glc::probeRefined(b, q, r, n2, T.R0);
          std::printf("  look %d (%d a side): index box %d..%d, %d..%d  box x %.3f..%.3f y %.3f..%.3f  px %d..%d, %d..%d\n", round + 2, n2, q[0], q[2], q[1], q[3], b[0], b[2], b[1], b[3], q[4], q[6], q[5], q[7]);
        }
      }
    }
    double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, px0 = 1e9, px1 = -1e9; long nA = 0; const int M = 3000;
    for (int li : {0, T.nL / 2, T.nL - 1}) for (int j = 0; j < M; ++j) for (int i = 0; i < M; ++i) {
      const float ux = ((i + 0.5f) / M * 2 - 1) * T.R0, uy = ((j + 0.5f) / M * 2 - 1) * T.R0;
      if (ux * ux + uy * uy > T.R0 * T.R0) continue;
      if (T.traceRay(gq, gp, li, ux, uy, T.tX, T.tY, 1, o) == 0 || o[2] <= 0.0f) continue;
      x0 = std::min(x0, double(ux)); x1 = std::max(x1, double(ux)); y0 = std::min(y0, double(uy)); y1 = std::max(y1, double(uy)); ++nA;
      const double px = (o[0] / (2 * T.halfX) + 0.5) * S.W; px0 = std::min(px0, px); px1 = std::max(px1, px);
    }
    std::printf("true footprint (3000^2 rays, 3 wavelengths): x %.2f..%.2f y %.2f..%.2f mm, %ld rays, lands over %.1f px (%.1f..%.1f); R0 %.1f, iris %.2f\n", x0, x1, y0, y1, nA, px1 - px0, px0, px1, T.R0, T.irisSemi);
    return 0;
  }
  if (mode == "survey") {     // audit_cli survey <preset> key=value... [probe=40 all=0]: which paths the probe grid finds, against a 400-a-side truth
    int n = int(g("probe", 0)); const int M = int(g("truth", 400)); const bool all = g("all", 0) != 0, many = g("many", 0) != 0;
    if (n <= 0) {      // the node's own choice (gl_frame.h)
      glc::Tracer Tq = T;
      const double pupil = std::max(0.2, std::min(2.0 * T.R0, std::fabs(L.efl) / std::max(double(T.fno), std::max(L.fnoOpen, 0.5))) / std::max(1.0, glc::squeeze(Tq)));
      const int need = int(std::ceil((many ? 2.0 : 6.0) * 2.0 * T.R0 / pupil));
      n = std::max(many ? 20 : 40, std::min(need, many ? 32 : 128));
    }
    std::vector<std::pair<int, int>> paths;
    if (all) { for (int p = 1; p < T.nS; ++p) for (int q = 0; q < p; ++q) if (p != T.stopIdx && q != T.stopIdx) paths.push_back({p, q}); }
    else for (int i = 0; i < T.nG; ++i) paths.push_back({T.gP[i], T.gQ[i]});
    struct R { int p, q, hits, cols, rows; double e; bool near; float best; };
    std::vector<R> res(paths.size());
    glc::parallelFor(int(paths.size()), std::max(1u, std::thread::hardware_concurrency()), [&](int k) {
      glc::Tracer Tt = T; float o[10]; const int gp = paths[k].first, gq = paths[k].second;
      const float ir2 = Tt.irisSemi * Tt.irisSemi;
      int i0 = 1 << 30, j0 = 1 << 30, i1 = -1, j1 = -1, hits = 0; float best = -1e30f, bx = 0, by = 0;
      const bool shift = g("shift", 0) != 0;     // the second wavelength's probes half a cell over (a quincunx)
      for (int li : {0, Tt.nL - 1}) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        const float h = shift && li ? 1.0f : 0.5f;
        float ux = (float(i) + h) / float(n) * 2.0f - 1.0f, uy = (float(j) + h) / float(n) * 2.0f - 1.0f;
        if (ux * ux + uy * uy > 1.0f) continue;
        ux *= Tt.R0; uy *= Tt.R0;
        if (Tt.traceRay(gq, gp, li, ux, uy, Tt.tX, Tt.tY, 7, o) == 0 || o[2] <= 0.0f) continue;
        float m = o[3]; int nc = 0;
        { float o6[10]; if (Tt.traceRay(gq, gp, li, ux, uy, Tt.tX, Tt.tY, 6, o6) != 0) { nc = int(o6[3]); for (int c = 0; c < nc; ++c) m = std::min(m, Tt.irisSemi - std::sqrt(o6[4 + 2 * c] * o6[4 + 2 * c] + o6[5 + 2 * c] * o6[5 + 2 * c])); }
          else { for (int c = 0; c < 3; ++c) { const float r = std::sqrt(o[4 + 2 * c] * o[4 + 2 * c] + o[5 + 2 * c] * o[5 + 2 * c]); (void)r; } } }
        if (m > best) { best = m; bx = ux; by = uy; }
        if (m >= 0.0f) { i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j); ++hits; }
      }
      double e = 0, x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      for (int li : {0, Tt.nL - 1}) for (int j = 0; j < M; ++j) for (int i = 0; i < M; ++i) {
        const float ux = ((i + 0.5f) / M * 2 - 1) * Tt.R0, uy = ((j + 0.5f) / M * 2 - 1) * Tt.R0;
        if (ux * ux + uy * uy > Tt.R0 * Tt.R0) continue;
        if (Tt.traceRay(gq, gp, li, ux, uy, Tt.tX, Tt.tY, 1, o) == 0 || o[2] <= 0.0f) continue;
        if (std::fabs(o[0]) > 1.5f * Tt.halfX || std::fabs(o[1]) > 1.5f * Tt.halfY) continue;    // light that lands near the frame
        e += o[2]; x0 = std::min(x0, double(ux)); x1 = std::max(x1, double(ux)); y0 = std::min(y0, double(uy)); y1 = std::max(y1, double(uy));
      }
      const float cell = 2.0f * Tt.R0 / n;
      const bool near = e > 0 && bx + 1.5f * cell >= x0 && bx - 1.5f * cell <= x1 && by + 1.5f * cell >= y0 && by - 1.5f * cell <= y1;
      res[k] = {gp, gq, hits, i1 < 0 ? 0 : i1 - i0 + 1, i1 < 0 ? 0 : j1 - j0 + 1, e, near, best};
    });
    double tot = 0, missed = 0, narrowE = 0, nearE = 0; int nLit = 0, nMiss = 0, nNarrow = 0, nNear = 0, nDark = 0, nDarkNear = 0;
    for (auto& r : res) tot += r.e;
    for (auto& r : res) {
      if (r.e <= 0) { ++nDark; if (r.hits == 0 && r.best > -1.5f * 2.0f * T.R0 / n) ++nDarkNear; continue; }
      ++nLit;
      if (r.hits == 0) { ++nMiss; missed += r.e; if (r.near) { ++nNear; nearE += r.e; } if (g("v", 0) != 0) std::printf("  missed S%d>S%d  %.3f%% of the light, best margin %.2f mm, near %d\n", r.p, r.q, 100 * r.e / tot, r.best, int(r.near)); }
      else if (std::min(r.cols, r.rows) < 6) { ++nNarrow; narrowE += r.e; }
    }
    std::printf("%s: probe %d (cell %.2f mm, R0 %.1f): %d paths lit, %d dark (%d of them within 1.5 cells' margin); missed %d (%.2f%% of the light; best-margin probe within 1.5 cells of %d = %.2f%%); narrow (< 6 probes) %d (%.1f%% of the light)\n",
                glc::kLensMenu[std::atoi(argv[2])], n, 2.0f * T.R0 / n, T.R0, nLit, nDark, nDarkNear, nMiss, 100 * missed / std::max(tot, 1e-30), nNear, 100 * nearE / std::max(tot, 1e-30), nNarrow, 100 * narrowE / std::max(tot, 1e-30));
    return 0;
  }
  if (mode == "mc") {
    int rank = std::atoi(argv[3]); const long long N = std::atoll(argv[4]);
    if (std::strchr(argv[3], ':')) { rank = 0; T.gP[0] = std::atoi(argv[3]); T.gQ[0] = std::atoi(std::strchr(argv[3], ':') + 1); }   // p:q = any path
    else if (rank < 0 || rank >= T.nG) { std::fprintf(stderr, "no ghost %d\n", rank); return 2; }
    double eDir = 0; for (int l = 0; l < T.nL; ++l) eDir += double(T.directEnergy(l)) * T.cmf[l * 3 + 1];
    const double scale = 1e5 / eDir;
    const int W = S.W, H = S.H, nth = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<double>> part(nth, std::vector<double>(size_t(W) * H * 3, 0.0));
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t) th.emplace_back([&, t]() {
      glc::Tracer Tt = T; std::mt19937_64 rng(1234 + 977 * t); std::uniform_real_distribution<float> U(-1.0f, 1.0f);
      std::vector<double>& im = part[t]; float o[10];
      const long long n = N / nth;
      for (int l = 0; l < Tt.nL; ++l)
        for (long long i = 0; i < n; ++i) {
          const float u = U(rng) * Tt.R0, v = U(rng) * Tt.R0;        // the square round the launch disc: 4 R0^2 against pi R0^2
          if (u * u + v * v > Tt.R0 * Tt.R0) continue;
          if (!Tt.traceRay(Tt.gQ[rank], Tt.gP[rank], l, u, v, Tt.tX, Tt.tY, 1, o) || !(o[2] > 0)) continue;
          const float px = (o[0] / (2 * Tt.halfX) + 0.5f) * W, py = (0.5f - o[1] / (2 * Tt.halfY)) * H;   // the pixel it is in (no filter)
          const int ix = int(std::floor(px)), iy = int(std::floor(py));
          if (ix < 0 || iy < 0 || ix >= W || iy >= H) continue;
          const double wgt = double(o[2]) * scale * (4.0 / 3.14159265358979) / double(n * nth);
          for (int c = 0; c < 3; ++c) im[(size_t(iy) * W + ix) * 3 + c] += wgt * Tt.cmf[l * 3 + c];
        }
    });
    for (auto& x : th) x.join();
    std::vector<float> out(size_t(W) * H * 3, 0.0f);
    for (int t = 0; t < nth; ++t) for (size_t i = 0; i < out.size(); ++i) out[i] += float(part[t][i]);
    std::ofstream(argv[5], std::ios::binary).write(reinterpret_cast<const char*>(out.data()), out.size() * 4);
    double s = 0; for (float v : out) s += v;
    std::printf("mc ghost %d (S%d > S%d): sum %.6g\n", rank, T.gP[rank], T.gQ[rank], s);
    return 0;
  }
  return 2;
}
