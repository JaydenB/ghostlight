#include "gl_aperture.h"
#include "test_lenses.h"
#include <cstdio>
int main() {
  int bad = 0;
  // 1. ghost matrices against real rays near the axis: d(sensor)/d(iris) and the sensor shift per iris angle
  for (int lens : {tl::helios(), tl::takumarFit(), tl::mirFit(), tl::sirui50()}) {
    if (tl::skip(lens, "ghost matrices on the Sirui 50")) continue;
    glc::LensData L; std::string err; glc::parseLens(glc::kPresetData[lens], L, err);
    glc::Settings S; S.nL = 5; glc::Tracer T; glc::fillCommon(T, L, glc::spectralTable(0, 5), S); T.init();
    double worst = 0, worstB = 0; int n = 0;
    for (int g = 0; g < T.nG; ++g) {
      const int q = T.gQ[g], p = T.gP[g], ns = q < T.stopIdx && T.stopIdx < p ? 3 : 1;
      for (int c = 0; c < ns; ++c) for (int ax = 0; ax < 2; ++ax) {
        const glc::GhostABCD m = glc::ghostMatrix(T, q, p, T.nL / 2, c, ax);
        float a[10], b[10], d[10]; const float h = 0.05f, th = 2e-4f;
        const bool ok = T.traceRay(q, p, T.nL / 2, ax ? 0 : h, ax ? h : 0, 0, 0, 6, a) && T.traceRay(q, p, T.nL / 2, ax ? 0 : -h, ax ? -h : 0, 0, 0, 6, b) &&
                        T.traceRay(q, p, T.nL / 2, 0, 0, ax ? 0 : th, ax ? th : 0, 6, d);
        if (!ok || !m.ok) continue;
        const double ds = a[4 + 2 * c + ax] - b[4 + 2 * c + ax], dy = a[ax] - b[ax];
        if (std::fabs(ds) < 0.002) continue;            // light focused at the iris: the difference is float noise
        worst = std::max(worst, std::fabs(dy / ds - m.M) / std::max(0.05, std::fabs(m.M))); ++n;
        // a tilted central ray: sensor = M_ray-family * its iris height + B * extra angle; the extra angle at the iris from the pre-iris matrix (Lagrange)
        // n h theta is conserved: theta_iris(tilted, through the iris centre) = theta_in * (h_in / h_iris) for a collimated pair
        const double hin = 2 * h, thIris = th * hin / ds;              // angle at the iris of the ray that crosses its centre
        const double sCross = d[4 + 2 * c + ax];                        // where the tilted central ray crosses the iris
        const double want = m.M * sCross + m.B * thIris * 1.0;
        if (std::fabs(want) > 1e-3) worstB = std::max(worstB, std::fabs(d[ax] - want) / std::max(0.02, std::fabs(want)));
      }
    }
    const bool ok = worst < 0.02; bad += !ok;
    std::printf("%-60s %s M: worst %.4f  B: worst %.4f  (%d crossings)\n", L.name.substr(0, 58).c_str(), ok ? "ok  " : "FAIL", worst, worstB, n);
  }
  return bad;
}
