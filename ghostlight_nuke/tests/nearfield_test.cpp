// The near-field slices against theory: a straight edge (Fresnel's knife edge), energy, and a disc's on-axis intensity.
#include "gl_aperture.h"
#include "gl_gpu.h"
#include <cstdio>
static void fresnelCS(double v, double& C, double& S) { C = S = 0; const int n = std::max(400, int(std::fabs(v) * 400)); for (int i = 0; i < n; ++i) { const double t = v * (i + 0.5) / n; C += std::cos(0.5 * M_PI * t * t) * v / n; S += std::sin(0.5 * M_PI * t * t) * v / n; } }
int main() {
  std::string g, err; if (!glc::gpuAvailable(g)) { std::printf("no GPU: %s\n", g.substr(0, 300).c_str()); return 1; }
  int bad = 0; const int n = 1024; const double half = 10.24, px = 2 * half / n;
  // a wide slab: only its edge at x = -4 and the far one at +4 (8 mm apart, independent at these tau)
  std::vector<glc::cf> A(size_t(n) * n);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) { const double x = (i + 0.5) * px - half; A[size_t(j) * n + i] = float(std::max(0.0, std::min(1.0, (4.0 - std::fabs(x)) / px + 0.5))); }
  const std::vector<double> taus{0.01, 0.05, 0.2};
  glc::GpuAperture ap; if (!glc::gpuNearField(A, n, half, taus, ap, err)) { std::printf("%s\n", err.c_str()); return 1; }
  for (int k = 0; k < 3; ++k) {
    std::vector<float> s; glc::gpuReadSlice(ap, k + 1, s);
    double e2 = 0, w2 = 0, sum = 0, ref = 0;
    for (int i = 0; i < n / 2; ++i) {
      const double x = (i + 0.5) * px - half, v = (x + 4.0) * std::sqrt(2 / taus[k]); if (v < -3 || v > 5) continue;
      double C, S; fresnelCS(v, C, S); const double I = 0.5 * ((C + 0.5) * (C + 0.5) + (S + 0.5) * (S + 0.5));
      const double got = s[size_t(n / 2) * n + i]; e2 += (got - I) * (got - I); w2 += I * I;
    }
    for (float v : s) sum += v; for (auto& c : A) ref += std::norm(c);
    const double rel = std::sqrt(e2 / w2); const bool ok = rel < (taus[k] < 0.02 ? 0.06 : 0.02) &&   // 0.01: a fringe is 3.5 raster pixels
                     std::fabs(sum / ref - 1) < 0.01; bad += !ok;
    std::printf("straight edge, tau %.2f mm^2           %s rms vs Fresnel's integral %.4f   energy %.4f\n", taus[k], ok ? "ok  " : "FAIL", rel, sum / ref);
  }
  // a disc: on-axis intensity 4 sin^2(pi N / 2), N = a^2 / tau
  const double a = 4;
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) { const double r = std::hypot((i + 0.5) * px - half, (j + 0.5) * px - half); A[size_t(j) * n + i] = float(std::max(0.0, std::min(1.0, (a - r) / px + 0.5))); }
  std::vector<double> t2; for (double N : {3.0, 4.0, 5.0, 8.5, 12.0, 20.0}) t2.push_back(a * a / N);
  glc::gpuNearField(A, n, half, t2, ap, err);
  double worst = 0;
  for (size_t k = 0; k < t2.size(); ++k) { std::vector<float> s; glc::gpuReadSlice(ap, int(k) + 1, s); const double N = a * a / t2[k], want = 4 * std::pow(std::sin(0.5 * M_PI * N), 2); const double got = 0.25 * (s[size_t(n / 2) * n + n / 2] + s[size_t(n / 2 - 1) * n + n / 2] + s[size_t(n / 2) * n + n / 2 - 1] + s[size_t(n / 2 - 1) * n + n / 2 - 1]); worst = std::max(worst, std::fabs(got - want)); std::printf("  disc N %.1f: centre %.3f, theory %.3f\n", N, got, want); }
  const bool ok = worst < 0.35; bad += !ok; std::printf("disc on axis                            %s worst error %.3f of 4\n", ok ? "ok  " : "FAIL", worst);
  return bad;
}
