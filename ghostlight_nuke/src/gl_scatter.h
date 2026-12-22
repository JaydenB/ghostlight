// GhostLight source scatter: the light's own halo, drawn AT the light (or at every source pixel). Three layers,
// each switched on its own:
//
//   STARBURST     Fraunhofer diffraction of the aperture image: |FFT|^2 of the pupil, scaled copies per wavelength
//                 (Hullin et al. 2011, sec. 3.3). gl_aperture.h builds it; its size follows the f-number and its
//                 shape the blades and marks. Hullin's two user factors remain: size (w0) and intensity (I0), 1 = physical.
//   GRID FLARE    the sensor is a reflective diffraction grating (tools/microlens_diffraction.py, the original model):
//                 d sin(theta_m) = m lambda; the orders travel to a reflector (the cover glass, an IR-cut filter or
//                 the lens's last surface) and back, landing 2 L tan(theta_m) away, each an out-of-focus image of the
//                 aperture 2 L / N across. Order strengths: the unit cell's Fourier coefficients (microlens phase
//                 times photodiode / wiring reflectance), separable in x and y.
//   VEIL          the engine's generalized-Lorentzian glare-spread function (render_config.h).
//
// Kernels are shift-invariant, so a source IMAGE (per pixel) is a plain convolution with them.
// Units: the kernels sum light relative to the light's own energy (1 = all of it).
#pragma once
#include "gl_core.h"
#include "gl_fft.h"
#include "gl_gpu.h"

namespace glc {

struct ScatterSettings {
  // starburst (gl_aperture.h)
  bool spikes = true;
  float spikeGain = 1.0f;       // Hullin's I0: 1 = physical
  float spikeScale = 1.0f;      // Hullin's w0: 1 = physical
  // grid flare (microlens_diffraction.py)
  bool dots = false;
  float dotGain = 1.0f;
  float pitchUm = 5.98f;        // pixel / microlens pitch (Sony a9 III: 5.98 um)
  float pitchYUm = 0.0f;        // y pitch, 0 = square pixels
  float depthWaves = 1.15f;     // microlens phase depth, peak to valley, waves at 550 nm
  float fill = 0.62f;           // photodiode opening / pitch
  float rPd = 0.10f, rMetal = 0.75f;   // photodiode / wiring reflectance
  int maxOrder = 6;
  float reflectorMm = 0.0f;     // distance to what sends the orders back; 0 = the lens's back focal distance
  int reflector = 0;            // 0 glass (Fresnel of the last surface), 1 IR-cut filter (dichroic, red)
  float oval = 0.0f;            // vignette_k: dots further out are clipped into cat's eyes
  // veil
  bool veil = false;
  float veilGain = 0.03f, veilSpread = 0.12f, veilFalloff = 1.5f;
};

// everything the kernels need about the lens and frame
struct ScatterGeom {
  int nL = 16; const float* lam = nullptr; const float* cmf = nullptr;
  double ppmm = 1.0;            // pixels per mm on the sensor
  double efl = 50.0, fno = 2.0;
  double bfd = 30.0;            // the last surface to the sensor, mm
  double nRear = 1.5;           // the last element's glass index (its Fresnel reflectance sends the grid back)
  double halfH = 12.0, halfDiag = 21.6;   // sensor half height / half diagonal, mm
  std::vector<double> eDir;     // the direct beam per wavelength (relative; rims, Fresnel, iris)
  // the aperture image's transmission, n x n, y up, half width stampHalf x (the mean iris radius): every dot is it
  std::vector<float> stamp; int stampN = 0; double stampHalf = 1.28;
};


// |c_m|^2, m = -M..M, along one axis: microlens_diffraction.order_efficiencies
inline std::vector<double> orderEfficiencies(double lamNm, const ScatterSettings& S, int M) {
  const int n = 2048;
  std::vector<double> e(2 * M + 1);
  const double depth = S.depthWaves * (550.0 / lamNm);
  for (int m = -M; m <= M; ++m) {
    double re = 0, im = 0;
    for (int i = 0; i < n; ++i) {
      const double x = (i + 0.5) / n - 0.5;
      const double amp = std::fabs(x) < 0.5 * S.fill ? std::sqrt(S.rPd) : std::sqrt(S.rMetal);
      const double ph = 2 * M_PI * (depth * x * x - m * x);
      re += amp * std::cos(ph); im += amp * std::sin(ph);
    }
    re /= n; im /= n;
    e[m + M] = re * re + im * im;
  }
  return e;
}
// microlens_diffraction.dichroic_reflectance: an IR-cut filter reflects only its stop band
inline double dichroicReflectance(double lamNm) { return 0.002 + (0.75 - 0.002) / (1.0 + std::exp(-(lamNm - 635.0) / 25.0)); }

// The grid: every order at every wavelength, each an image of the aperture 2 L / N across (microlens_diffraction.render)
inline void addDots(Kernel& K, const ScatterGeom& G, const ScatterSettings& S, int threads = 1) {
  const int M = std::max(1, std::min(S.maxOrder, 40));
  const double L = S.reflectorMm > 0 ? S.reflectorMm : G.bfd;
  const double R0 = std::pow((G.nRear - 1) / (G.nRear + 1), 2.0);
  const double rad = 0.5 * (2.0 * L / std::max(0.5, G.fno)) * G.ppmm;      // the disc's radius, px
  const double dx = S.pitchUm, dy = S.pitchYUm > 0 ? S.pitchYUm : S.pitchUm;
  double wsum = 0;
  for (int l = 0; l < G.nL; ++l) wsum += G.eDir[l] * G.cmf[l * 3 + 1];
  if (!(wsum > 0)) return;
  double stampNorm = 0;                                                    // a stamped disc sums to 1
  if (G.stampN > 0) { double t = 0; for (float q : G.stamp) t += q; stampNorm = t > 0 ? double(G.stampN) * G.stampN / (t * 4.0 * G.stampHalf * G.stampHalf) : 0; }
  const int bands = std::max(1, std::min(threads, K.h / 8));
  parallelFor(bands, threads, [&](int band) {
    const int by0 = int(int64_t(K.h) * band / bands), by1 = int(int64_t(K.h) * (band + 1) / bands);
    // one disc of unit sum at (px, py); `off`: the cat's-eye clipping toward the frame edge (unit radius)
    auto spot = [&](double px, double py, const double v[3], double off) {
      if (rad < 1.0) {                                 // a point: bilinear
        const int ix = int(std::floor(px)), iy = int(std::floor(py));
        const double fx = px - ix, fy = py - iy;
        for (int b = 0; b < 2; ++b) for (int a = 0; a < 2; ++a) {
          const int X = ix + a, Y = iy + b;
          if (X < 0 || Y < by0 || X >= K.w || Y >= by1) continue;
          const double w = (a ? fx : 1 - fx) * (b ? fy : 1 - fy);
          for (int c = 0; c < 3; ++c) K.a[(size_t(Y) * K.w + X) * 3 + c] += float(v[c] * w);
        }
        return;
      }
      const double ext = (G.stampN > 0 ? G.stampHalf : 1.0) * rad + 1.0;
      // the whole disc, even past the kernel's edge, for its sum: what falls outside is lost, not moved in
      const int x0 = int(std::floor(px - ext)), x1 = int(std::ceil(px + ext)), y0 = int(std::floor(py - ext)), y1 = int(std::ceil(py + ext));
      if (x1 < 0 || x0 >= K.w || y1 < std::max(0, by0) || y0 >= std::min(K.h, by1)) return;
      // the second rim, displaced toward the frame centre: the pupil is the intersection of two offset discs
      const double cr = std::hypot(px - K.cx, py - K.cy), ux = cr > 0 ? (px - K.cx) / cr : 0, uy = cr > 0 ? (py - K.cy) / cr : 0;
      double sum = 0;
      std::vector<float> loc(size_t(x1 - x0 + 1) * (y1 - y0 + 1));
      for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        double t;
        if (G.stampN > 0) {
          const double sc = G.stampN / (2 * G.stampHalf * rad), u = (x - px) * sc + 0.5 * G.stampN - 0.5, w = (y - py) * sc + 0.5 * G.stampN - 0.5;
          const int i = int(std::floor(u)), j = int(std::floor(w));
          if (i < 0 || j < 0 || i + 1 >= G.stampN || j + 1 >= G.stampN) continue;
          const double a = u - i, b = w - j; const float *p0 = &G.stamp[size_t(j) * G.stampN + i], *p1 = p0 + G.stampN;
          t = (1 - b) * ((1 - a) * p0[0] + a * p0[1]) + b * ((1 - a) * p1[0] + a * p1[1]);
        } else t = std::max(0.0, std::min(1.0, rad - std::hypot(x - px, y - py) + 0.5));
        if (off > 0) t *= std::max(0.0, std::min(1.0, rad - std::hypot(x - px + off * rad * ux, y - py + off * rad * uy) + 0.5));
        if (t > 0) { loc[size_t(y - y0) * (x1 - x0 + 1) + (x - x0)] = float(t); sum += t; }
      }
      if (!(sum > 0)) return;
      for (int y = std::max(y0, by0); y <= std::min(y1, by1 - 1); ++y) for (int x = std::max(0, x0); x <= std::min(K.w - 1, x1); ++x) {   // this band, inside
        const float t = loc[size_t(y - y0) * (x1 - x0 + 1) + (x - x0)];
        if (t > 0) for (int c = 0; c < 3; ++c) K.a[(size_t(y) * K.w + x) * 3 + c] += float(v[c] * t / sum);
      }
    };
    for (int l = 0; l < G.nL; ++l) {
      const std::vector<double> ex = orderEfficiencies(G.lam[l], S, M);
      const std::vector<double> ey = dy == dx ? ex : [&] { ScatterSettings s2 = S; s2.pitchUm = float(dy); return orderEfficiencies(G.lam[l], s2, M); }();
      const double refl = S.reflector == 1 ? dichroicReflectance(G.lam[l]) : R0;
      const double wl = G.eDir[l] / wsum * refl * S.dotGain, ux = G.lam[l] * 1e-3 / dx, uy = G.lam[l] * 1e-3 / dy;
      double v[3];
      for (int a = -M; a <= M; ++a) for (int b = -M; b <= M; ++b) {
        if (a == 0 && b == 0) continue;                // the zero order is the light itself
        const double sa = a * ux, sb = b * uy, eff = ex[a + M] * ey[b + M];
        if (sa * sa + sb * sb >= 1.0 || eff * wl < 1e-12) continue;            // evanescent
        const double cz = std::sqrt(1 - sa * sa - sb * sb);
        const double X = K.cx + 2 * L * sa / cz * G.ppmm, Y = K.cy + 2 * L * sb / cz * G.ppmm;
        if (X < -rad - 2 || Y < -rad - 2 || X > K.w + rad + 1 || Y > K.h + rad + 1) continue;
        for (int c = 0; c < 3; ++c) v[c] = eff * wl * G.cmf[l * 3 + c];
        const double frac = std::min(1.0, std::hypot(X - K.cx, Y - K.cy) / (G.halfDiag * G.ppmm));
        spot(X, Y, v, S.oval * frac);
      }
    }
  });
}

// veiling glare: g(r) = (a^2 / (r^2 + a^2))^p, normalised over twice the frame (the kernel of a light in it), neutral. The
// kernel is longer for a light off the frame: summed over all of it, a wide falloff dimmed as the light crossed the edge
inline void addVeil(Kernel& K, const ScatterGeom& G, const ScatterSettings& S, int threads = 1) {
  const double a = std::max(1e-3f, S.veilSpread) * G.halfH * G.ppmm, p = std::max(1.0f, std::min(3.0f, S.veilFalloff));
  const double fw = 2 * std::sqrt(std::max(0.0, G.halfDiag * G.halfDiag - G.halfH * G.halfH)) * G.ppmm + 0.5, fh = 2 * G.halfH * G.ppmm + 0.5;
  std::vector<float> g(size_t(K.w) * K.h);
  std::vector<double> sums(K.h);
  parallelFor(K.h, threads, [&](int y) {
    double sum = 0;
    const bool in = std::fabs(double(y - K.cy)) <= fh;
    for (int x = 0; x < K.w; ++x) {
      const double r2 = double(x - K.cx) * (x - K.cx) + double(y - K.cy) * (y - K.cy);
      const float v = g[size_t(y) * K.w + x] = float(std::pow(a * a / (r2 + a * a), p));
      if (in && std::fabs(double(x - K.cx)) <= fw) sum += v;
    }
    sums[y] = sum;
  });
  double sum = 0;
  for (double v : sums) sum += v;
  parallelFor(K.h, threads, [&](int y) {
    for (size_t i = size_t(y) * K.w; i < size_t(y + 1) * K.w; ++i)
      for (int c = 0; c < 3; ++c) K.a[i * 3 + c] += float(S.veilGain * g[i] / sum);
  });
}

}  // namespace glc
