// A small threaded 2-D FFT (mixed radix 2/3/4/5, float) and the RGB convolution the source
// scatter uses per pixel. No dependency, so the plugin builds the same everywhere.
#pragma once
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <complex>
#include <functional>
#include <thread>
#include <vector>

namespace glc {
typedef std::complex<float> cf;

// GHOSTLIGHT_TIMING=1 in the environment: each stage's time on stderr (Nuke's terminal)
struct Prof {
  static bool on() { static const bool v = std::getenv("GHOSTLIGHT_TIMING") != nullptr; return v && !quiet(); }
  static bool& quiet() { static thread_local bool q = false; return q; }      // set inside many small renders (anchor tasks)
  const char* what; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  explicit Prof(const char* w) : what(w) {}
  double ms() const { return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
  bool done = false;
  void stop() { if (!done && on()) std::fprintf(stderr, "GhostLight  %-34s %9.1f ms\n", what, ms()); done = true; }
  ~Prof() { stop(); }
};

inline void parallelFor(int n, int threads, const std::function<void(int)>& f) {
  threads = std::max(1, std::min(threads, n));
  std::atomic<int> next{0};
  auto w = [&]() { for (int i; (i = next++) < n;) f(i); };
  std::vector<std::thread> th;
  for (int i = 1; i < threads; ++i) th.emplace_back(w);
  w();
  for (auto& t : th) t.join();
}

// the next size of the form 2^a 3^b 5^c, even
inline int fftSize(int n) {
  for (int s = std::max(2, n);; ++s) {
    if (s & 1) continue;
    int k = s;
    for (int p : {2, 3, 5}) while (k % p == 0) k /= p;
    if (k == 1) return s;
  }
}

class FFT1 {
 public:
  explicit FFT1(int n) : n_(n), tw_(n) {
    for (int i = 0; i < n; ++i) tw_[i] = cf(float(std::cos(-2 * M_PI * i / n)), float(std::sin(-2 * M_PI * i / n)));
    int k = n;
    for (int p : {4, 2, 3, 5}) while (k % p == 0) { f_.push_back(p); k /= p; }
  }
  // Stockham, in place over a (scratch b); sign -1 forward, +1 inverse (unscaled)
  void run(cf* a, cf* b, bool inv) const {
    cf *x = a, *y = b;
    int m = n_, s = 1;                       // remaining length, stride
    for (int p : f_) {
      m /= p;
      for (int j = 0; j < m; ++j) {
        cf w[5];
        for (int q = 1; q < p; ++q) { w[q] = tw_[size_t(q) * j * s % n_]; if (inv) w[q] = std::conj(w[q]); }
        for (int k = 0; k < s; ++k) {
          cf t[5];
          for (int q = 0; q < p; ++q) t[q] = x[k + s * (j + m * q)];
          cf* o = y + k + s * p * j;
          if (p == 2) { o[0] = t[0] + t[1]; o[s] = mul(t[0] - t[1], w[1]); }
          else if (p == 4) {
            const cf c0 = t[0] + t[2], c1 = t[0] - t[2], c2 = t[1] + t[3], c3 = t[1] - t[3];
            const cf ic3 = inv ? cf(-c3.imag(), c3.real()) : cf(c3.imag(), -c3.real());
            o[0] = c0 + c2; o[s] = mul(c1 + ic3, w[1]); o[2 * s] = mul(c0 - c2, w[2]); o[3 * s] = mul(c1 - ic3, w[3]);
          } else {
            for (int r = 0; r < p; ++r) {
              cf sum = t[0];
              for (int q = 1; q < p; ++q) {
                const double an = (inv ? 2 : -2) * M_PI * ((q * r) % p) / p;
                sum += mul(t[q], cf(float(std::cos(an)), float(std::sin(an))));
              }
              o[r * s] = r ? mul(sum, w[r]) : sum;
            }
          }
        }
      }
      std::swap(x, y);
      s *= p;
    }
    if (x != a) std::copy(x, x + n_, a);
  }
 private:
  static cf mul(const cf& a, const cf& b) { return cf(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()); }
  int n_;
  std::vector<cf> tw_;
  std::vector<int> f_;
};

inline void fft2(std::vector<cf>& a, int W, int H, bool inv, int threads) {
  const FFT1 fx(W), fy(H);
  parallelFor(H, threads, [&](int y) { static thread_local std::vector<cf> s; s.resize(W); fx.run(&a[size_t(y) * W], s.data(), inv); });
  const int B = 16;
  parallelFor((W + B - 1) / B, threads, [&](int b) {
    static thread_local std::vector<cf> col, s;
    col.resize(H); s.resize(H);
    for (int x = b * B; x < std::min(W, (b + 1) * B); ++x) {
      for (int y = 0; y < H; ++y) col[y] = a[size_t(y) * W + x];
      fy.run(col.data(), s.data(), inv);
      for (int y = 0; y < H; ++y) a[size_t(y) * W + x] = col[y];
    }
  });
}

// A kernel's spectrum for frames of W x H, kept between frames.
struct KernelFFT {
  int W = 0, H = 0, w = 0, h = 0;           // frame, transform size
  std::vector<cf> k[3];
  bool ready() const { return !k[0].empty(); }
  void clear() { for (auto& v : k) std::vector<cf>().swap(v); W = H = w = h = 0; }
  // kernel RGB kw x kh with its centre at (cx, cy)
  void build(const std::vector<float>& a, int kw, int kh, int cx, int cy, int fw, int fh, int threads) {
    W = fw; H = fh;
    w = fftSize(fw + std::max(cx, kw - 1 - cx)); h = fftSize(fh + std::max(cy, kh - 1 - cy));
    for (int c = 0; c < 3; ++c) {
      k[c].assign(size_t(w) * h, cf(0, 0));
      for (int y = 0; y < kh; ++y) for (int x = 0; x < kw; ++x) {
        const int X = ((x - cx) % w + w) % w, Y = ((y - cy) % h + h) % h;
        k[c][size_t(Y) * w + X] += cf(a[(size_t(y) * kw + x) * 3 + c], 0);
      }
      fft2(k[c], w, h, false, threads);
    }
  }
  // out (W x H x 3) += src (W x H x 3) convolved with the kernel
  void apply(const std::vector<float>& src, std::vector<float>& out, int threads) const {
    std::vector<cf> t(size_t(w) * h);
    const float n = 1.0f / (float(w) * float(h));
    for (int c = 0; c < 3; ++c) {
      std::fill(t.begin(), t.end(), cf(0, 0));
      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) t[size_t(y) * w + x] = cf(src[(size_t(y) * W + x) * 3 + c], 0);
      fft2(t, w, h, false, threads);
      for (size_t i = 0; i < t.size(); ++i) t[i] = cf(t[i].real() * k[c][i].real() - t[i].imag() * k[c][i].imag(),
                                                      t[i].real() * k[c][i].imag() + t[i].imag() * k[c][i].real());
      fft2(t, w, h, true, threads);
      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) out[(size_t(y) * W + x) * 3 + c] += t[size_t(y) * w + x].real() * n;
    }
  }
};
}  // namespace glc
