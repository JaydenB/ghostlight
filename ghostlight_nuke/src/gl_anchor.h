// Per-pixel ghosts by anchors: an image operator built from exact renders (docs/per_pixel_options.md, option 2).
//
// A ghost of a light at y is nearly the same shape wherever y is, moved by a smooth map c_g(y). So, for each ghost g:
//   * on a grid of anchors y_k over the frame, render the ghost exactly for a point light at y_k (the GPU renderer, on a
//     canvas wider than the frame so nothing shifted in from outside is lost), and trace where it lands, c_g(y_k), and how
//     that moves with the light, A_k = dc/dy (an affine map, from traced ray centroids);
//   * give every source pixel smooth weights w_k(y) that sum to one over the anchors (tents);
//   * warp the anchor's share of the source through its affine map, s_k(z) = sum_y src(y) w_k(y) delta(z - c_k - A_k (y - y_k)),
//     and FFT-convolve it with that anchor's ghost.
// At an anchor it is the exact render; between anchors positions are right to first order and shapes are blended. The error
// shrinks as the anchors get denser (dev/overnight.py measures it against the every-pixel reference).
#pragma once
// (included by gl_frame.h inside namespace glc, after renderGhosts)

struct AnchorJob {
  Settings S;                          // the frame (W, H, halfX, iris, spectral, ghostGain)
  int across = 8;                      // anchors across the frame; down follows the aspect
  int rays = 160;
  float cellPx = 0;                    // GhostJob::cellPx
  bool gpu = true;
  const Backend* dev = nullptr;        // the backend (null: pick from gpu); the aperture belongs to it
  bool legacyCpu = false;
  const GpuAperture* aperture = nullptr;   // the near field for ALL the lens's ghosts (sliced per ghost here)
};

namespace anchor_detail {
// where ghost g lands (canvas px) and how much light it carries, for the tracer's light: a ray grid over the front element
inline bool centroid(Tracer& T, int g, double& vx, double& vy, double& e) {
  const int n = 24, li = T.nL / 2; double sx = 0, sy = 0, sw = 0; float o[10];
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const float u = ((i + 0.5f) / n * 2 - 1) * T.R0, v = ((j + 0.5f) / n * 2 - 1) * T.R0;
    if (u * u + v * v > T.R0 * T.R0) continue;
    if (!T.traceRay(T.gQ[g], T.gP[g], li, u, v, T.tX, T.tY, 1, o) || !(o[2] > 0)) continue;
    sx += double(o[0]) * o[2]; sy += double(o[1]) * o[2]; sw += o[2];
  }
  if (!(sw > 0)) return false;
  vx = T.toPxX(float(sx / sw)); vy = T.toPxY(float(sy / sw)); e = sw;
  return true;
}
// a power-of-2-or-3 FFT size, so GPU plans and graphs are reused
inline int roundSize(int n) {
  static const int s[] = {128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384};
  for (int v : s) if (v >= n) return v;
  return fftSize(n);
}
}  // namespace anchor_detail

// out (W x H x 3) += the ghosts of every pixel of src (W x H x 3, the masked, thresholded, gained source)
inline bool renderGhostsAnchored(const LensData& L, const AnchorJob& J, const std::vector<float>& src, std::vector<float>& out, std::string& err,
                                 std::string& used, const std::function<bool()>& aborted = nullptr, int* tasksDone = nullptr) {
  using namespace anchor_detail;
  const Settings& S = J.S;
  const int W = S.W, H = S.H, threads = S.threads > 0 ? S.threads : std::max(1u, std::thread::hardware_concurrency());
  const int ax = std::max(2, J.across), ay = std::max(2, int(std::lround(double(ax - 1) * H / W)) + 1);
  const double sx = double(W) / (ax - 1), sy = double(H) / (ay - 1);
  // the anchors' shares of the source (tents), and which anchors have any light
  std::vector<double> share(size_t(ax) * ay, 0.0);
  {
    std::vector<std::vector<double>> part(H, std::vector<double>(size_t(ax) * ay, 0.0));
    parallelFor(H, threads, [&](int y) {
      const double v = (y + 0.5) / sy; const int j = std::min(ay - 2, int(v)); const double fy = v - j;
      for (int x = 0; x < W; ++x) {
        const float* p = &src[(size_t(y) * W + x) * 3]; const double e = double(p[0]) + p[1] + p[2];
        if (!(e > 0)) continue;
        const double u = (x + 0.5) / sx; const int i = std::min(ax - 2, int(u)); const double fx = u - i;
        part[y][size_t(j) * ax + i] += e * (1 - fx) * (1 - fy); part[y][size_t(j) * ax + i + 1] += e * fx * (1 - fy);
        part[y][size_t(j + 1) * ax + i] += e * (1 - fx) * fy; part[y][size_t(j + 1) * ax + i + 1] += e * fx * fy;
      }
    });
    for (auto& r : part) for (size_t k = 0; k < r.size(); ++k) share[k] += r[k];
  }
  // the canvas: the frame plus a margin, the same field of view per pixel
  const int m = int(std::ceil(0.12 * std::max(W, H)));
  const int Wc = W + 2 * m, Hc = H + 2 * m;
  Settings Sc = S; Sc.W = Wc; Sc.H = Hc; Sc.halfX = S.halfX * float(Wc) / W;
  Sc.halfYOverride = (S.halfYOverride > 0 ? S.halfYOverride : S.halfX * float(H) / W) * float(Hc) / H;
  Sc.lightSizeDeg = 0; Sc.aimMode = 0;
  const SpectralTable& sp = spectralTable(S.space, std::max(3, std::min(S.nL, ML)));
  Tracer T0; fillCommon(T0, L, sp, Sc);
  setHood(T0, S.hood, S.hoodDepth, S.hoodClearDeg, S.halfX, S.halfYOverride > 0 ? S.halfYOverride : S.halfX * float(H) / W);   // the hood fits the frame, not the canvas
  const int nG = T0.nG;
  if (!nG) return true;
  // A fine grid (4 x the anchors) of every ghost's position c_g(y) and brightness r_g(y) = its light over the direct beam's:
  // positions and brightness come from here everywhere, the anchors only give the ghosts' shapes.
  const int Fm = 4, fx = Fm * (ax - 1) + 1, fy = Fm * (ay - 1) + 1;
  const double fsx = sx / Fm, fsy = sy / Fm;
  struct Node { float cx = 0, cy = 0, r = 0; bool ok = false; };
  std::vector<Node> fine(size_t(fx) * fy * nG);
  parallelFor(fx * fy, threads, [&](int k) {
    const int a = k % fx, b = k / fx;
    Tracer T = T0; T.lightX = float(a * fsx + m); T.lightY = float(b * fsy + m); T.init();
    const double ed = T.directEnergy(T.nL / 2);
    if (!(ed > 0)) return;
    for (int g = 0; g < nG; ++g) {
      double cx, cy, e;
      if (!centroid(T, g, cx, cy, e)) continue;
      Node& N = fine[size_t(k) * nG + g]; N.cx = float(cx); N.cy = float(cy); N.r = float(e / ed); N.ok = true;
    }
  });
  auto node = [&](int a, int b, int g) -> const Node& { return fine[(size_t(b) * fx + a) * nG + g]; };
  // the anchors are every Fm-th node
  struct Map { bool ok = false; double cx = 0, cy = 0, e = 0; };
  std::vector<Map> maps(size_t(ax) * ay * nG);
  for (int k = 0; k < ax * ay; ++k) for (int g = 0; g < nG; ++g) {
    const Node& N = node((k % ax) * Fm, (k / ax) * Fm, g);
    if (N.ok && share[k] > 0) maps[size_t(k) * nG + g] = Map{true, N.cx, N.cy, N.r};
  }
  // the tasks: (anchor, ghost) pairs with light, brightest first; dim ones dropped (under 1e-5 of the brightest)
  struct Task { int k, g; double w; };
  std::vector<Task> tasks;
  double top = 0;
  for (int k = 0; k < ax * ay; ++k) for (int g = 0; g < nG; ++g) { const Map& M = maps[size_t(k) * nG + g]; if (M.ok) top = std::max(top, M.e * share[k]); }
  for (int k = 0; k < ax * ay; ++k) for (int g = 0; g < nG; ++g) { const Map& M = maps[size_t(k) * nG + g]; if (M.ok && M.e * share[k] > 1e-5 * top) tasks.push_back({k, g, M.e * share[k]}); }
  std::sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return a.w > b.w; });
  // per worker, a canvas to add into
  const int nw = std::min(threads, std::max(1, int(tasks.size())));
  std::vector<std::vector<float>> acc(nw, std::vector<float>(size_t(Wc) * Hc * 3, 0.0f));
  std::atomic<int> next{0}, done{0}; std::atomic<bool> stop{false}; std::mutex emsg;
  std::string gname;
  const Backend* dev = J.legacyCpu ? nullptr : J.dev ? J.dev : &pickDevice(J.gpu, gname);
  if (dev) dev->available(gname);
  const bool gpu = dev && !dev->cpu;
  used = dev ? gname : "CPU (reference renderer)";
  auto worker = [&](int wi) {
    const bool wasQuiet = Prof::quiet(); Prof::quiet() = true;       // thousands of small renders: their times are not printed
    struct Restore { bool v; ~Restore() { Prof::quiet() = v; } } restore{wasQuiet};
    std::vector<float>& A = acc[wi];
    for (;;) {
      const int t = next++;
      if (t >= int(tasks.size()) || stop) return;
      if (aborted && aborted()) { stop = true; return; }
      const Task& task = tasks[t];
      const int i = task.k % ax, j = task.k / ax, g = task.g;
      const Map& M = maps[size_t(task.k) * nG + g];
      // 1. this ghost alone, for a unit white light at the anchor, on the canvas
      LensData Lg = L; Lg.q = {L.q[g]}; Lg.p = {L.p[g]}; Lg.share = {L.share[g]};
      GhostJob G; G.S = Sc; G.S.maxGhosts = 1; G.gpu = J.gpu; G.dev = dev; G.legacyCpu = J.legacyCpu; G.rays = J.rays; G.cellPx = J.cellPx; G.scale = 1;
      Light l; l.x = float(i * sx + m); l.y = float(j * sy + m); l.rgb[0] = l.rgb[1] = l.rgb[2] = 1.0f; G.lights = {l};
      GpuAperture apg;
      if (J.aperture && J.aperture->impl) {           // this ghost's rows of the near-field slice table
        apg = *J.aperture; const int nL = T0.nL;
        apg.slices.assign(size_t(3) * nL, 0.0f);
        for (int c = 0; c < 3; ++c) for (int q = 0; q < nL; ++q) apg.slices[size_t(c) * nL + q] = J.aperture->slices[(size_t(g) * 3 + c) * nL + q];
        G.aperture = &apg;
      }
      std::vector<float> psf(size_t(Wc) * Hc * 3, 0.0f);
      AimTable none; std::string e2, u2;
      if (!renderGhosts(Lg, G, none, psf, e2, u2, aborted)) { std::lock_guard<std::mutex> lk(emsg); err = e2; stop = true; return; }
      // 2. its bounding box, and the kernel centred on the traced centroid (index space = canvas px - 0.5)
      float pk = 0; for (float v : psf) pk = std::max(pk, v);
      if (!(pk > 0)) { ++done; continue; }
      int bx0 = Wc, by0 = Hc, bx1 = -1, by1 = -1;
      for (int y = 0; y < Hc; ++y) for (int x = 0; x < Wc; ++x) {
        const float* p = &psf[(size_t(y) * Wc + x) * 3];
        if (p[0] + p[1] + p[2] > 1e-7f * pk) { bx0 = std::min(bx0, x); bx1 = std::max(bx1, x); by0 = std::min(by0, y); by1 = std::max(by1, y); }
      }
      const int ccx = int(std::lround(M.cx - 0.5)), ccy = int(std::lround(M.cy - 0.5));
      const double ox = (M.cx - 0.5) - ccx, oy = (M.cy - 0.5) - ccy;    // what the rounding moved
      // the kernel must contain its centre
      bx0 = std::min(bx0, ccx); bx1 = std::max(bx1, ccx); by0 = std::min(by0, ccy); by1 = std::max(by1, ccy);
      Kernel K; K.w = bx1 - bx0 + 1; K.h = by1 - by0 + 1; K.cx = ccx - bx0; K.cy = ccy - by0; K.a.resize(size_t(K.w) * K.h * 3);
      for (int y = 0; y < K.h; ++y) {                  // the centre may lie off the canvas: copy what is on it
        const int Y2 = y + by0; if (Y2 < 0 || Y2 >= Hc) continue;
        const int xa = std::max(0, bx0), xb = std::min(Wc - 1, bx1);
        if (xa <= xb) std::memcpy(&K.a[(size_t(y) * K.w + (xa - bx0)) * 3], &psf[(size_t(Y2) * Wc + xa) * 3], size_t(xb - xa + 1) * 3 * sizeof(float));
      }
      std::vector<float>().swap(psf);
      // 3. the anchor's share of the source, warped by the affine map: tent support [i-1, i+1] x [j-1, j+1]
      const double X = i * sx, Y = j * sy;
      const int x0 = std::max(0, int(std::floor(X - sx))), x1 = std::min(W - 1, int(std::ceil(X + sx))), y0 = std::max(0, int(std::floor(Y - sy))), y1 = std::min(H - 1, int(std::ceil(Y + sy)));
      // the fine map at a source position: centroid (canvas px) and brightness; false where no corner has the ghost
      auto at = [&](double vx, double vy, double& zx, double& zy, double& r) {
        const double u = std::min(double(fx - 1), std::max(0.0, vx / fsx)), v = std::min(double(fy - 1), std::max(0.0, vy / fsy));
        const int a0 = std::min(fx - 2, int(u)), b0 = std::min(fy - 2, int(v)); const double ux = u - a0, vy2 = v - b0;
        double wsum = 0, px = 0, py = 0; r = 0;
        for (int q = 0; q < 4; ++q) {
          const Node& N = node(a0 + (q & 1), b0 + (q >> 1), g); const double w = ((q & 1) ? ux : 1 - ux) * ((q >> 1) ? vy2 : 1 - vy2);
          r += w * N.r;
          if (N.ok) { px += w * N.cx; py += w * N.cy; wsum += w; }
        }
        if (!(wsum > 1e-9)) return false;
        zx = px / wsum - 0.5 - ox; zy = py / wsum - 0.5 - oy;          // index space, the kernel's rounding taken out
        return true;
      };
      // how much the map stretches here (sub-samples, so it leaves no gaps), and the warped share's bounds
      double stretch = 1;
      { double z0x, z0y, z1x, z1y, z2x, z2y, rr;
        if (at(X, Y, z0x, z0y, rr) && at(X + fsx, Y, z1x, z1y, rr) && at(X, Y + fsy, z2x, z2y, rr))
          stretch = std::max(std::hypot(z1x - z0x, z1y - z0y) / fsx, std::hypot(z2x - z0x, z2y - z0y) / fsy); }
      const int ss = std::max(1, std::min(8, int(std::ceil(stretch))));
      double zx0 = 1e30, zx1 = -1e30, zy0 = 1e30, zy1 = -1e30;
      for (int b = 0; b <= 8; ++b) for (int a = 0; a <= 8; ++a) {
        double zx, zy, rr;
        if (!at(x0 + (x1 + 1 - x0) * a / 8.0, y0 + (y1 + 1 - y0) * b / 8.0, zx, zy, rr)) continue;
        zx0 = std::min(zx0, zx); zx1 = std::max(zx1, zx); zy0 = std::min(zy0, zy); zy1 = std::max(zy1, zy);
      }
      if (zx0 > zx1) { ++done; continue; }
      const int pad = int(std::ceil(stretch)) + 2;
      const int sx0 = int(std::floor(zx0)) - pad, sx1 = int(std::ceil(zx1)) + pad, sy0 = int(std::floor(zy0)) - pad, sy1 = int(std::ceil(zy1)) + pad;
      // the buffer: the warped share plus the kernel's reach, sized for reusable FFTs
      const int needW = (sx1 - sx0 + 1) + K.w, needH = (sy1 - sy0 + 1) + K.h;
      const int fw = roundSize(needW + std::max(K.cx, K.w - 1 - K.cx)) - std::max(K.cx, K.w - 1 - K.cx), fh = roundSize(needH + std::max(K.cy, K.h - 1 - K.cy)) - std::max(K.cy, K.h - 1 - K.cy);
      const int Bx = sx0 - K.cx, By = sy0 - K.cy;                         // the buffer's origin in index space
      std::vector<float> s(size_t(fw) * fh * 3, 0.0f), o(size_t(fw) * fh * 3, 0.0f);
      for (int y = y0; y <= y1; ++y) {
        const double wy = std::max(0.0, 1 - std::fabs((y + 0.5 - Y) / sy));
        if (wy <= 0) continue;
        for (int x = x0; x <= x1; ++x) {
          const float* p = &src[(size_t(y) * W + x) * 3];
          if (!(p[0] + p[1] + p[2] > 0)) continue;
          const double wk = wy * std::max(0.0, 1 - std::fabs((x + 0.5 - X) / sx));
          if (wk <= 0) continue;
          // the anchors' shapes carry their own brightness: scale to this pixel's, D = the tents' blend of the anchors'
          const double u = (x + 0.5) / sx, v = (y + 0.5) / sy; const int ci = std::min(ax - 2, int(u)), cj = std::min(ay - 2, int(v));
          const double cfx = u - ci, cfy = v - cj; double D = 0;
          for (int q = 0; q < 4; ++q) {
            const Map& Mq = maps[size_t((cj + (q >> 1)) * ax + ci + (q & 1)) * nG + g];
            if (Mq.ok) D += ((q & 1) ? cfx : 1 - cfx) * ((q >> 1) ? cfy : 1 - cfy) * Mq.e;
          }
          if (!(D > 0)) continue;
          for (int b = 0; b < ss; ++b) for (int a = 0; a < ss; ++a) {
            double zx, zy, r;
            if (!at(x + (a + 0.5) / ss, y + (b + 0.5) / ss, zx, zy, r) || !(r > 0)) continue;
            const double sub = wk * r / D / (ss * ss);
            const double qx = zx - Bx, qy = zy - By; const int ix = int(std::floor(qx)), iy = int(std::floor(qy));
            if (ix < 0 || iy < 0 || ix + 1 >= fw || iy + 1 >= fh) continue;
            const double fx = qx - ix, fy = qy - iy;
            for (int q = 0; q < 4; ++q) {
              const double wt = sub * ((q & 1) ? fx : 1 - fx) * ((q >> 1) ? fy : 1 - fy);
              float* d = &s[(size_t(iy + (q >> 1)) * fw + ix + (q & 1)) * 3];
              d[0] += float(p[0] * wt); d[1] += float(p[1] * wt); d[2] += float(p[2] * wt);
            }
          }
        }
      }
      // 4. convolve, add to the canvas
      bool ok = false;
      if (gpu) { GpuKernel gk; std::string e3; ok = dev->kernel(K, fw, fh, gk, e3) && dev->convolve(gk, s, o, e3); }
      if (!ok) { std::fill(o.begin(), o.end(), 0.0f); KernelFFT f; f.build(K.a, K.w, K.h, K.cx, K.cy, fw, fh, 1); f.apply(s, o, 1); }
      for (int y = 0; y < fh; ++y) {
        const int Y2 = By + y; if (Y2 < 0 || Y2 >= Hc) continue;
        for (int x = 0; x < fw; ++x) {
          const int X2 = Bx + x; if (X2 < 0 || X2 >= Wc) continue;
          const float* q = &o[(size_t(y) * fw + x) * 3]; float* d = &A[(size_t(Y2) * Wc + X2) * 3];
          d[0] += std::max(0.0f, q[0]); d[1] += std::max(0.0f, q[1]); d[2] += std::max(0.0f, q[2]);
        }
      }
      ++done;
    }
  };
  std::vector<std::thread> th;
  for (int i = 1; i < nw; ++i) th.emplace_back(worker, i);
  worker(0);
  for (auto& t : th) t.join();
  if (tasksDone) *tasksDone = done;
  if (stop) { if (err.empty()) err = "aborted"; return false; }
  // the frame out of the canvas
  parallelFor(H, threads, [&](int y) {
    for (int x = 0; x < W; ++x) for (int c = 0; c < 3; ++c) {
      float v = 0; for (auto& a : acc) v += a[(size_t(y + m) * Wc + x + m) * 3 + c];
      out[(size_t(y) * W + x) * 3 + c] += v;
    }
  });
  return true;
}


