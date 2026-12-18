// The GPU backend for NVIDIA (Linux, Windows): ghosts, the near field, FFTs and the per-pixel convolution. CUDA + cuFFT.
// The same algorithms as gl_metal.mm, with the rasteriser in software:
//
//  probe   per (light, ghost): where its rays survive on the front element
//  trace   per (light, ghost, wavelength): an N x N ray mesh over that box
//  raster  every mesh cell as two triangles, light per pixel = the triangle's share of the pupil over its area in pixels;
//          rims and iris cut per pixel from interpolated margins and stop coordinates (or the near-field aperture);
//          triangles over 256 px are drawn by a block of their own
//  splat   cells too small or thin to draw, sub-sampled and deposited bilinearly; cells with a ray that died inside the
//          lens are re-traced with real rays
//
// Built with -DGL_CUDA_EMU it compiles as plain C++ (C++20) against src/gl_cuda_emu.h (launches, atomics and cuFFT on CPU
// threads), in namespace glc::cpu: that is the CPU renderer (src/gl_cpu.cpp), and how the CUDA code is tested on a Mac.
#ifdef GL_CUDA_EMU
#include "gl_cuda_emu.h"
#else
#include <cuda_runtime.h>
#include <cufft.h>
#define GL_LAUNCH(k, grid, block, ...) k<<<(grid), (block)>>>(__VA_ARGS__)
#endif
#include "gl_gpu.h"
#include "gl_fft.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#define GL_HD __host__ __device__
#ifndef GL_BIG_PX
#define GL_BIG_PX 256         // triangles over this many pixels get a block of their own
#endif

// (tests: -DGL_CUDA_EMU_AS_GPU puts the emulated build in glc itself, standing in for the GPU backend)
#if defined(GL_CUDA_EMU) && !defined(GL_CUDA_EMU_AS_GPU)
#define GL_CPU_NS 1
#endif
namespace glc {
#ifdef GL_CPU_NS
namespace cpu {
using namespace ::glemu;
const char* gpuBackend() { return "CPU"; }
#elif defined(GL_CUDA_EMU)
using namespace ::glemu;
const char* gpuBackend() { return "CUDA (emulated on the CPU)"; }
#else
const char* gpuBackend() { return "CUDA"; }
#endif

namespace cu {

// the head of glc::Tracer, field for field (gl_core.h)
struct GP {
  int nS, stopIdx, nL, nG;
  float sZ[64], sR[64], sK[64], sT[512]; int sForm[64]; float sRoll[64], sSA[64];
  int sCoat[64], sLayers[64]; float sTint[192], sStrength[64];
  float coatR[8064];                                   // MCT x NCL x NCS (gl_coating.h)
  float sN[4096]; float lam[64]; float cmf[192]; int gQ[2048], gP[2048];
  int blades; float irisRot, fnoOpen, fno; int clearStop;
  float halfX, halfY, fmtW, fmtH, lightX, lightY, efl, mEP; int aimMode; float aimTX, aimTY, lightSize; int smoothSpec;
  float bladeCurve; int bladeWear; float bladeDA[16], bladeDR[16];
  float tX, tY, irisSemi, irisClear, R0; float pbox[4];
  float sensorDz, sensorDzX;
  int hoodType; float hoodL, hoodX, hoodY;              // a hood or matte box (gl_core.h setHood)
  float mR[64]; float mLobe; int mLobeN; float mSlope[32]; float mTex; int mSeed; float mThick, mPlate, mFacet[384];   // metal aperture rings (gl_rings.h)
  float lightDist;                                      // a light at a distance, mm (0: infinity)
  float padF[1];
  // the math the generated optics calls, in float
  GL_HD static float sqrt(float x) { return ::sqrtf(x); }
  GL_HD static float sin(float x) { return ::sinf(x); }
  GL_HD static float cos(float x) { return ::cosf(x); }
  GL_HD static float tan(float x) { return ::tanf(x); }
  GL_HD static float asin(float x) { return ::asinf(x); }
  GL_HD static float acos(float x) { return ::acosf(x); }
  GL_HD static float atan(float x) { return ::atanf(x); }
  GL_HD static float atan2(float y, float x) { return ::atan2f(y, x); }
  GL_HD static float floor(float x) { return ::floorf(x); }
  GL_HD static float ceil(float x) { return ::ceilf(x); }
  GL_HD static float log(float x) { return ::logf(x); }
  GL_HD static float exp(float x) { return ::expf(x); }
  GL_HD static float pow(float x, float y) { return ::powf(x, y); }
  GL_HD static float fabs(float x) { return ::fabsf(x); }
  GL_HD static float min(float a, float b) { return a < b ? a : b; }
  GL_HD static float max(float a, float b) { return a > b ? a : b; }
  GL_HD static int min(int a, int b) { return a < b ? a : b; }
  GL_HD static int max(int a, int b) { return a > b ? a : b; }
  GL_HD static float clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
#include "gen/gl_trace_cuda.inc"
};

struct Light { float tx, ty, r, g, b, pad; };
struct Job { int N, nGhosts, nLam, W, H, probe; float minCell; int fx; };
struct Vtx { float x, y, w, m; float s[6]; float im; };      // pixel, weight, rim margin (mm), stop crossings, iris margin
struct V2 { float x, y; };
// the near-field stack: slices x mip levels of n x n floats, flat
struct Ap { const float* tex; const long long* off; const float* slices; int n, nSlices, levels; float ext, ringing; };

GL_HD inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
GL_HD inline float mixf(float a, float b, float t) { return a + (b - a) * t; }
GL_HD inline int crossings(const GP& P, int g) { return P.stopCrossings(P.gQ[g], P.gP[g]); }
GL_HD inline bool metal(const GP& P, int g) { return P.metalCrossing(P.gQ[g], P.gP[g]) >= 0; }   // a path off the aperture rings

__device__ inline float texLevel(const Ap& A, int slice, int lev, float u, float v) {
  const int n = A.n >> lev;
  const float* t = A.tex + A.off[slice * A.levels + lev];
  const float x = u * n - 0.5f, y = v * n - 0.5f;
  const int i = int(floorf(x)), j = int(floorf(y));
  const float fx = x - float(i), fy = y - float(j);
  float s = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const int X = i + (k & 1), Y = j + (k >> 1);
    if (X < 0 || Y < 0 || X >= n || Y >= n) continue;          // clamp to zero
    s += t[size_t(Y) * n + X] * ((k & 1) ? fx : 1.0f - fx) * ((k >> 1) ? fy : 1.0f - fy);
  }
  return s;
}
__device__ inline float texSample(const Ap& A, int slice, float u, float v, float lod) {
  lod = clampf(lod, 0.0f, float(A.levels - 1));
  const int l0 = int(lod);
  const float a = texLevel(A, slice, l0, u, v);
  if (l0 + 1 >= A.levels || lod - float(l0) <= 0.0f) return a;
  return mixf(a, texLevel(A, slice, l0 + 1, u, v), lod - float(l0));
}
// the aperture as this ghost, at this wavelength, sees it (slice 0: the plain aperture); lod from the stop's gradient
__device__ inline float apAt(const Ap& A, float sx, float sy, float sl, float lod) {
  const float u = sx / (2.0f * A.ext) + 0.5f, v = sy / (2.0f * A.ext) + 0.5f;
  const float plain = (A.ringing != 1.0f || sl < 1.0f) ? texSample(A, 0, u, v, lod) : 0.0f;
  if (A.ringing <= 0.0f || sl < 1.0f) return plain;
  const int i = int(sl);
  const float a = texSample(A, i, u, v, lod), b = texSample(A, min(i + 1, A.nSlices - 1), u, v, lod);
  return fmaxf(0.0f, mixf(plain, mixf(a, b, sl - float(i)), A.ringing));   // (above 1: the fringes exaggerated, never below 0)
}

// ---------------------------------------------------------------------------- probe and trace
// list == nullptr: every (light, ghost), over the launch disc. Else the second look (gl_gpu.h): the ghosts of `list`,
// each over its own box (box[r * 4], mm); the answers go to ib[r * 8].
__global__ void probeK(const GP* __restrict__ PP, const Light* __restrict__ L, Job J, size_t total, const float* __restrict__ box,
                       const int* __restrict__ list, int* __restrict__ ib) {
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= total) return;
  const GP& P = *PP;
  const int n = J.probe, per = n * n * 2, r = int(id / size_t(per)), k = int(id - size_t(r) * per), sg = list ? list[r] : r;
  const int s = sg / J.nGhosts, g = sg - s * J.nGhosts, li = k / (n * n), q = k - li * n * n, i = q % n, j = q / n;
  float ux = (float(i) + 0.5f) / float(n), uy = (float(j) + 0.5f) / float(n);
  if (list) { const float* b = box + size_t(r) * 4; ux = b[0] + ux * (b[2] - b[0]); uy = b[1] + uy * (b[3] - b[1]); }
  else {
    ux = ux * 2.0f - 1.0f; uy = uy * 2.0f - 1.0f;
    if (ux * ux + uy * uy > 1.0f) return;
    ux *= P.R0; uy *= P.R0;
  }
  float o[10];
  if (P.traceRay(P.gQ[g], P.pathP(g, s), li == 0 ? 0 : P.nL - 1, ux, uy, L[s].tx, L[s].ty, 6, o) == 0 || o[2] <= 0.0f) return;
  const float ir2 = P.irisSemi * P.irisSemi * (J.fx ? 1.3f : 1.0f);     // diffraction reaches a little past the edge
  const int mc = P.metalCrossing(P.gQ[g], P.gP[g]);
  for (int c = 0; c < int(o[3]); c++) {
    if (c == mc) { if (P.crossMargin(P.gQ[g], P.gP[g], c, o[4 + 2 * c], o[5 + 2 * c]) < -0.1f * P.sSA[P.stopIdx]) return; }   // (a probe's width past the metal's edge)
    else if (o[4 + 2 * c] * o[4 + 2 * c] + o[5 + 2 * c] * o[5 + 2 * c] > ir2) return;
  }
  atomicMin(&ib[r * 8], i); atomicMin(&ib[r * 8 + 1], j);
  atomicMax(&ib[r * 8 + 2], i); atomicMax(&ib[r * 8 + 3], j);
  // and where it lands: its size in pixels sets its mesh
  const int px = int(clampf(P.toPxX(o[0]), -1.0e7f, 1.0e7f)), py = int(clampf(P.toPxY(o[1]), -1.0e7f, 1.0e7f));
  atomicMin(&ib[r * 8 + 4], px); atomicMin(&ib[r * 8 + 5], py);
  atomicMax(&ib[r * 8 + 6], px); atomicMax(&ib[r * 8 + 7], py);
}

__global__ void traceK(const GP* __restrict__ PP, const Light* __restrict__ L, Job J, size_t total, const float* __restrict__ box,
                       const int* __restrict__ list, Vtx* __restrict__ V) {
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= total) return;
  const GP& P = *PP;
  const int nn = J.N * J.N, inst = int(id / size_t(nn)), v = int(id - size_t(inst) * nn);
  const int li = inst / J.nLam, l = inst - li * J.nLam, sg = list[li], s = sg / J.nGhosts, g = sg - s * J.nGhosts;
  const float* b = box + size_t(sg) * 4;
  Vtx o; o.x = 1e30f; o.y = 1e30f; o.w = 0.0f; o.m = -1e20f; o.im = -1e20f;
  for (int i = 0; i < 6; i++) o.s[i] = 0.0f;
  if (b[0] <= b[2]) {
    const float ux = b[0] + (b[2] - b[0]) * float(v % J.N) / float(J.N - 1), uy = b[1] + (b[3] - b[1]) * float(v / J.N) / float(J.N - 1);
    float r[10];
    if (P.traceRay(P.gQ[g], P.pathP(g, s), l, ux, uy, L[s].tx, L[s].ty, 7, r) == 1) {
      o.x = P.toPxX(r[0]); o.y = P.toPxY(r[1]); o.w = r[2]; o.m = r[3];
      for (int i = 0; i < 6; i++) o.s[i] = r[4 + i];
      o.im = P.irisMargin(r[4], r[5]);
      if (metal(P, g)) o.im = fminf(P.crossMargin(P.gQ[g], P.gP[g], 0, r[4], r[5]), P.crossMargin(P.gQ[g], P.gP[g], 1, r[6], r[7]));
      else if (crossings(P, g) == 3) o.im = fminf(o.im, fminf(P.irisMargin(r[6], r[7]), P.irisMargin(r[8], r[9])));
    }
  }
  V[id] = o;
}

GL_HD inline void cellSize(const Vtx& a, const Vtx& b, const Vtx& c, const Vtx& d, float& ls, float& lt) {
  ls = fmaxf(hypotf(b.x - a.x, b.y - a.y), hypotf(d.x - c.x, d.y - c.y));
  lt = fmaxf(hypotf(c.x - a.x, c.y - a.y), hypotf(d.x - b.x, d.y - b.y));
}
// cells the rasteriser would miss or alias go to the splat pass
GL_HD inline bool smallCell(const Vtx& a, const Vtx& b, const Vtx& c, const Vtx& d, float minCell) {
  float ls, lt; cellSize(a, b, c, d, ls, lt);
  const float area = 0.5f * fabsf((d.x - a.x) * (c.y - b.y) - (d.y - a.y) * (c.x - b.x));
  return area < minCell * fmaxf(fmaxf(ls, lt), 1.0f);
}

// ---------------------------------------------------------------------------- the software rasteriser
struct Tri {                    // one triangle, ready to draw
  float x[3], y[3];             // pixels
  float w[3], m[3], s[3][6];
  float dens, col[3];
  int ns, whole, g, l, pp;
};
struct BigTri { int inst, cell, t; };

// corners of triangle t of cell (ci, cj): {0,1,2} and {1,3,2} of a, a+1, a+N, a+N+1
__device__ inline bool makeTri(const GP& P, const Light* L, const Job& J, const float* box, const int* list, const Vtx* B, int inst, int cell, int t, Tri& T) {
  const int nc = J.N - 1, ci = cell / nc, cj = cell - ci * nc, a = ci * J.N + cj;
  const int li = inst / J.nLam, l = inst - li * J.nLam, sg = list[li], s = sg / J.nGhosts, g = sg - s * J.nGhosts;
  const Vtx &A = B[a], &C = B[a + 1], &D = B[a + J.N], &E = B[a + J.N + 1];
  if (fmaxf(fmaxf(A.x, C.x), fmaxf(D.x, E.x)) > 1e29f) return false;                 // the splat pass re-traces these
  if (fmaxf(fmaxf(A.m, C.m), fmaxf(D.m, E.m)) < 0.0f) return false;
  if (smallCell(A, C, D, E, J.minCell)) return false;
  const int cor[2][3] = {{0, 1, 2}, {1, 3, 2}};
  const float* b = box + size_t(sg) * 4;
  for (int k = 0; k < 3; ++k) {
    const int c = cor[t][k];
    const Vtx& v = B[a + (c & 1) + (c >> 1) * J.N];
    T.x[k] = v.x; T.y[k] = v.y; T.w[k] = v.w; T.m[k] = v.m;
    for (int i = 0; i < 6; ++i) T.s[k][i] = v.s[i];
  }
  const float ar = 0.5f * fabsf((T.x[1] - T.x[0]) * (T.y[2] - T.y[0]) - (T.y[1] - T.y[0]) * (T.x[2] - T.x[0]));
  const float cu = 0.5f * (b[2] - b[0]) * (b[3] - b[1]) / float((J.N - 1) * (J.N - 1));
  T.dens = ar > 0.02f ? cu / ar / (3.14159265f * P.R0 * P.R0) : 0.0f;
  if (T.dens <= 0.0f) return false;
  T.col[0] = P.cmf[l * 3] * L[s].r; T.col[1] = P.cmf[l * 3 + 1] * L[s].g; T.col[2] = P.cmf[l * 3 + 2] * L[s].b;
  float mi = fminf(fminf(A.m, C.m), fminf(D.m, E.m));
  if (!J.fx) mi = fminf(mi, fminf(fminf(A.im, C.im), fminf(D.im, E.im)));
  T.whole = mi > 0.02f && !metal(P, g) ? 1 : 0;      // rims and iris are convex: a cell whose corners are all inside is inside (metal is shaded point by point)
  T.ns = crossings(P, g); T.g = g; T.l = l; T.pp = P.pathP(g, s);
  return true;
}

// pixel (px, py) of triangle T, if its centre is inside (shared edges counted once: the top-left rule)
__device__ inline void shadePixel(const GP& P, const Job& J, const Ap& A, const Tri& T, int px, int py, float* acc) {
  const float x = float(px) + 0.5f, y = float(py) + 0.5f;
  float x0 = T.x[0], y0 = T.y[0], x1 = T.x[1], y1 = T.y[1], x2 = T.x[2], y2 = T.y[2];
  int i1 = 1, i2 = 2;
  float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
  if (area < 0) { float tx = x1, ty = y1; x1 = x2; y1 = y2; x2 = tx; y2 = ty; i1 = 2; i2 = 1; area = -area; }
  if (area <= 0) return;
  auto edge = [](float ax, float ay, float bx, float by, float px_, float py_) { return (bx - ax) * (py_ - ay) - (by - ay) * (px_ - ax); };
  auto topLeft = [](float ax, float ay, float bx, float by) { return (ay == by && bx < ax) || (by < ay); };   // y runs down
  const float e0 = edge(x1, y1, x2, y2, x, y), e1 = edge(x2, y2, x0, y0, x, y), e2 = edge(x0, y0, x1, y1, x, y);
  if (e0 < 0 || e1 < 0 || e2 < 0) return;
  if ((e0 == 0 && !topLeft(x1, y1, x2, y2)) || (e1 == 0 && !topLeft(x2, y2, x0, y0)) || (e2 == 0 && !topLeft(x0, y0, x1, y1))) return;
  const float b0 = e0 / area, b1 = e1 / area, b2 = e2 / area;        // weights of vertex 0, i1, i2
  // an attribute and its (constant) screen gradient
  auto attr = [&](float a0, float a1, float a2, float& v, float& gx, float& gy) {
    v = b0 * a0 + b1 * a1 + b2 * a2;
    gx = ((a1 - a0) * (y2 - y0) - (a2 - a0) * (y1 - y0)) / area;
    gy = ((a2 - a0) * (x1 - x0) - (a1 - a0) * (x2 - x0)) / area;
  };
  float v, gx, gy;
  float cov = 1.0f;
  if (!T.whole) { attr(T.m[0], T.m[i1], T.m[i2], v, gx, gy); cov = clampf(v / fmaxf(fabsf(gx) + fabsf(gy), 1e-9f) + 0.5f, 0.0f, 1.0f); }
  if (cov <= 0.0f) return;
  if (J.fx || !T.whole) {
    for (int c = 0; c < T.ns && cov > 0.0f; ++c) {
      float sx, sxx, sxy, sy, syx, syy;
      attr(T.s[0][2 * c], T.s[i1][2 * c], T.s[i2][2 * c], sx, sxx, sxy);
      attr(T.s[0][2 * c + 1], T.s[i1][2 * c + 1], T.s[i2][2 * c + 1], sy, syx, syy);
      if (J.fx) {
        const float d = fmaxf(hypotf(sxx, syx), hypotf(sxy, syy)) / (2.0f * A.ext) * float(A.n);
        cov *= apAt(A, sx, sy, A.slices[(T.g * 3 + c) * J.nLam + T.l], d > 1.0f ? log2f(d) : 0.0f);
      } else {
        const float fw = hypotf(hypotf(sxx, syx), hypotf(sxy, syy));
        cov *= clampf(P.crossMargin(P.gQ[T.g], P.gP[T.g], c, sx, sy) / fmaxf(fw, 1e-9f) + 0.5f, 0.0f, 1.0f);
        if (cov > 0.0f) cov *= P.ringTex(P.gQ[T.g], T.pp, c, sx, sy, 0.7f * fw, T.l);
      }
    }
  }
  if (cov <= 0.0f) return;
  float w, wx, wy; attr(T.w[0], T.w[i1], T.w[i2], w, wx, wy);
  const float e = w * cov * T.dens;
  float* o = acc + (size_t(py) * J.W + px) * 3;
  atomicAdd(o, T.col[0] * e); atomicAdd(o + 1, T.col[1] * e); atomicAdd(o + 2, T.col[2] * e);
}

__device__ inline void bbox(const Job& J, const Tri& T, int& X0, int& Y0, int& X1, int& Y1) {
  const float mnx = fminf(T.x[0], fminf(T.x[1], T.x[2])), mxx = fmaxf(T.x[0], fmaxf(T.x[1], T.x[2]));
  const float mny = fminf(T.y[0], fminf(T.y[1], T.y[2])), mxy = fmaxf(T.y[0], fmaxf(T.y[1], T.y[2]));
  X0 = max(0, int(floorf(mnx - 0.5f))); Y0 = max(0, int(floorf(mny - 0.5f)));
  X1 = min(J.W - 1, int(ceilf(mxx - 0.5f))); Y1 = min(J.H - 1, int(ceilf(mxy - 0.5f)));
}

// one thread per cell: small triangles drawn here, big ones queued for a block each
__global__ void rasterK(const GP* __restrict__ PP, const Light* __restrict__ L, Job J, size_t total, const float* __restrict__ box,
                        const int* __restrict__ list, const Vtx* __restrict__ V, Ap A, float* __restrict__ acc,
                        BigTri* __restrict__ big, int* __restrict__ nBig, int bigCap) {
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= total) return;
  const int per = (J.N - 1) * (J.N - 1), inst = int(id / size_t(per)), cell = int(id - size_t(inst) * per);
  const Vtx* B = V + size_t(inst) * size_t(J.N * J.N);
  for (int t = 0; t < 2; ++t) {
    Tri T;
    if (!makeTri(*PP, L, J, box, list, B, inst, cell, t, T)) continue;
    int X0, Y0, X1, Y1; bbox(J, T, X0, Y0, X1, Y1);
    if (X0 > X1 || Y0 > Y1) continue;
    if ((X1 - X0 + 1) * (Y1 - Y0 + 1) > GL_BIG_PX) {
      const int k = atomicAdd(nBig, 1);
      if (k < bigCap) { big[k].inst = inst; big[k].cell = cell; big[k].t = t; continue; }
    }
    for (int y = Y0; y <= Y1; ++y) for (int x = X0; x <= X1; ++x) shadePixel(*PP, J, A, T, x, y, acc);
  }
}
// a block per big triangle, its threads striding over the bounding box
__global__ void bigK(const GP* __restrict__ PP, const Light* __restrict__ L, Job J, const float* __restrict__ box, const int* __restrict__ list,
                     const Vtx* __restrict__ V, Ap A, float* __restrict__ acc, const BigTri* __restrict__ big) {
  const BigTri bt = big[blockIdx.x];
  const Vtx* B = V + size_t(bt.inst) * size_t(J.N * J.N);
  Tri T;
  if (!makeTri(*PP, L, J, box, list, B, bt.inst, bt.cell, bt.t, T)) return;
  int X0, Y0, X1, Y1; bbox(J, T, X0, Y0, X1, Y1);
  const int w = X1 - X0 + 1, n = w * (Y1 - Y0 + 1);
  for (int k = int(threadIdx.x); k < n; k += int(blockDim.x)) shadePixel(*PP, J, A, T, X0 + k % w, Y0 + k / w, acc);
}

// ---------------------------------------------------------------------------- splat: small cells, and cells to re-trace
__device__ inline void deposit(const Job& J, float* acc, float px, float py, const float v[3]) {
  px -= 0.5f; py -= 0.5f;
  const int ix = int(floorf(px)), iy = int(floorf(py));
  if (ix < 0 || iy < 0 || ix >= J.W - 1 || iy >= J.H - 1) return;
  const float fx = px - float(ix), fy = py - float(iy);
  for (int k = 0; k < 4; k++) {
    const float wt = ((k & 1) ? fx : 1.0f - fx) * ((k >> 1) ? fy : 1.0f - fy);
    float* o = acc + ((size_t(iy) + (k >> 1)) * J.W + ix + (k & 1)) * 3;
    atomicAdd(o, v[0] * wt); atomicAdd(o + 1, v[1] * wt); atomicAdd(o + 2, v[2] * wt);
  }
}

__global__ void splatK(const GP* __restrict__ PP, const Light* __restrict__ L, Job J, size_t total, const float* __restrict__ box,
                       const int* __restrict__ list, const Vtx* __restrict__ V, Ap A, float* __restrict__ acc) {
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= total) return;
  const GP& P = *PP;
  const int nc = J.N - 1, per = nc * nc, inst = int(id / size_t(per)), cell = int(id - size_t(inst) * per);
  const int ci = cell / nc, cj = cell - ci * nc, li = inst / J.nLam, l = inst - li * J.nLam, sg = list[li], s = sg / J.nGhosts, g = sg - s * J.nGhosts;
  const float* bx = box + size_t(sg) * 4;
  if (bx[0] > bx[2]) return;
  const Vtx* B = V + size_t(inst) * size_t(J.N * J.N);
  const int ai = ci * J.N + cj;
  const Vtx &a = B[ai], &b = B[ai + 1], &c = B[ai + J.N], &d = B[ai + J.N + 1];
  const int ns = crossings(P, g), mc = P.metalCrossing(P.gQ[g], P.gP[g]);
  const float c3[3] = {P.cmf[l * 3] * L[s].r, P.cmf[l * 3 + 1] * L[s].g, P.cmf[l * 3 + 2] * L[s].b};
  if (fmaxf(fmaxf(a.x, b.x), fmaxf(c.x, d.x)) > 1e29f) {
    // a corner ray died inside the lens (missed a surface, total reflection): real rays for this cell
    if (fminf(fminf(a.x, b.x), fminf(c.x, d.x)) > 1e29f) return;
    if (fmaxf(fmaxf(a.m, b.m), fmaxf(c.m, d.m)) < 0.0f || (!J.fx && fmaxf(fmaxf(a.im, b.im), fmaxf(c.im, d.im)) < 0.0f)) return;
    float lox = 1e30f, loy = 1e30f, hix = -1e30f, hiy = -1e30f;
    const Vtx* cs[4] = {&a, &b, &c, &d};
    for (int k = 0; k < 4; ++k) if (cs[k]->x < 1e29f) { lox = fminf(lox, cs[k]->x); hix = fmaxf(hix, cs[k]->x); loy = fminf(loy, cs[k]->y); hiy = fmaxf(hiy, cs[k]->y); }
    if (hix < -float(J.W) || hiy < -float(J.H) || lox > 2.0f * float(J.W) || loy > 2.0f * float(J.H)) return;   // far off the frame
    const int kk = max(3, min(5, int(ceilf(1.2f * fmaxf(hix - lox, hiy - loy)))));
    const float dux = (bx[2] - bx[0]) / float(nc), duy = (bx[3] - bx[1]) / float(nc);
    const float ce = dux * duy / (3.14159265f * P.R0 * P.R0) / float(kk * kk);
    for (int k = 0; k < kk * kk; k++) {
      const float ux = bx[0] + dux * (float(cj) + (float(k % kk) + 0.5f) / float(kk)), uy = bx[1] + duy * (float(ci) + (float(k / kk) + 0.5f) / float(kk));
      float r[10];
      if (P.traceRay(P.gQ[g], P.pathP(g, s), l, ux, uy, L[s].tx, L[s].ty, J.fx ? 6 : 1, r) == 0) continue;
      if (J.fx) for (int c2 = 0; c2 < int(r[3]); c2++) r[2] *= apAt(A, r[4 + 2 * c2], r[5 + 2 * c2], A.slices[(g * 3 + c2) * J.nLam + l], 0.0f);
      if (mc >= 0) r[2] *= P.ringTex(P.gQ[g], P.pathP(g, s), mc, r[4 + 2 * mc], r[5 + 2 * mc], 0.1f, l);
      if (r[2] <= 0.0f) continue;
      const float v[3] = {c3[0] * ce * r[2], c3[1] * ce * r[2], c3[2] * ce * r[2]};
      deposit(J, acc, P.toPxX(r[0]), P.toPxY(r[1]), v);
    }
    return;
  }
  if (fmaxf(fmaxf(a.m, b.m), fmaxf(c.m, d.m)) < 0.0f || !smallCell(a, b, c, d, J.minCell)) return;
  const float x0 = fminf(fminf(a.x, b.x), fminf(c.x, d.x)), x1 = fmaxf(fmaxf(a.x, b.x), fmaxf(c.x, d.x));
  const float y0 = fminf(fminf(a.y, b.y), fminf(c.y, d.y)), y1 = fmaxf(fmaxf(a.y, b.y), fmaxf(c.y, d.y));
  if (x1 < 0.0f || y1 < 0.0f || x0 > float(J.W) || y0 > float(J.H)) return;
  float es, et; cellSize(a, b, c, d, es, et);
  const int ks = max(1, min(64, int(ceilf(1.5f * es)))), kt = max(1, min(64, int(ceilf(1.5f * et))));
  const float cellA = (bx[2] - bx[0]) * (bx[3] - bx[1]) / float(nc * nc) / (3.14159265f * P.R0 * P.R0) / float(ks * kt);
  for (int jj = 0; jj < kt; jj++) for (int ii = 0; ii < ks; ii++) {
    const float ss = (float(ii) + 0.5f) / float(ks), tt = (float(jj) + 0.5f) / float(kt);
    const float f0 = (1 - ss) * (1 - tt), f1 = ss * (1 - tt), f2 = (1 - ss) * tt, f3 = ss * tt;
    if (f0 * a.m + f1 * b.m + f2 * c.m + f3 * d.m < 0.0f) continue;
    float tr = 1.0f;
    for (int k = 0; k < ns; k++) {
      const float sx = f0 * a.s[2 * k] + f1 * b.s[2 * k] + f2 * c.s[2 * k] + f3 * d.s[2 * k];
      const float sy = f0 * a.s[2 * k + 1] + f1 * b.s[2 * k + 1] + f2 * c.s[2 * k + 1] + f3 * d.s[2 * k + 1];
      tr *= J.fx ? apAt(A, sx, sy, A.slices[(g * 3 + k) * J.nLam + l], 0.0f) : (mc < 0 ? float(P.irisOK(sx, sy)) : P.crossMargin(P.gQ[g], P.gP[g], k, sx, sy) >= 0.0f ? 1.0f : 0.0f);
    }
    if (mc >= 0 && tr > 0.0f) {                              // the metal's surface, at the detail a pixel can show
      const float sx = f0 * a.s[2 * mc] + f1 * b.s[2 * mc] + f2 * c.s[2 * mc] + f3 * d.s[2 * mc], sy = f0 * a.s[2 * mc + 1] + f1 * b.s[2 * mc + 1] + f2 * c.s[2 * mc + 1] + f3 * d.s[2 * mc + 1];
      tr *= P.ringTex(P.gQ[g], P.pathP(g, s), mc, sx, sy, fmaxf(hypotf(b.s[2 * mc] - a.s[2 * mc], b.s[2 * mc + 1] - a.s[2 * mc + 1]) / fmaxf(es, 0.05f), hypotf(c.s[2 * mc] - a.s[2 * mc], c.s[2 * mc + 1] - a.s[2 * mc + 1]) / fmaxf(et, 0.05f)), l);
    }
    if (tr <= 0.0f) continue;
    const float wv = tr * (f0 * a.w + f1 * b.w + f2 * c.w + f3 * d.w) * cellA;
    const float v[3] = {c3[0] * wv, c3[1] * wv, c3[2] * wv};
    deposit(J, acc, f0 * a.x + f1 * b.x + f2 * c.x + f3 * d.x, f0 * a.y + f1 * b.y + f2 * c.y + f3 * d.y, v);
  }
}

// ---------------------------------------------------------------------------- FFT helpers
__global__ void normK(const cufftComplex* __restrict__ a, float* __restrict__ o, size_t n, float scale) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = (a[i].x * a[i].x + a[i].y * a[i].y) * scale;
}
// U = F H, H = exp(-i pi tau q^2) faded out where the chirp is undersampled (q > lim)
__global__ void binK(const cufftComplex* __restrict__ a, float* __restrict__ o, int n, int bin) {   // |a|^2 summed over blocks
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x; const int nb = n / bin;
  if (id >= size_t(nb) * nb) return;
  const int bx = int(id % size_t(nb)), by = int(id / size_t(nb));
  float s = 0.0f;
  for (int y = by * bin; y < (by + 1) * bin; ++y) for (int x = bx * bin; x < (bx + 1) * bin; ++x) { const cufftComplex c = a[size_t(y) * n + x]; s += c.x * c.x + c.y * c.y; }
  o[id] = s;
}
__global__ void fresnelK(const cufftComplex* __restrict__ F, cufftComplex* __restrict__ U, int n, float dq, float tau, float lim) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(n) * n) return;
  const int x = int(i % n), y = int(i / n);
  const float qx = float(x < n / 2 ? x : x - n) * dq, qy = float(y < n / 2 ? y : y - n) * dq, q2 = qx * qx + qy * qy;
  const float fade = clampf((1.0f - sqrtf(q2) / lim) * 5.0f, 0.0f, 1.0f), ph = -3.14159265f * tau * q2;
  const float c = cosf(ph) * fade, s = sinf(ph) * fade;
  U[i].x = F[i].x * c - F[i].y * s; U[i].y = F[i].x * s + F[i].y * c;
}
__global__ void mipK(const float* __restrict__ a, float* __restrict__ o, int n) {          // n: the output side
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(n) * n) return;
  const int x = int(i % n), y = int(i / n);
  const float* p = a + size_t(2 * y) * (2 * n) + 2 * x;
  o[i] = 0.25f * (p[0] + p[1] + p[2 * n] + p[2 * n + 1]);
}
__global__ void mulK(const cufftComplex* __restrict__ k, cufftComplex* __restrict__ a, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const cufftComplex x = a[i], y = k[i];
  a[i].x = x.x * y.x - x.y * y.y; a[i].y = x.x * y.y + x.y * y.x;
}

// ---------------------------------------------------------------------------- host side
struct Dev {
  bool ok = false; std::string err, name;
  std::mutex lock;
};
Dev& dev() {
  static Dev* d = [] {
    Dev* D = new Dev;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { D->err = "no CUDA device"; return D; }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { D->err = "no CUDA device"; return D; }
    D->name = p.name; D->ok = true;
    return D;
  }();
  return *d;
}
inline unsigned blocks(size_t n, unsigned t = 256) { return unsigned((n + t - 1) / t); }

// device memory that frees itself
template <class T> struct Buf {
  T* p = nullptr; size_t n = 0;
  Buf() = default; Buf(const Buf&) = delete; Buf& operator=(const Buf&) = delete;
  ~Buf() { if (p) cudaFree(p); }
  bool alloc(size_t k) { if (k <= n && p) return true; if (p) cudaFree(p); p = nullptr; n = 0; if (cudaMalloc((void**)&p, std::max<size_t>(k, 1) * sizeof(T)) != cudaSuccess) return false; n = k; return true; }
  bool up(const T* h, size_t k) { return alloc(k) && cudaMemcpy(p, h, k * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess; }
  bool down(T* h, size_t k) const { return cudaMemcpy(h, p, k * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess; }
};
struct Plan { cufftHandle h = 0; bool ok = false; ~Plan() { if (ok) cufftDestroy(h); } };

// the near-field stack, kept on the GPU (GpuAperture::impl)
struct Stack { Buf<float> tex; Buf<long long> off; int n = 0, nSlices = 0, levels = 0; double half = 1; };

}  // namespace cu

bool gpuAvailable(std::string& name) {
  cu::Dev& D = cu::dev();
  name = D.ok ? D.name : D.err;
  return D.ok;
}

// a ghost's mesh: the ray spacing (as the CPU renderer's), but no finer than job.cellPx pixels a cell over the ghost's
// size on the sensor (pb: its pixel box from the probe), in ~1.25x steps
static int meshSize(const GpuJob& job, const float* b, const int* pb) {
  const float ext = std::max(b[2] - b[0], b[3] - b[1]);
  int N = int(ext / std::max(job.spacing, 1e-6f)) + 1;
  if (job.cellPx > 0 && pb[2] >= pb[0]) {
    const float span = float(std::min(3 * std::max(job.W, job.H), std::max(pb[2] - pb[0], pb[3] - pb[1])));
    N = std::min(N, std::max(job.minMesh, int(span / job.cellPx) + 2));
  }
  int c = 9;
  while (c < N) c = std::max(c + 4, (c * 5 / 4) / 4 * 4 + 1);
  return std::min(job.N, c);
}

#define CK(x) do { if ((x) != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(cudaGetLastError()) + " at " #x; return false; } } while (0)
#define CF(x) do { if ((x) != CUFFT_SUCCESS) { err = "cuFFT failed: " #x; return false; } } while (0)

bool gpuGhosts(const void* params, size_t paramBytes, const GpuJob& job, const std::vector<GpuLight>& lights,
               std::vector<float>& out, std::string& err, const std::function<bool()>& aborted, const GpuAperture* ap) {
  using namespace cu;
  Dev& D = dev();
  if (!D.ok) { err = D.err; return false; }
  if (paramBytes != sizeof(GP)) { err = "CUDA: the tracer's layout does not match"; return false; }
  std::lock_guard<std::mutex> lk(D.lock);
  const int W = job.W, H = job.H;
  const int fx = ap && ap->impl ? 1 : 0;
  const size_t nsg = lights.size() * job.nGhosts;
  if (!nsg) return true;
  Buf<GP> P; Buf<Light> Lb; Buf<int> ib; Buf<float> box, acc; Buf<Vtx> vtx; Buf<int> list; Buf<BigTri> big; Buf<int> nBig; Buf<float> sl;
  if (!P.up(static_cast<const GP*>(params), 1) || !Lb.up(reinterpret_cast<const Light*>(lights.data()), lights.size())) { err = "CUDA: out of memory"; return false; }
  if (!acc.alloc(size_t(W) * H * 3)) { err = "CUDA: out of memory"; return false; }
  CK(cudaMemset(acc.p, 0, size_t(W) * H * 3 * sizeof(float)));
  Ap A{};
  const Stack* st = fx ? static_cast<const Stack*>(ap->impl.get()) : nullptr;
  if (fx) {
    if (!sl.up(ap->slices.data(), ap->slices.size())) { err = "CUDA: out of memory"; return false; }
    A = Ap{st->tex.p, st->off.p, sl.p, st->n, st->nSlices, st->levels, float(st->half), ap->ringing};
  } else {
    const float z = 0; sl.up(&z, 1);
    A = Ap{nullptr, nullptr, sl.p, 1, 1, 1, 1.0f, 0.0f};
  }
  // where each ghost's rays survive: boxes of probe-grid indices, then mm
  std::vector<int> ibh(nsg * 8);
  for (size_t k = 0; k < nsg; ++k) { ibh[k * 8] = ibh[k * 8 + 1] = ibh[k * 8 + 4] = ibh[k * 8 + 5] = 1 << 30; ibh[k * 8 + 2] = ibh[k * 8 + 3] = ibh[k * 8 + 6] = ibh[k * 8 + 7] = -(1 << 30); }
  if (!ib.up(ibh.data(), ibh.size())) { err = "CUDA: out of memory"; return false; }
  Job J0{0, job.nGhosts, job.nLam, W, H, job.probe, job.minCell, fx};
  const size_t nProbe = nsg * size_t(job.probe) * job.probe * 2;
  GL_LAUNCH(probeK, blocks(nProbe), 256, P.p, Lb.p, J0, nProbe, (const float*)nullptr, (const int*)nullptr, ib.p);
  CK(cudaGetLastError());
  if (!ib.down(ibh.data(), ibh.size())) { err = "CUDA: copy failed"; return false; }
  std::vector<float> bh(nsg * 4);
  const float R0 = job.R0, cell = 2.0f * R0 / float(job.probe);
  auto mm = [&](float i) { return ((i + 0.5f) / float(job.probe) * 2.0f - 1.0f) * R0; };
  for (size_t k = 0; k < nsg; ++k) {
    float* b = &bh[k * 4]; const int* q = &ibh[k * 8];
    if (q[2] < 0) { b[0] = b[1] = 1; b[2] = b[3] = 0; continue; }
    for (int c = 0; c < 2; ++c) { b[c] = std::max(mm(float(q[c])) - 1.5f * cell, -R0); b[2 + c] = std::min(mm(float(q[2 + c])) + 1.5f * cell, R0); }
  }
  // the narrow ones, looked at again over their own boxes, which grow or close in on them (gl_gpu.h)
  for (int round = 0; round < kLooks && job.refine > 1; ++round) {
    std::vector<int> ids; std::vector<float> rb;
    for (size_t k = 0; k < nsg; ++k) if (probeNarrow(&ibh[k * 8])) { ids.push_back(int(k)); rb.insert(rb.end(), &bh[k * 4], &bh[k * 4] + 4); }
    if (ids.empty()) break;
    if (aborted && aborted()) { err = "aborted"; return false; }
    std::vector<int> rh(ids.size() * 8);
    for (size_t k = 0; k < ids.size(); ++k) { rh[k * 8] = rh[k * 8 + 1] = rh[k * 8 + 4] = rh[k * 8 + 5] = 1 << 30; rh[k * 8 + 2] = rh[k * 8 + 3] = rh[k * 8 + 6] = rh[k * 8 + 7] = -(1 << 30); }
    Buf<int> rl, ri; Buf<float> rbx;
    if (!rl.up(ids.data(), ids.size()) || !ri.up(rh.data(), rh.size()) || !rbx.up(rb.data(), rb.size())) { err = "CUDA: out of memory"; return false; }
    Job J1 = J0; J1.probe = job.refine;
    const size_t nRef = ids.size() * size_t(job.refine) * job.refine * 2;
    GL_LAUNCH(probeK, blocks(nRef), 256, P.p, Lb.p, J1, nRef, rbx.p, rl.p, ri.p);
    CK(cudaGetLastError());
    if (!ri.down(rh.data(), rh.size())) { err = "CUDA: copy failed"; return false; }
    for (size_t k = 0; k < ids.size(); ++k) probeRefined(&bh[size_t(ids[k]) * 4], &ibh[size_t(ids[k]) * 8], &rh[k * 8], job.refine, R0);
  }
  std::vector<std::pair<int, int>> alive;
  for (size_t k = 0; k < nsg; ++k) if (bh[k * 4] <= bh[k * 4 + 2]) alive.push_back({meshSize(job, &bh[k * 4], &ibh[k * 8 + 4]), int(k)});
  if (!box.up(bh.data(), bh.size())) { err = "CUDA: out of memory"; return false; }
  std::sort(alive.begin(), alive.end());
#ifdef GL_CPU_NS
  const size_t budget = size_t(16) << 20;          // on the CPU: small batches, so an abort (a knob moved in Nuke) is seen soon
#else
  const size_t budget = size_t(192) << 20;
#endif
  const int bigCap = 1 << 20;
  if (!big.alloc(bigCap) || !nBig.alloc(1)) { err = "CUDA: out of memory"; return false; }
  for (size_t at = 0; at < alive.size();) {
    if (aborted && aborted()) { err = "aborted"; return false; }
    const int N = alive[at].first;
    const size_t per = size_t(job.nLam) * N * N * sizeof(Vtx);
    size_t n = 0;
    while (at + n < alive.size() && alive[at + n].first == N && ((n + 1) * per <= budget || n == 0)) ++n;
    std::vector<int> ids(n);
    for (size_t k = 0; k < n; ++k) ids[k] = alive[at + k].second;
    at += n;
    if (!list.up(ids.data(), n) || !vtx.alloc(n * job.nLam * size_t(N) * N)) { err = "CUDA: out of memory"; return false; }
    const Job J{N, job.nGhosts, job.nLam, W, H, job.probe, job.minCell, fx};
    const size_t inst = n * job.nLam, nv = inst * size_t(N) * N, nc = inst * size_t(N - 1) * (N - 1);
    GL_LAUNCH(traceK, blocks(nv, 128), 128, P.p, Lb.p, J, nv, box.p, list.p, vtx.p);
    GL_LAUNCH(splatK, blocks(nc, 128), 128, P.p, Lb.p, J, nc, box.p, list.p, vtx.p, A, acc.p);
    CK(cudaMemset(nBig.p, 0, sizeof(int)));
    GL_LAUNCH(rasterK, blocks(nc, 128), 128, P.p, Lb.p, J, nc, box.p, list.p, vtx.p, A, acc.p, big.p, nBig.p, bigCap);
    int nb = 0;
    CK(cudaMemcpy(&nb, nBig.p, sizeof(int), cudaMemcpyDeviceToHost));
    nb = std::min(nb, bigCap);
    if (nb > 0) GL_LAUNCH(bigK, unsigned(nb), 256, P.p, Lb.p, J, box.p, list.p, vtx.p, A, acc.p, big.p);
    CK(cudaGetLastError());
  }
  CK(cudaDeviceSynchronize());
  std::vector<float> h(size_t(W) * H * 3);
  if (!acc.down(h.data(), h.size())) { err = "CUDA: copy failed"; return false; }
  for (size_t i = 0; i < h.size(); ++i) out[i] += h[i];
  return true;
}

// |FFT|^2 of an n x n complex raster, summed over bin x bin blocks (only that much comes back)
bool gpuPower(const std::vector<cf>& A, int n, int bin, std::vector<float>& out) {
  using namespace cu;
  Dev& D = dev();
  if (!D.ok || bin < 1 || n % bin) return false;
  std::lock_guard<std::mutex> lk(D.lock);
  Buf<cufftComplex> a; Buf<float> o; Plan p;
  const size_t m = size_t(n) * n; const int nb = n / bin; const size_t mb = size_t(nb) * nb;
  if (!a.up(reinterpret_cast<const cufftComplex*>(A.data()), m) || !o.alloc(mb)) return false;
  if (cufftPlan2d(&p.h, n, n, CUFFT_C2C) != CUFFT_SUCCESS) return false;
  p.ok = true;
  if (cufftExecC2C(p.h, a.p, a.p, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;
  GL_LAUNCH(binK, blocks(mb), 256, a.p, o.p, n, bin);
  out.resize(mb);
  return o.down(out.data(), mb);
}

// the near field: |Fresnel transform|^2 of the aperture for each tau = lambda z (mm^2), with mip levels. Slice 0: the plain aperture.
bool gpuNearField(const std::vector<cf>& A, int n, double half, const std::vector<double>& taus, GpuAperture& out, std::string& err) {
  using namespace cu;
  Dev& D = dev();
  if (!D.ok) { err = D.err; return false; }
  std::lock_guard<std::mutex> lk(D.lock);
  auto S = std::make_shared<Stack>();
  S->n = n; S->nSlices = int(taus.size()) + 1; S->half = half;
  S->levels = 1; while ((n >> S->levels) >= 1 && S->levels < 16) ++S->levels;
  std::vector<long long> off(size_t(S->nSlices) * S->levels);
  long long total = 0;
  for (int s = 0; s < S->nSlices; ++s) for (int l = 0; l < S->levels; ++l) { off[size_t(s) * S->levels + l] = total; total += (long long)(n >> l) * (n >> l); }
  if (!S->tex.alloc(size_t(total)) || !S->off.up(off.data(), off.size())) { err = "CUDA: no memory for the aperture"; return false; }
  const size_t m = size_t(n) * n;
  Buf<cufftComplex> F, U; Plan p;
  if (!F.up(reinterpret_cast<const cufftComplex*>(A.data()), m) || !U.alloc(m)) { err = "CUDA: out of memory"; return false; }
  CF(cufftPlan2d(&p.h, n, n, CUFFT_C2C)); p.ok = true;
  auto mips = [&](int s) {
    for (int l = 1; l < S->levels; ++l) {
      const int k = n >> l;
      GL_LAUNCH(mipK, blocks(size_t(k) * k), 256, S->tex.p + off[size_t(s) * S->levels + l - 1], S->tex.p + off[size_t(s) * S->levels + l], k);
    }
  };
  GL_LAUNCH(normK, blocks(m), 256, F.p, S->tex.p + off[0], m, 1.0f);           // slice 0
  mips(0);
  CF(cufftExecC2C(p.h, F.p, F.p, CUFFT_FORWARD));
  const float dq = float(1.0 / (2 * half)), inv = 1.0f / float(m);
  for (size_t k = 0; k < taus.size(); ++k) {
    const float lim = float(std::min(half / taus[k], 0.5 * n / (2 * half) * 1.5));
    GL_LAUNCH(fresnelK, blocks(m), 256, F.p, U.p, n, dq, float(taus[k]), lim);
    CF(cufftExecC2C(p.h, U.p, U.p, CUFFT_INVERSE));
    GL_LAUNCH(normK, blocks(m), 256, U.p, S->tex.p + off[(k + 1) * S->levels], m, inv * inv);
    mips(int(k) + 1);
  }
  CK(cudaDeviceSynchronize());
  out.impl = S; out.half = float(half);
  return true;
}

bool gpuReadSlice(const GpuAperture& ap, int slice, std::vector<float>& out) {
  using namespace cu;
  if (!ap.impl) return false;
  const Stack& S = *static_cast<const Stack*>(ap.impl.get());
  std::vector<long long> off(size_t(S.nSlices) * S.levels);
  if (!S.off.down(off.data(), off.size())) return false;
  out.resize(size_t(S.n) * S.n);
  return cudaMemcpy(out.data(), S.tex.p + off[size_t(slice) * S.levels], out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

// ---- the per-pixel convolution: a kernel's spectra kept on the GPU
namespace cu { struct KImpl { Buf<cufftComplex> k[3]; int w = 0, h = 0; }; }

bool gpuKernel(const Kernel& K, int fw, int fh, GpuKernel& out, std::string& err) {
  using namespace cu;
  Dev& D = dev();
  if (!D.ok) { err = D.err; return false; }
  std::lock_guard<std::mutex> lk(D.lock);
  const int w = fftSize(fw + std::max(K.cx, K.w - 1 - K.cx)), h = fftSize(fh + std::max(K.cy, K.h - 1 - K.cy));
  auto I = std::make_shared<KImpl>(); I->w = w; I->h = h;
  const size_t nr = size_t(w) * h, nc = size_t(w / 2 + 1) * h;
  Buf<float> r; Plan p;
  if (!r.alloc(nr)) { err = "CUDA: out of memory"; return false; }
  CF(cufftPlan2d(&p.h, h, w, CUFFT_R2C)); p.ok = true;
  std::vector<float> x(nr);
  for (int c = 0; c < 3; ++c) {
    std::fill(x.begin(), x.end(), 0.0f);
    for (int y = 0; y < K.h; ++y) { const int Y = ((y - K.cy) % h + h) % h; for (int xx = 0; xx < K.w; ++xx) x[size_t(Y) * w + ((xx - K.cx) % w + w) % w] += K.a[(size_t(y) * K.w + xx) * 3 + c]; }
    if (!r.up(x.data(), nr) || !I->k[c].alloc(nc)) { err = "CUDA: out of memory"; return false; }
    CF(cufftExecR2C(p.h, r.p, I->k[c].p));
  }
  CK(cudaDeviceSynchronize());
  out.impl = I; out.fw = fw; out.fh = fh;
  return true;
}

bool gpuConvolve(const GpuKernel& k, const std::vector<float>& src, std::vector<float>& out, std::string& err) {
  using namespace cu;
  Dev& D = dev();
  if (!D.ok || !k.impl) { err = "no kernel"; return false; }
  std::lock_guard<std::mutex> lk(D.lock);
  const KImpl& I = *static_cast<const KImpl*>(k.impl.get());
  const int w = I.w, h = I.h, W = k.fw, H = k.fh;
  const size_t nr = size_t(w) * h, nc = size_t(w / 2 + 1) * h;
  Buf<float> r; Buf<cufftComplex> c; Plan pf, pb;
  if (!r.alloc(nr) || !c.alloc(nc)) { err = "CUDA: out of memory"; return false; }
  CF(cufftPlan2d(&pf.h, h, w, CUFFT_R2C)); pf.ok = true;
  CF(cufftPlan2d(&pb.h, h, w, CUFFT_C2R)); pb.ok = true;
  std::vector<float> x(nr);
  const float s = 1.0f / float(nr);
  for (int ch = 0; ch < 3; ++ch) {
    std::fill(x.begin(), x.end(), 0.0f);
    for (int y = 0; y < H; ++y) for (int xx = 0; xx < W; ++xx) x[size_t(y) * w + xx] = src[(size_t(y) * W + xx) * 3 + ch];
    if (!r.up(x.data(), nr)) { err = "CUDA: copy failed"; return false; }
    CF(cufftExecR2C(pf.h, r.p, c.p));
    GL_LAUNCH(mulK, blocks(nc), 256, I.k[ch].p, c.p, nc);
    CF(cufftExecC2R(pb.h, c.p, r.p));
    if (!r.down(x.data(), nr)) { err = "CUDA: copy failed"; return false; }
    for (int y = 0; y < H; ++y) for (int xx = 0; xx < W; ++xx) out[(size_t(y) * W + xx) * 3 + ch] += x[size_t(y) * w + xx] * s;
  }
  return true;
}

#ifdef GL_CPU_NS
}  // namespace cpu
#endif
}  // namespace glc
