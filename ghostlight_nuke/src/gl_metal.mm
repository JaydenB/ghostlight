// Ghosts on the GPU (Metal, Apple Silicon). See gl_metal.h.
//
//  probe   per (light, ghost): where its rays survive on the front element (compute)
//  trace   per (light, ghost, wavelength): an N x N ray mesh over that box (compute)
//  raster  every mesh cell as two triangles, light per pixel = the triangle's share of the pupil over
//          its area in pixels, rims and iris cut per fragment from interpolated margins and stop
//          coordinates, summed in 32-bit float (Hullin et al. 2011)
//  splat   cells too small or thin for the rasteriser (foci, streaks): sub-samples deposited
//          bilinearly with float atomics (compute), as the CPU renderer does
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include "gl_gpu.h"
#include "gl_scatter.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>

namespace glc {
const char* gpuBackend() { return "Metal"; }

static const char* kTraceMSL =
#include "gen/gl_trace_msl.inc"
    ;

static const char* kHead = R"MSL(
#include <metal_stdlib>
using namespace metal;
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
)MSL";

static const char* kBody = R"MSL(
};
struct Light { float tx, ty, r, g, b, pad; };
struct Job { int N, nGhosts, nLam, W, H, probe; float minCell; int fx; };       // fx: the aperture comes from textures
struct Ap { float ext, ringing; };
// the aperture as this ghost, at this wavelength, sees it: |Fresnel transform|^2 (slice 0: the plain aperture)
static float apMix(float plain, float a, float b, float f, float ringing) { return max(0.0f, plain + (mix(a, b, f) - plain) * ringing); }   // (above 1: the fringes exaggerated)
static float apGrad(texture2d_array<float> T, float ext, float ringing, float2 s, float sl, float2 gx, float2 gy) {
  constexpr sampler sm(filter::linear, mip_filter::linear, address::clamp_to_zero);
  float2 uv = s / (2.0f * ext) + 0.5f; gradient2d gr(gx, gy);
  float plain = ringing != 1.0f || sl < 1.0f ? T.sample(sm, uv, 0, gr).x : 0.0f;
  if (ringing <= 0.0f || sl < 1.0f) return plain;
  uint i = uint(sl);
  return apMix(plain, T.sample(sm, uv, i, gr).x, T.sample(sm, uv, min(i + 1, T.get_array_size() - 1), gr).x, sl - float(i), ringing);
}
static float apPoint(texture2d_array<float> T, float ext, float ringing, float2 s, float sl) {
  constexpr sampler sm(filter::linear, address::clamp_to_zero);
  float2 uv = s / (2.0f * ext) + 0.5f;
  float plain = ringing != 1.0f || sl < 1.0f ? T.sample(sm, uv, 0, level(0)).x : 0.0f;
  if (ringing <= 0.0f || sl < 1.0f) return plain;
  uint i = uint(sl);
  return apMix(plain, T.sample(sm, uv, i, level(0)).x, T.sample(sm, uv, min(i + 1, T.get_array_size() - 1), level(0)).x, sl - float(i), ringing);
}
struct Vtx { float x, y, w, m; float s[6]; float im; };   // pixel, weight, rim margin (mm), stop crossings, iris margin

// one sample of one (light, ghost): grows that ghost's box of surviving grid indices (ib[slot * 8])
static void probeOne(constant GP& P, constant Light* L, constant Job& J, device atomic_int* ib, int slot, int s, int g, int li, int i, int j, float2 u) {
  float o[10];
  if (P.traceRay(P.gQ[g], P.pathP(g, s), li == 0 ? 0 : P.nL - 1, u.x, u.y, L[s].tx, L[s].ty, 6, o) == 0 || o[2] <= 0.0f) return;
  float ir2 = P.irisSemi * P.irisSemi * (J.fx ? 1.3f : 1.0f);          // diffraction reaches a little past the edge
  int mc = P.metalCrossing(P.gQ[g], P.gP[g]);
  for (int c = 0; c < int(o[3]); c++) {
    if (c == mc) { if (P.crossMargin(P.gQ[g], P.gP[g], c, o[4 + 2 * c], o[5 + 2 * c]) < -0.1f * P.sSA[P.stopIdx]) return; }   // (a probe's width past the metal's edge)
    else if (o[4 + 2 * c] * o[4 + 2 * c] + o[5 + 2 * c] * o[5 + 2 * c] > ir2) return;
  }
  atomic_fetch_min_explicit(&ib[slot * 8], i, memory_order_relaxed); atomic_fetch_min_explicit(&ib[slot * 8 + 1], j, memory_order_relaxed);
  atomic_fetch_max_explicit(&ib[slot * 8 + 2], i, memory_order_relaxed); atomic_fetch_max_explicit(&ib[slot * 8 + 3], j, memory_order_relaxed);
  // and where it lands: its size in pixels sets its mesh
  int px = int(clamp(P.toPxX(o[0]), -1.0e7f, 1.0e7f)), py = int(clamp(P.toPxY(o[1]), -1.0e7f, 1.0e7f));
  atomic_fetch_min_explicit(&ib[slot * 8 + 4], px, memory_order_relaxed); atomic_fetch_min_explicit(&ib[slot * 8 + 5], py, memory_order_relaxed);
  atomic_fetch_max_explicit(&ib[slot * 8 + 6], px, memory_order_relaxed); atomic_fetch_max_explicit(&ib[slot * 8 + 7], py, memory_order_relaxed);
}
// every (light, ghost), over the launch disc
kernel void probe(constant GP& P [[buffer(0)]], constant Light* L [[buffer(1)]], constant Job& J [[buffer(2)]],
                  device atomic_int* ib [[buffer(3)]], uint id [[thread_position_in_grid]]) {
  int n = J.probe, per = n * n * 2, sg = int(id / uint(per)), k = int(id - uint(sg) * uint(per));
  int s = sg / J.nGhosts, g = sg - s * J.nGhosts, li = k / (n * n), q = k - li * n * n, i = q % n, j = q / n;
  float2 u = (float2(float(i), float(j)) + 0.5f) / float(n) * 2.0f - 1.0f;
  if (dot(u, u) > 1.0f) return;
  probeOne(P, L, J, ib, sg, s, g, li, i, j, u * P.R0);
}
// the second look (gl_gpu.h): the ghosts of `list`, each over its own box (box[r * 4], mm); the answers go to ib[r * 8]
kernel void probeBox(constant GP& P [[buffer(0)]], constant Light* L [[buffer(1)]], constant Job& J [[buffer(2)]],
                     device atomic_int* ib [[buffer(3)]], device const float* box [[buffer(4)]], device const int* list [[buffer(5)]],
                     uint id [[thread_position_in_grid]]) {
  int n = J.probe, per = n * n * 2, r = int(id / uint(per)), k = int(id - uint(r) * uint(per)), sg = list[r];
  int s = sg / J.nGhosts, g = sg - s * J.nGhosts, li = k / (n * n), q = k - li * n * n, i = q % n, j = q / n;
  float2 lo = float2(box[r * 4], box[r * 4 + 1]), hi = float2(box[r * 4 + 2], box[r * 4 + 3]);
  probeOne(P, L, J, ib, r, s, g, li, i, j, lo + (float2(float(i), float(j)) + 0.5f) / float(n) * (hi - lo));
}

// mode 5's margin (rims, launch disc; the iris is tested per fragment) with mode 6's crossings
kernel void traceMesh(constant GP& P [[buffer(0)]], constant Light* L [[buffer(1)]], constant Job& J [[buffer(2)]],
                      device const float4* box [[buffer(3)]], device Vtx* V [[buffer(4)]], device const int* list [[buffer(6)]], uint id [[thread_position_in_grid]]) {
  int nn = J.N * J.N, inst = int(id) / nn, v = int(id) - inst * nn;
  int li = inst / J.nLam, l = inst - li * J.nLam, sg = list[li], s = sg / J.nGhosts, g = sg - s * J.nGhosts;
  float4 b = box[sg];
  Vtx o; o.x = 1e30f; o.y = 1e30f; o.w = 0.0f; o.m = -1e20f; o.im = -1e20f;   // 1e30: no ray (fast math has no NaN)
  for (int i = 0; i < 6; i++) o.s[i] = 0.0f;
  if (b.x <= b.z) {
    float2 u = b.xy + (b.zw - b.xy) * float2(float(v % J.N), float(v / J.N)) / float(J.N - 1);
    float r[10];
    if (P.traceRay(P.gQ[g], P.pathP(g, s), l, u.x, u.y, L[s].tx, L[s].ty, 7, r) == 1) {
      o.x = P.toPxX(r[0]); o.y = P.toPxY(r[1]); o.w = r[2];
      for (int i = 0; i < 6; i++) o.s[i] = r[4 + i];
      o.m = r[3];
      int q = P.gQ[g], p = P.gP[g], ns = P.stopCrossings(q, p);
      o.im = P.irisMargin(r[4], r[5]);
      if (ns == 2) o.im = min(P.crossMargin(q, p, 0, r[4], r[5]), P.crossMargin(q, p, 1, r[6], r[7]));      // off the metal rings
      else if (ns == 3) o.im = min(o.im, min(P.irisMargin(r[6], r[7]), P.irisMargin(r[8], r[9])));
    }
  }
  V[id] = o;
}

static float2 cellSize(device const Vtx& a, device const Vtx& b, device const Vtx& c, device const Vtx& d) {
  float ls = max(length(float2(b.x - a.x, b.y - a.y)), length(float2(d.x - c.x, d.y - c.y)));
  float lt = max(length(float2(c.x - a.x, c.y - a.y)), length(float2(d.x - b.x, d.y - b.y)));
  return float2(ls, lt);
}
// cells the rasteriser would miss or alias go to the splat pass
static bool smallCell(device const Vtx& a, device const Vtx& b, device const Vtx& c, device const Vtx& d, float minCell) {
  float2 e = cellSize(a, b, c, d);
  float area = 0.5f * fabs((d.x - a.x) * (c.y - b.y) - (d.y - a.y) * (c.x - b.x));
  return area < minCell * max(max(e.x, e.y), 1.0f);
}

struct VOut {
  float4 pos [[position]];
  float w [[center_no_perspective]]; float m [[center_no_perspective]];
  float2 s0 [[center_no_perspective]]; float2 s1 [[center_no_perspective]]; float2 s2 [[center_no_perspective]];
  uint inst [[flat]]; float dens [[flat]]; float3 col [[flat]]; uint whole [[flat]];
};
vertex VOut vmain(constant GP& P [[buffer(0)]], constant Light* L [[buffer(1)]], constant Job& J [[buffer(2)]], device const float4* box [[buffer(3)]],
                  device const Vtx* V [[buffer(4)]], device const int* list [[buffer(6)]], uint vid [[vertex_id]], uint inst [[instance_id]]) {
  int cells = (J.N - 1), cell = int(vid) / 6, k = int(vid) - cell * 6;
  int ci = cell / cells, cj = cell - ci * cells;
  device const Vtx* B = V + size_t(inst) * size_t(J.N * J.N);
  int a = ci * J.N + cj;
  const int cor[6] = {0, 1, 2, 1, 3, 2};
  int c = cor[k], q = a + (c & 1) + (c >> 1) * J.N;
  VOut o;
  bool bad = max(max(B[a].x, B[a + 1].x), max(B[a + J.N].x, B[a + J.N + 1].x)) > 1e29f;
  bad = bad || max(max(B[a].m, B[a + 1].m), max(B[a + J.N].m, B[a + J.N + 1].m)) < 0.0f;
  if (bad || smallCell(B[a], B[a + 1], B[a + J.N], B[a + J.N + 1], J.minCell)) { o.pos = float4(2, 2, 2, 1); o.w = 0; o.m = 0; o.s0 = o.s1 = o.s2 = 0; o.inst = inst; o.dens = 0; o.col = 0; o.whole = 0; return o; }
  device const Vtx& v = B[q];
  o.pos = float4(v.x / float(J.W) * 2.0f - 1.0f, 1.0f - v.y / float(J.H) * 2.0f, 0.5f, 1.0f);   // row 0 = Nuke y 0
  int sg = list[int(inst) / J.nLam], l = int(inst) % J.nLam, si = sg / J.nGhosts;
  float4 b = box[sg];
  o.col = float3(P.cmf[l * 3] * L[si].r, P.cmf[l * 3 + 1] * L[si].g, P.cmf[l * 3 + 2] * L[si].b);
  {   // rims and iris are convex: a cell whose corners are all inside is inside
    device const Vtx& A = B[a]; device const Vtx& C = B[a + 1]; device const Vtx& D = B[a + J.N]; device const Vtx& E = B[a + J.N + 1];
    float mi = min(min(A.m, C.m), min(D.m, E.m));
    if (!J.fx) mi = min(mi, min(min(A.im, C.im), min(D.im, E.im)));
    int gi = sg - si * J.nGhosts;
    o.whole = mi > 0.02f && P.metalCrossing(P.gQ[gi], P.gP[gi]) < 0 ? 1 : 0;       // (the metal is not convex)
  }
  {   // this triangle's share of the cell over its area in pixels
    int t = k / 3 * 3;
    device const Vtx& A = B[a + (cor[t] & 1) + (cor[t] >> 1) * J.N];
    device const Vtx& C = B[a + (cor[t + 1] & 1) + (cor[t + 1] >> 1) * J.N];
    device const Vtx& D = B[a + (cor[t + 2] & 1) + (cor[t + 2] >> 1) * J.N];
    float ar = 0.5f * fabs((C.x - A.x) * (D.y - A.y) - (C.y - A.y) * (D.x - A.x));
    float cu = 0.5f * (b.z - b.x) * (b.w - b.y) / float((J.N - 1) * (J.N - 1));
    o.dens = ar > 0.02f ? cu / ar / (3.14159265f * P.R0 * P.R0) : 0.0f;
  }
  o.w = v.w; o.m = v.m; o.s0 = float2(v.s[0], v.s[1]); o.s1 = float2(v.s[2], v.s[3]); o.s2 = float2(v.s[4], v.s[5]); o.inst = inst;
  return o;
}
fragment float4 fmain(VOut i [[stage_in]], constant GP& P [[buffer(0)]], constant Job& J [[buffer(2)]],
                      device const int* list [[buffer(6)]], device const float* slices [[buffer(7)]], constant Ap& ap [[buffer(8)]],
                      texture2d_array<float> T [[texture(0)]]) {
  float2 ss[3] = {i.s0, i.s1, i.s2};
  float mw = fwidth(i.m);
  float2 dx[3] = {dfdx(i.s0), dfdx(i.s1), dfdx(i.s2)}, dy[3] = {dfdy(i.s0), dfdy(i.s1), dfdy(i.s2)};
  float cov = 1.0f;
  if (!i.whole) cov = clamp(i.m / max(mw, 1e-9f) + 0.5f, 0.0f, 1.0f);
  if (J.fx || !i.whole) {
    int li = int(i.inst) / J.nLam, l = int(i.inst) - li * J.nLam, g = list[li] % J.nGhosts;
    int q = P.gQ[g], p = P.gP[g];
    int ns = P.stopCrossings(q, p);                       // how often this path crosses the stop
    for (int c = 0; c < ns; c++) {
      if (J.fx) cov *= apGrad(T, ap.ext, ap.ringing, ss[c], slices[(g * 3 + c) * J.nLam + l], dx[c] / (2.0f * ap.ext), dy[c] / (2.0f * ap.ext));
      else {
        float fw = length(float2(length(dx[c]), length(dy[c])));
        cov *= clamp(P.crossMargin(q, p, c, ss[c].x, ss[c].y) / max(fw, 1e-9f) + 0.5f, 0.0f, 1.0f);
        if (cov > 0.0f) cov *= P.ringTex(q, P.pathP(g, list[li] / J.nGhosts), c, ss[c].x, ss[c].y, 0.7f * fw, l);
      }
    }
  }
  return float4(i.col * (i.w * cov * i.dens), 0.0f);
}

kernel void splat(constant GP& P [[buffer(0)]], constant Light* L [[buffer(1)]], constant Job& J [[buffer(2)]],
                  device const float4* box [[buffer(3)]], device const Vtx* V [[buffer(4)]],
                  device atomic_float* A [[buffer(5)]], device const int* list [[buffer(6)]], device const float* slices [[buffer(7)]], constant Ap& ap [[buffer(8)]],
                  texture2d_array<float> T [[texture(0)]], uint id [[thread_position_in_grid]]) {
  int nc = J.N - 1, per = nc * nc, inst = int(id) / per, cell = int(id) - inst * per;
  int ci = cell / nc, cj = cell - ci * nc, li = inst / J.nLam, l = inst - li * J.nLam, sg = list[li], s = sg / J.nGhosts, g = sg - s * J.nGhosts;
  float4 bx = box[sg];
  if (bx.x > bx.z) return;
  device const Vtx* B = V + size_t(inst) * size_t(J.N * J.N);
  int ai = ci * J.N + cj;
  device const Vtx& a = B[ai]; device const Vtx& b = B[ai + 1]; device const Vtx& c = B[ai + J.N]; device const Vtx& d = B[ai + J.N + 1];
  if (max(max(a.x, b.x), max(c.x, d.x)) > 1e29f) {
    // a corner ray died inside the lens (missed a surface, total reflection): real rays for this cell
    if (min(min(a.x, b.x), min(c.x, d.x)) > 1e29f) return;
    if (max(max(a.m, b.m), max(c.m, d.m)) < 0.0f || (!J.fx && max(max(a.im, b.im), max(c.im, d.im)) < 0.0f)) return;   // dead corners hold -1e20
    // as many rays as the living corners' spread in pixels asks for
    float2 lo = float2(1e30f), hi = float2(-1e30f);
    if (a.x < 1e29f) { lo = min(lo, float2(a.x, a.y)); hi = max(hi, float2(a.x, a.y)); }
    if (b.x < 1e29f) { lo = min(lo, float2(b.x, b.y)); hi = max(hi, float2(b.x, b.y)); }
    if (c.x < 1e29f) { lo = min(lo, float2(c.x, c.y)); hi = max(hi, float2(c.x, c.y)); }
    if (d.x < 1e29f) { lo = min(lo, float2(d.x, d.y)); hi = max(hi, float2(d.x, d.y)); }
    if (hi.x < -float(J.W) || hi.y < -float(J.H) || lo.x > 2.0f * float(J.W) || lo.y > 2.0f * float(J.H)) return;   // far off the frame
    const int kk = clamp(int(ceil(1.2f * max(hi.x - lo.x, hi.y - lo.y))), 3, 5);
    float2 du = (bx.zw - bx.xy) / float(nc);
    float ce = du.x * du.y / (3.14159265f * P.R0 * P.R0) / float(kk * kk);
    float3 cc = float3(P.cmf[l * 3] * L[s].r, P.cmf[l * 3 + 1] * L[s].g, P.cmf[l * 3 + 2] * L[s].b) * ce;
    for (int k = 0; k < kk * kk; k++) {
      float2 u = bx.xy + du * (float2(float(cj), float(ci)) + (float2(float(k % kk), float(k / kk)) + 0.5f) / float(kk));
      float r[10];
      if (P.traceRay(P.gQ[g], P.pathP(g, s), l, u.x, u.y, L[s].tx, L[s].ty, J.fx ? 6 : 1, r) == 0) continue;
      if (J.fx) for (int c2 = 0; c2 < int(r[3]); c2++) r[2] *= apPoint(T, ap.ext, ap.ringing, float2(r[4 + 2 * c2], r[5 + 2 * c2]), slices[(g * 3 + c2) * J.nLam + l]);
      int mk = P.metalCrossing(P.gQ[g], P.gP[g]);
      if (mk >= 0) r[2] *= P.ringTex(P.gQ[g], P.pathP(g, s), mk, r[4 + 2 * mk], r[5 + 2 * mk], 0.1f, l);
      if (r[2] <= 0.0f) continue;
      float px = P.toPxX(r[0]) - 0.5f, py = P.toPxY(r[1]) - 0.5f;
      int ix = int(floor(px)), iy = int(floor(py));
      if (ix < 0 || iy < 0 || ix >= J.W - 1 || iy >= J.H - 1) continue;
      float fx = px - float(ix), fy = py - float(iy);
      for (int m = 0; m < 4; m++) {
        float3 v = cc * (r[2] * ((m & 1) ? fx : 1.0f - fx) * ((m >> 1) ? fy : 1.0f - fy));
        int o = ((iy + (m >> 1)) * J.W + ix + (m & 1)) * 3;
        atomic_fetch_add_explicit(&A[o], v.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&A[o + 1], v.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&A[o + 2], v.z, memory_order_relaxed);
      }
    }
    return;
  }
  if (max(max(a.m, b.m), max(c.m, d.m)) < 0.0f || !smallCell(a, b, c, d, J.minCell)) return;
  float x0 = min(min(a.x, b.x), min(c.x, d.x)), x1 = max(max(a.x, b.x), max(c.x, d.x));
  float y0 = min(min(a.y, b.y), min(c.y, d.y)), y1 = max(max(a.y, b.y), max(c.y, d.y));
  if (x1 < 0.0f || y1 < 0.0f || x0 > float(J.W) || y0 > float(J.H)) return;
  float2 e = cellSize(a, b, c, d);
  int ks = clamp(int(ceil(1.5f * e.x)), 1, 64), kt = clamp(int(ceil(1.5f * e.y)), 1, 64);
  float cellA = (bx.z - bx.x) * (bx.w - bx.y) / float(nc * nc) / (3.14159265f * P.R0 * P.R0) / float(ks * kt);
  int q = P.gQ[g], p = P.gP[g], ns = P.stopCrossings(q, p), mc = P.metalCrossing(q, p);
  float3 col = float3(P.cmf[l * 3] * L[s].r, P.cmf[l * 3 + 1] * L[s].g, P.cmf[l * 3 + 2] * L[s].b) * cellA;
  for (int jj = 0; jj < kt; jj++) for (int ii = 0; ii < ks; ii++) {
    float ss = (float(ii) + 0.5f) / float(ks), tt = (float(jj) + 0.5f) / float(kt);
    float4 f = float4((1 - ss) * (1 - tt), ss * (1 - tt), (1 - ss) * tt, ss * tt);
    if (dot(f, float4(a.m, b.m, c.m, d.m)) < 0.0f) continue;
    float tr = 1.0f;
    for (int k = 0; k < ns; k++) {
      float sx = dot(f, float4(a.s[2 * k], b.s[2 * k], c.s[2 * k], d.s[2 * k])), sy = dot(f, float4(a.s[2 * k + 1], b.s[2 * k + 1], c.s[2 * k + 1], d.s[2 * k + 1]));
      tr *= J.fx ? apPoint(T, ap.ext, ap.ringing, float2(sx, sy), slices[(g * 3 + k) * J.nLam + l]) : (mc < 0 ? float(P.irisOK(sx, sy)) : P.crossMargin(q, p, k, sx, sy) >= 0.0f ? 1.0f : 0.0f);
    }
    if (mc >= 0 && tr > 0.0f) {                              // the metal's surface, at the detail a pixel can show
      float2 sa = float2(a.s[2 * mc], a.s[2 * mc + 1]), sb = float2(b.s[2 * mc], b.s[2 * mc + 1]), sc = float2(c.s[2 * mc], c.s[2 * mc + 1]), sd = float2(d.s[2 * mc], d.s[2 * mc + 1]);
      float2 sm = f.x * sa + f.y * sb + f.z * sc + f.w * sd;
      tr *= P.ringTex(q, P.pathP(g, s), mc, sm.x, sm.y, max(length(sb - sa) / max(e.x, 0.05f), length(sc - sa) / max(e.y, 0.05f)), l);
    }
    if (tr <= 0.0f) continue;
    float px = dot(f, float4(a.x, b.x, c.x, d.x)) - 0.5f, py = dot(f, float4(a.y, b.y, c.y, d.y)) - 0.5f;
    int ix = int(floor(px)), iy = int(floor(py));
    if (ix < 0 || iy < 0 || ix >= J.W - 1 || iy >= J.H - 1) continue;
    float fx = px - float(ix), fy = py - float(iy);
    float3 v = col * (tr * dot(f, float4(a.w, b.w, c.w, d.w)));
    for (int k = 0; k < 4; k++) {
      float wt = ((k & 1) ? fx : 1.0f - fx) * ((k >> 1) ? fy : 1.0f - fy);
      int o = ((iy + (k >> 1)) * J.W + ix + (k & 1)) * 3;
      atomic_fetch_add_explicit(&A[o], v.x * wt, memory_order_relaxed);
      atomic_fetch_add_explicit(&A[o + 1], v.y * wt, memory_order_relaxed);
      atomic_fetch_add_explicit(&A[o + 2], v.z * wt, memory_order_relaxed);
    }
  }
}

)MSL";

static const char* kApMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void toTex(device const float* v [[buffer(0)]], constant uint2& ns [[buffer(1)]], texture2d_array<float, access::write> T [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  T.write(float4(v[id.y * ns.x + id.x]), id, ns.y);
}
)MSL";

struct GPU {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> probe = nil, probeBox = nil, trace = nil, splat = nil, toTex = nil;
  id<MTLRenderPipelineState> raster = nil;
  id<MTLBuffer> box = nil, ib = nil, vtx = nil, acc = nil, rd = nil, cx = nil, co = nil;
  id<MTLTexture> tex = nil, white = nil;
  std::string err;
  std::mutex lock;
};

static GPU& gpu() {
  static GPU* g = []() {
    GPU* G = new GPU;
    @autoreleasepool {
      G->dev = MTLCreateSystemDefaultDevice();
      if (!G->dev) { G->err = "no Metal device"; return G; }
      if (![G->dev supportsFamily:MTLGPUFamilyApple7]) { G->err = "needs an Apple Silicon GPU"; G->dev = nil; return G; }
      NSString* src = [NSString stringWithUTF8String:(std::string(kHead) + kTraceMSL + kBody).c_str()];
      NSError* e = nil;
      MTLCompileOptions* o = [MTLCompileOptions new];
      id<MTLLibrary> lib = [G->dev newLibraryWithSource:src options:o error:&e];
      if (!lib) { G->err = std::string("shader: ") + e.localizedDescription.UTF8String; G->dev = nil; return G; }
      auto comp = [&](NSString* n) { NSError* er = nil; id<MTLComputePipelineState> p = [G->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&er]; if (!p) G->err = er.localizedDescription.UTF8String; return p; };
      G->probe = comp(@"probe"); G->probeBox = comp(@"probeBox"); G->trace = comp(@"traceMesh"); G->splat = comp(@"splat");
      { NSError* er = nil; id<MTLLibrary> l2 = [G->dev newLibraryWithSource:[NSString stringWithUTF8String:kApMSL] options:[MTLCompileOptions new] error:&er];
        if (l2) G->toTex = [G->dev newComputePipelineStateWithFunction:[l2 newFunctionWithName:@"toTex"] error:&er]; else G->err = er.localizedDescription.UTF8String; }
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [lib newFunctionWithName:@"vmain"]; d.fragmentFunction = [lib newFunctionWithName:@"fmain"];
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
      d.colorAttachments[0].blendingEnabled = YES;
      d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne; d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
      d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne; d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
      G->raster = [G->dev newRenderPipelineStateWithDescriptor:d error:&e];
      if (!G->raster) G->err = e.localizedDescription.UTF8String;
      if (!G->err.empty()) { G->dev = nil; return G; }
      G->queue = [G->dev newCommandQueue];
    }
    return G;
  }();
  return *g;
}

bool gpuAvailable(std::string& name) {
  GPU& G = gpu();
  name = G.dev ? std::string(G.dev.name.UTF8String) : G.err;
  return G.dev != nil;
}

static id<MTLBuffer> ensure(GPU& G, __strong id<MTLBuffer>& b, size_t n) {
  if (!b || b.length < n) b = [G.dev newBufferWithLength:n options:MTLResourceStorageModeShared];
  return b;
}

bool gpuGhosts(const void* params, size_t paramBytes, const GpuJob& job, const std::vector<GpuLight>& lights,
                 std::vector<float>& out, std::string& err, const std::function<bool()>& aborted, const GpuAperture* ap) {
  GPU& G = gpu();
  if (!G.dev) { err = G.err; return false; }
  std::lock_guard<std::mutex> lk(G.lock);
  const int W = job.W, H = job.H;
  struct Job { int N, nGhosts, nLam, W, H, probe; float minCell; int fx; };
  const int fx = ap && ap->impl ? 1 : 0;
  struct { float half, ringing; } apU{fx ? ap->half : 1.0f, fx ? ap->ringing : 0.0f};
  auto done = [&](id<MTLCommandBuffer> cb) { [cb commit]; [cb waitUntilCompleted]; if (cb.error) { err = cb.error.localizedDescription.UTF8String; return false; } return true; };
  @autoreleasepool {
    if (!G.tex || int(G.tex.width) != W || int(G.tex.height) != H) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:W height:H mipmapped:NO];
      d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate;
      G.tex = [G.dev newTextureWithDescriptor:d];
    }
    ensure(G, G.acc, size_t(W) * H * 12); ensure(G, G.rd, size_t(W) * H * 16);
    std::memset(G.acc.contents, 0, size_t(W) * H * 12);
    id<MTLBuffer> P = [G.dev newBufferWithBytes:params length:paramBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> Lb = [G.dev newBufferWithBytes:lights.data() length:std::max<size_t>(1, lights.size()) * sizeof(GpuLight) options:MTLResourceStorageModeShared];
    const size_t nsg = lights.size() * job.nGhosts;
    if (!nsg) return true;
    ensure(G, G.box, nsg * 16);
    ensure(G, G.vtx, size_t(128) << 20);
    if (!G.white) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor new];
      d.textureType = MTLTextureType2DArray; d.pixelFormat = MTLPixelFormatR16Float; d.width = d.height = 1; d.arrayLength = 1; d.usage = MTLTextureUsageShaderRead;
      G.white = [G.dev newTextureWithDescriptor:d];
    }
    id<MTLTexture> apT = fx ? (__bridge id<MTLTexture>)ap->impl.get() : G.white;
    const float zero = 0.0f;
    id<MTLBuffer> sl = fx && !ap->slices.empty() ? [G.dev newBufferWithBytes:ap->slices.data() length:ap->slices.size() * 4 options:MTLResourceStorageModeShared]
                                                 : [G.dev newBufferWithBytes:&zero length:4 options:MTLResourceStorageModeShared];
    auto setC = [&](id<MTLComputeCommandEncoder> c, const Job& J) {
      [c setBuffer:sl offset:0 atIndex:7]; [c setBytes:&apU length:sizeof apU atIndex:8]; [c setTexture:apT atIndex:0];
      [c setBuffer:P offset:0 atIndex:0]; [c setBuffer:Lb offset:0 atIndex:1]; [c setBytes:&J length:sizeof J atIndex:2];
      [c setBuffer:G.box offset:0 atIndex:3]; [c setBuffer:G.vtx offset:0 atIndex:4];
    };
    {   // where each ghost's rays survive: boxes of probe-grid indices, then mm
      ensure(G, G.ib, nsg * 32);
      int* ib = (int*)G.ib.contents;
      for (size_t k = 0; k < nsg; ++k) { ib[k * 8] = ib[k * 8 + 1] = ib[k * 8 + 4] = ib[k * 8 + 5] = 1 << 30; ib[k * 8 + 2] = ib[k * 8 + 3] = ib[k * 8 + 6] = ib[k * 8 + 7] = -(1 << 30); }
      Job J{0, job.nGhosts, job.nLam, W, H, job.probe, job.minCell, fx};
      id<MTLCommandBuffer> cb = [G.queue commandBuffer];
      id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
      setC(c, J);
      [c setBuffer:G.ib offset:0 atIndex:3];
      [c setComputePipelineState:G.probe];
      [c dispatchThreads:MTLSizeMake(nsg * job.probe * job.probe * 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];   // < 2^32
      [c endEncoding];
      if (!done(cb)) return false;
      float* b = (float*)G.box.contents;
      const float R0 = job.R0, cell = 2.0f * R0 / float(job.probe);
      auto mm = [&](float i) { return ((i + 0.5f) / float(job.probe) * 2.0f - 1.0f) * R0; };
      for (size_t k = 0; k < nsg; ++k) {
        if (ib[k * 8 + 2] < 0) { b[k * 4] = b[k * 4 + 1] = 1; b[k * 4 + 2] = b[k * 4 + 3] = 0; continue; }
        for (int c = 0; c < 2; ++c) {
          b[k * 4 + c] = std::max(mm(float(ib[k * 8 + c])) - 1.5f * cell, -R0);
          b[k * 4 + 2 + c] = std::min(mm(float(ib[k * 8 + 2 + c])) + 1.5f * cell, R0);
        }
      }
      // the narrow ones, looked at again over their own boxes, which grow or close in on them (gl_gpu.h)
      for (int round = 0; round < kLooks && job.refine > 1; ++round) {
        std::vector<int> ids; std::vector<float> rb;
        for (size_t k = 0; k < nsg; ++k) if (probeNarrow(ib + k * 8)) { ids.push_back(int(k)); rb.insert(rb.end(), b + k * 4, b + k * 4 + 4); }
        if (ids.empty()) break;
        if (aborted && aborted()) { err = "aborted"; return false; }
        std::vector<int> rh(ids.size() * 8);
        for (size_t k = 0; k < ids.size(); ++k) { rh[k * 8] = rh[k * 8 + 1] = rh[k * 8 + 4] = rh[k * 8 + 5] = 1 << 30; rh[k * 8 + 2] = rh[k * 8 + 3] = rh[k * 8 + 6] = rh[k * 8 + 7] = -(1 << 30); }
        id<MTLBuffer> rl = [G.dev newBufferWithBytes:ids.data() length:ids.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ri = [G.dev newBufferWithBytes:rh.data() length:rh.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> rbx = [G.dev newBufferWithBytes:rb.data() length:rb.size() * 4 options:MTLResourceStorageModeShared];
        Job J1{0, job.nGhosts, job.nLam, W, H, job.refine, job.minCell, fx};
        id<MTLCommandBuffer> cb2 = [G.queue commandBuffer];
        id<MTLComputeCommandEncoder> c2 = [cb2 computeCommandEncoder];
        setC(c2, J1);
        [c2 setBuffer:ri offset:0 atIndex:3]; [c2 setBuffer:rbx offset:0 atIndex:4]; [c2 setBuffer:rl offset:0 atIndex:5];
        [c2 setComputePipelineState:G.probeBox];
        [c2 dispatchThreads:MTLSizeMake(ids.size() * size_t(job.refine) * job.refine * 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [c2 endEncoding];
        if (!done(cb2)) return false;
        const int* r = (const int*)ri.contents;
        for (size_t k = 0; k < ids.size(); ++k) probeRefined(b + size_t(ids[k]) * 4, ib + size_t(ids[k]) * 8, r + k * 8, job.refine, R0);
      }
    }
    // the survivors, by mesh size: the ray spacing (as the CPU renderer's), but no finer than job.cellPx pixels a cell over
    // the ghost's size on the sensor, in ~1.25x steps (the same rule as gl_cuda.cu's meshSize)
    const float* bx = (const float*)G.box.contents;
    const int* pbx = (const int*)G.ib.contents;
    std::vector<std::pair<int, int>> alive;
    for (size_t k = 0; k < nsg; ++k) {
      const float* b = bx + k * 4; const int* pb = pbx + k * 8 + 4;
      if (b[0] > b[2]) continue;
      const float ext = std::max(b[2] - b[0], b[3] - b[1]);
      int N = int(ext / std::max(job.spacing, 1e-6f)) + 1, c = 9;
      if (job.cellPx > 0 && pb[2] >= pb[0]) {
        const float span = float(std::min(3 * std::max(W, H), std::max(pb[2] - pb[0], pb[3] - pb[1])));
        N = std::min(N, std::max(job.minMesh, int(span / job.cellPx) + 2));
      }
      while (c < N) c = std::max(c + 4, (c * 5 / 4) / 4 * 4 + 1);
      alive.push_back({std::min(job.N, c), int(k)});
    }
    std::sort(alive.begin(), alive.end(), [](auto& a, auto& b) { return a.first < b.first; });
    if (alive.empty()) return true;
    struct Batch { int N; size_t n, off; id<MTLBuffer> list; };
    const size_t budget = size_t(192) << 20;
    ensure(G, G.vtx, budget);
    bool first = true;
    for (size_t at = 0; at < alive.size();) {
      if (aborted && aborted()) { err = "aborted"; return false; }
      @autoreleasepool {
        // one pass: as many meshes as the vertex buffer holds
        std::vector<Batch> bs;
        size_t used = 0;
        while (at < alive.size()) {
          const int N = alive[at].first;
          const size_t per = size_t(job.nLam) * N * N * sizeof(float) * 11;
          size_t n = 0;
          while (at + n < alive.size() && alive[at + n].first == N && (used + (n + 1) * per <= G.vtx.length || (used == 0 && n == 0))) ++n;
          if (!n) break;
          std::vector<int> ids(n);
          for (size_t k = 0; k < n; ++k) ids[k] = alive[at + k].second;
          bs.push_back({N, n, used, [G.dev newBufferWithBytes:ids.data() length:n * 4 options:MTLResourceStorageModeShared]});
          used += n * per; at += n;
        }
        ensure(G, G.vtx, used);
        id<MTLCommandBuffer> cb = [G.queue commandBuffer];
        {
          id<MTLComputeCommandEncoder> c = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
          for (int pass = 0; pass < 2; ++pass) {
            for (const Batch& b : bs) {
              Job J{b.N, job.nGhosts, job.nLam, W, H, job.probe, job.minCell, fx};
              setC(c, J);
              [c setBuffer:G.vtx offset:b.off atIndex:4];
              [c setBuffer:b.list offset:0 atIndex:6];
              [c setBuffer:G.acc offset:0 atIndex:5];
              [c setComputePipelineState:pass ? G.splat : G.trace];
              const size_t side = pass ? b.N - 1 : b.N;
              [c dispatchThreads:MTLSizeMake(b.n * job.nLam * side * side, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (!pass) [c memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
          [c endEncoding];
        }
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = G.tex;
        rp.colorAttachments[0].loadAction = first ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
        [r setRenderPipelineState:G.raster];
        [r setVertexBuffer:P offset:0 atIndex:0]; [r setVertexBuffer:Lb offset:0 atIndex:1]; [r setVertexBuffer:G.box offset:0 atIndex:3];
        [r setFragmentBuffer:P offset:0 atIndex:0]; [r setFragmentBuffer:sl offset:0 atIndex:7]; [r setFragmentBytes:&apU length:sizeof apU atIndex:8]; [r setFragmentTexture:apT atIndex:0];
        for (const Batch& b : bs) {
          Job J{b.N, job.nGhosts, job.nLam, W, H, job.probe, job.minCell, fx};
          [r setVertexBytes:&J length:sizeof J atIndex:2]; [r setFragmentBytes:&J length:sizeof J atIndex:2];
          [r setVertexBuffer:G.vtx offset:b.off atIndex:4];
          [r setVertexBuffer:b.list offset:0 atIndex:6]; [r setFragmentBuffer:b.list offset:0 atIndex:6];
          [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:size_t(b.N - 1) * (b.N - 1) * 6 instanceCount:b.n * job.nLam];
        }
        [r endEncoding];
        if (at >= alive.size()) {
          id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
          [bl copyFromTexture:G.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                     toBuffer:G.rd destinationOffset:0 destinationBytesPerRow:size_t(W) * 16 destinationBytesPerImage:size_t(W) * H * 16];
          [bl endEncoding];
        }
        if (!done(cb)) return false;
        first = false;
      }
    }
    float* out_ = out.data();
    const float* t = (const float*)G.rd.contents;
    const float* a = (const float*)G.acc.contents;
    dispatch_apply(size_t(H), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
      float* o = out_ + y * W * 3;
      for (size_t i = y * W; i < (y + 1) * W; ++i, o += 3)
        for (int c = 0; c < 3; ++c) o[c] += t[i * 4 + c] + a[i * 3 + c];
    });
  }
  return true;
}

// ---- the per-pixel convolution: Apple's GPU FFT (real <-> Hermitian), kernel spectra kept on the GPU
struct KernelImpl { id<MTLBuffer> k[3]; int w, h; };
struct ConvGraph {
  MPSGraph *fwd = nil, *full = nil;
  MPSGraphTensor *fx = nil, *fo = nil, *x = nil, *kt = nil, *o = nil;
};
static bool convGraph(int w, int h, ConvGraph& out) {
  static std::map<std::pair<int, int>, ConvGraph> cache;
  auto it = cache.find({w, h});
  if (it != cache.end()) { out = it->second; return true; }
  if (@available(macOS 14.0, *)) {
    ConvGraph c;
    MPSGraphFFTDescriptor* df = [MPSGraphFFTDescriptor descriptor];
    MPSGraphFFTDescriptor* di = [MPSGraphFFTDescriptor descriptor];
    di.inverse = YES; di.scalingMode = MPSGraphFFTScalingModeSize;
    c.fwd = [MPSGraph new];
    c.fx = [c.fwd placeholderWithShape:@[@(h), @(w)] dataType:MPSDataTypeFloat32 name:nil];
    c.fo = [c.fwd realToHermiteanFFTWithTensor:c.fx axes:@[@0, @1] descriptor:df name:nil];
    c.full = [MPSGraph new];
    c.x = [c.full placeholderWithShape:@[@(h), @(w)] dataType:MPSDataTypeFloat32 name:nil];
    c.kt = [c.full placeholderWithShape:@[@(h), @(w / 2 + 1)] dataType:MPSDataTypeComplexFloat32 name:nil];
    MPSGraphTensor* f = [c.full realToHermiteanFFTWithTensor:c.x axes:@[@0, @1] descriptor:df name:nil];
    c.o = [c.full HermiteanToRealFFTWithTensor:[c.full multiplicationWithPrimaryTensor:f secondaryTensor:c.kt name:nil] axes:@[@0, @1] descriptor:di name:nil];
    if (cache.size() > 24) cache.clear();
    cache[{w, h}] = c; out = c;
    return true;
  }
  return false;
}
static MPSGraphTensorData* td(id<MTLBuffer> b, NSArray<NSNumber*>* shape, MPSDataType t) { return [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:shape dataType:t]; }

// Run a graph to its end. False when the GPU didn't finish it: macOS cancels jobs while the GPU is swamped, and a plain
// run says nothing, so its result would be a wrong picture.
static bool runGraph(id<MTLCommandQueue> q, MPSGraph* g, MPSGraphTensorDataDictionary* feeds, MPSGraphTensorDataDictionary* results, std::string& err) {
  MPSGraphExecutionDescriptor* d = [MPSGraphExecutionDescriptor new];
  dispatch_semaphore_t end = dispatch_semaphore_create(0); __block NSError* e = nil;
  d.waitUntilCompleted = NO; d.completionHandler = ^(MPSGraphTensorDataDictionary*, NSError* er) { e = er; dispatch_semaphore_signal(end); };
  [g runAsyncWithMTLCommandQueue:q feeds:feeds targetOperations:nil resultsDictionary:results executionDescriptor:d];
  dispatch_semaphore_wait(end, DISPATCH_TIME_FOREVER);
  if (e) { err = std::string("the GPU didn't finish: ") + (e.localizedDescription.UTF8String ? e.localizedDescription.UTF8String : ""); return false; }
  return true;
}
static bool finish(id<MTLCommandBuffer> cb, std::string& err) {
  [cb commit]; [cb waitUntilCompleted];
  if (cb.error) { err = std::string("the GPU didn't finish: ") + cb.error.localizedDescription.UTF8String; return false; }
  return true;
}

bool gpuKernel(const Kernel& K, int fw, int fh, GpuKernel& out, std::string& err) {
  GPU& G = gpu();
  if (!G.dev) { err = G.err; return false; }
  std::lock_guard<std::mutex> lk(G.lock);
  const int w = fftSize(fw + std::max(K.cx, K.w - 1 - K.cx)), h = fftSize(fh + std::max(K.cy, K.h - 1 - K.cy));
  @autoreleasepool {
    ConvGraph g;
    if (!convGraph(w, h, g)) { err = "needs macOS 14"; return false; }
    auto I = std::make_shared<KernelImpl>();
    I->w = w; I->h = h;
    id<MTLBuffer> x = [G.dev newBufferWithLength:size_t(w) * h * 4 options:MTLResourceStorageModeShared];
    for (int c = 0; c < 3; ++c) {
      float* p = (float*)x.contents;
      std::memset(p, 0, x.length);
      const float* a = K.a.data();
      const int kw = K.w, cx = K.cx, cy = K.cy;
      dispatch_apply(size_t(K.h), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
        const int Y = ((int(y) - cy) % h + h) % h;
        for (int xx = 0; xx < kw; ++xx) { const int X = ((xx - cx) % w + w) % w; p[size_t(Y) * w + X] += a[(y * kw + xx) * 3 + c]; }
      });
      I->k[c] = [G.dev newBufferWithLength:size_t(w / 2 + 1) * h * 8 options:MTLResourceStorageModeShared];
      NSArray* cs = @[@(h), @(w / 2 + 1)];
      if (!runGraph(G.queue, g.fwd, @{g.fx : td(x, @[@(h), @(w)], MPSDataTypeFloat32)},
                    @{g.fo : td(I->k[c], cs, MPSDataTypeComplexFloat32)}, err)) return false;
    }
    out.impl = I; out.fw = fw; out.fh = fh;
  }
  return true;
}

bool gpuConvolve(const GpuKernel& k, const std::vector<float>& src, std::vector<float>& out, std::string& err) {
  GPU& G = gpu();
  if (!G.dev || !k.impl) { err = "no kernel"; return false; }
  std::lock_guard<std::mutex> lk(G.lock);
  auto I = std::static_pointer_cast<KernelImpl>(k.impl);
  const int w = I->w, h = I->h, W = k.fw, H = k.fh;
  @autoreleasepool {
    ConvGraph g;
    if (!convGraph(w, h, g)) { err = "needs macOS 14"; return false; }
    ensure(G, G.cx, size_t(w) * h * 4); ensure(G, G.co, size_t(w) * h * 4);
    NSArray *rs = @[@(h), @(w)], *cs = @[@(h), @(w / 2 + 1)];
    const float* s = src.data(); float* o = out.data();
    float* px = (float*)G.cx.contents; const float* po = (const float*)G.co.contents;
    auto q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int c = 0; c < 3; ++c) {
      dispatch_apply(size_t(h), q, ^(size_t y) {
        float* r = px + y * w;
        if (int(y) >= H) { std::memset(r, 0, size_t(w) * 4); return; }
        for (int x = 0; x < W; ++x) r[x] = s[(y * W + x) * 3 + c];
        std::memset(r + W, 0, size_t(w - W) * 4);
      });
      if (!runGraph(G.queue, g.full, @{g.x : td(G.cx, rs, MPSDataTypeFloat32), g.kt : td(I->k[c], cs, MPSDataTypeComplexFloat32)},
                    @{g.o : td(G.co, rs, MPSDataTypeFloat32)}, err)) return false;
      dispatch_apply(size_t(H), q, ^(size_t y) { for (int x = 0; x < W; ++x) o[(y * W + x) * 3 + c] += po[y * w + x]; });
    }
  }
  return true;
}

// ---- the near field: |Fresnel transform|^2 of the aperture raster for a list of tau = lambda z (mm^2), as a texture array.
// Slice 0 is the plain aperture. Kept on the GPU.
bool gpuNearField(const std::vector<cf>& A, int n, double half, const std::vector<double>& taus, GpuAperture& out, std::string& err) {
  GPU& G = gpu();
  if (!G.dev) { err = G.err; return false; }
  if (@available(macOS 14.0, *)) {} else { err = "needs macOS 14"; return false; }
  std::lock_guard<std::mutex> lk(G.lock);
  if (@available(macOS 14.0, *)) @autoreleasepool {
    MTLTextureDescriptor* d = [MTLTextureDescriptor new];
    d.textureType = MTLTextureType2DArray; d.pixelFormat = MTLPixelFormatR16Float; d.width = d.height = n; d.arrayLength = taus.size() + 1;
    d.mipmapLevelCount = 1 + int(std::floor(std::log2(n))); d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> T = [G.dev newTextureWithDescriptor:d];
    if (!T) { err = "no memory for the aperture"; return false; }
    id<MTLBuffer> a = [G.dev newBufferWithBytes:A.data() length:A.size() * 8 options:MTLResourceStorageModeShared];
    id<MTLBuffer> v = [G.dev newBufferWithLength:size_t(n) * n * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> F = [G.dev newBufferWithLength:size_t(n) * n * 8 options:MTLResourceStorageModePrivate];
    // q^2 in cycles^2 / mm^2, in FFT order
    id<MTLBuffer> q2 = [G.dev newBufferWithLength:size_t(n) * n * 4 options:MTLResourceStorageModeShared];
    const double dq = 1.0 / (2 * half);
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) { const double qx = (x < n / 2 ? x : x - n) * dq, qy = (y < n / 2 ? y : y - n) * dq; ((float*)q2.contents)[size_t(y) * n + x] = float(qx * qx + qy * qy); }
    NSArray *sh = @[@(n), @(n)], *one = @[@1];
    MPSGraph* g1 = [MPSGraph new];
    MPSGraphFFTDescriptor *df = [MPSGraphFFTDescriptor descriptor], *di = [MPSGraphFFTDescriptor descriptor];
    di.inverse = YES; di.scalingMode = MPSGraphFFTScalingModeSize;
    MPSGraphTensor* x1 = [g1 placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:nil];
    MPSGraphTensor* f1 = [g1 fastFourierTransformWithTensor:x1 axes:@[@0, @1] descriptor:df name:nil];
    if (!runGraph(G.queue, g1, @{x1 : td(a, sh, MPSDataTypeComplexFloat32)},
                    @{f1 : td(F, sh, MPSDataTypeComplexFloat32)}, err)) return false;
    MPSGraph* g = [MPSGraph new];
    MPSGraphTensor* ft = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:nil];
    MPSGraphTensor* qt = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* tau = [g placeholderWithShape:one dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* lim = [g placeholderWithShape:one dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* ph = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qt secondaryTensor:tau name:nil] secondaryTensor:[g constantWithScalar:-M_PI dataType:MPSDataTypeFloat32] name:nil];
    // the transfer function is sampled finely enough only up to q = half / tau: fade out to there
    MPSGraphTensor* ratio = [g divisionWithPrimaryTensor:[g squareRootWithTensor:qt name:nil] secondaryTensor:lim name:nil];
    MPSGraphTensor* fade = [g clampWithTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] secondaryTensor:ratio name:nil] secondaryTensor:[g constantWithScalar:5.0 dataType:MPSDataTypeFloat32] name:nil]
                               minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] maxValueTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor* Ht = [g complexTensorWithRealTensor:[g multiplicationWithPrimaryTensor:[g cosWithTensor:ph name:nil] secondaryTensor:fade name:nil]
                                        imaginaryTensor:[g multiplicationWithPrimaryTensor:[g sinWithTensor:ph name:nil] secondaryTensor:fade name:nil] name:nil];
    MPSGraphTensor* u = [g fastFourierTransformWithTensor:[g multiplicationWithPrimaryTensor:ft secondaryTensor:Ht name:nil] axes:@[@0, @1] descriptor:di name:nil];
    MPSGraphTensor *re = [g realPartOfTensor:u name:nil], *im = [g imaginaryPartOfTensor:u name:nil];
    MPSGraphTensor* o = [g additionWithPrimaryTensor:[g squareWithTensor:re name:nil] secondaryTensor:[g squareWithTensor:im name:nil] name:nil];
    auto put = [&](int slice) -> bool {
      id<MTLCommandBuffer> cb = [G.queue commandBuffer];
      id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
      const uint32_t ns[2] = {uint32_t(n), uint32_t(slice)};
      [c setComputePipelineState:G.toTex]; [c setBuffer:v offset:0 atIndex:0]; [c setBytes:ns length:8 atIndex:1]; [c setTexture:T atIndex:0];
      [c dispatchThreads:MTLSizeMake(n, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      [c endEncoding]; return finish(cb, err);
    };
    for (size_t i = 0; i < A.size(); ++i) ((float*)v.contents)[i] = std::norm(A[i]);
    if (!put(0)) return false;
    float tv[1], lv[1];
    for (size_t k = 0; k < taus.size(); ++k) @autoreleasepool {
      tv[0] = float(taus[k]); lv[0] = float(std::min(half / taus[k], 0.5 * n / (2 * half) * 1.5));
      id<MTLBuffer> tb = [G.dev newBufferWithBytes:tv length:4 options:MTLResourceStorageModeShared], lb = [G.dev newBufferWithBytes:lv length:4 options:MTLResourceStorageModeShared];
      if (!runGraph(G.queue, g, @{ft : td(F, sh, MPSDataTypeComplexFloat32), qt : td(q2, sh, MPSDataTypeFloat32), tau : td(tb, one, MPSDataTypeFloat32), lim : td(lb, one, MPSDataTypeFloat32)},
                    @{o : td(v, sh, MPSDataTypeFloat32)}, err)) return false;
      if (!put(int(k) + 1)) return false;
    }
    id<MTLCommandBuffer> cb = [G.queue commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b generateMipmapsForTexture:T]; [b endEncoding]; if (!finish(cb, err)) return false;
    out.impl = std::shared_ptr<void>((__bridge_retained void*)T, [](void* t) { CFRelease(t); });
    out.half = float(half);
  }
  return true;
}

// |FFT|^2 of an n x n complex raster (the far field)
bool gpuPower(const std::vector<cf>& A, int n, int bin, std::vector<float>& out) {
  std::string err;                                      // (a failure: the caller does it on the CPU)
  GPU& G = gpu();
  if (!G.dev || bin < 1 || n % bin) return false;
  std::lock_guard<std::mutex> lk(G.lock);
  if (@available(macOS 14.0, *)) @autoreleasepool {
    static MPSGraph* g = nil; static MPSGraphTensor *x = nil, *o = nil; static int gn = 0, gb = 0;
    const int nb = n / bin;
    if (gn != n || gb != bin) {                       // |FFT|^2, summed over bin x bin blocks on the GPU
      g = [MPSGraph new]; gn = n; gb = bin;
      x = [g placeholderWithShape:@[@(n), @(n)] dataType:MPSDataTypeComplexFloat32 name:nil];
      MPSGraphTensor* f = [g fastFourierTransformWithTensor:x axes:@[@0, @1] descriptor:[MPSGraphFFTDescriptor descriptor] name:nil];
      MPSGraphTensor* p = [g additionWithPrimaryTensor:[g squareWithTensor:[g realPartOfTensor:f name:nil] name:nil] secondaryTensor:[g squareWithTensor:[g imaginaryPartOfTensor:f name:nil] name:nil] name:nil];
      if (bin > 1) {
        p = [g reshapeTensor:p withShape:@[@(nb), @(bin), @(nb), @(bin)] name:nil];
        p = [g reductionSumWithTensor:p axes:@[@1, @3] name:nil];
        p = [g reshapeTensor:p withShape:@[@(nb), @(nb)] name:nil];
      }
      o = p;
    }
    id<MTLBuffer> a = [G.dev newBufferWithBytes:A.data() length:A.size() * 8 options:MTLResourceStorageModeShared];
    id<MTLBuffer> r = [G.dev newBufferWithLength:size_t(nb) * nb * 4 options:MTLResourceStorageModeShared];
    if (!runGraph(G.queue, g, @{x : td(a, @[@(n), @(n)], MPSDataTypeComplexFloat32)},
                    @{o : td(r, @[@(nb), @(nb)], MPSDataTypeFloat32)}, err)) return false;
    out.assign((const float*)r.contents, (const float*)r.contents + size_t(nb) * nb);
    return true;
  }
  return false;
}

// a slice back on the CPU (tests)
bool gpuReadSlice(const GpuAperture& ap, int slice, std::vector<float>& out) {
  GPU& G = gpu();
  if (!G.dev || !ap.impl) return false;
  std::lock_guard<std::mutex> lk(G.lock);
  id<MTLTexture> T = (__bridge id<MTLTexture>)ap.impl.get();
  const int n = int(T.width);
  id<MTLBuffer> b = [G.dev newBufferWithLength:size_t(n) * n * 2 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [G.queue commandBuffer];
  id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
  [e copyFromTexture:T sourceSlice:slice sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(n, n, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:n * 2 destinationBytesPerImage:size_t(n) * n * 2];
  [e endEncoding]; std::string err; if (!finish(cb, err)) return false;
  out.resize(size_t(n) * n);
  const __fp16* p = (const __fp16*)b.contents;
  for (size_t i = 0; i < out.size(); ++i) out[i] = p[i];
  return true;
}

}  // namespace glc
