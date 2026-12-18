"""
Blink kernels for the GhostLight Nuke node.

GhostLight's ghost pass is a SCATTER (each traced ray lands where the optics
send it), and a BlinkScript can only write the pixel it is computing. So the
node GATHERS: every output pixel finds the pupil points whose ghost rays land
on it, and sums their energy.

    GLmesh    traces a coarse pupil grid per ghost and wavelength WITHOUT the
              rims and iris: a smooth map pupil -> sensor (plus where the clipped
              ray survives, for culling)
    GLstats   each ghost's extent on the sensor
    GLtiles   per ghost, a tile grid over that extent; each tile stores the
              index range of mesh cells that can land in it
    GLgather  per output pixel: the cells of every ghost covering the pixel
              (overlapping sheets at caustics each count), the pupil point from
              the cell's bilinear inverse, optionally a Newton step on the exact
              trace, then the EXACT clipped trace there -- so vignetting edges and
              the iris polygon are sharp at full resolution -- and the energy
                  w / (pi R0^2 |det J|)          (J = d(pixel)/d(pupil mm))
              the per-pixel form of the CPU raster renderer's quad deposit
              (cell weight h^2/(pi R0^2) spread over the quad's pixel area).
    GLstar    the aperture-diffraction starburst at the light, analytic far
              field of the iris (tools/starburst.py), per pixel.

All five share one block of optics (TRACE below), the GPU mirror of
optics.trace(), and one init() that solves the light's direction from its
position in the frame and sizes the iris for the f-number.

Blink rules followed here: no structs, pointers, recursion, switch, enums or
variable-length arrays; functions take arrays to return several values;
locals are only assigned in init(); params are read-only.
"""

MS = 48      # surfaces
ML = 16      # wavelengths
MG = 96      # ghost paths
NT = 8       # asphere terms per surface
ME = 32      # iris edges / arcs for the starburst
BS = 4       # mesh cells per block side (GLblocks)

COMMON_PARAMS = r"""
  int nS; int stopIdx; int nL; int nG;
  float sZ[@MS@]; float sR[@MS@]; float sK[@MS@]; float sT[@MSNT@]; int sForm[@MS@]; float sRoll[@MS@];
  float sSA[@MS@]; int sCoat[@MS@]; int sLayers[@MS@]; float sTint[@MS3@]; float sStrength[@MS@];
  float sN[@MSML@];
  float lam[@ML@]; float cmf[@ML3@];
  int gQ[@MG@]; int gP[@MG@];
  int blades; float irisRot; float fnoOpen; float fno; int clearStop;
  float halfX; float halfY; float fmtW; float fmtH;
  float lightX; float lightY; float efl; float mEP;
  int aimMode; float aimTX; float aimTY;
  float lightSize; int smoothSpec;
"""

COMMON_DEFINE = r"""
    defineParam(nS, "nS", 0); defineParam(stopIdx, "stopIdx", 0); defineParam(nL, "nL", 8); defineParam(nG, "nG", 0);
    defineParam(sZ, "sZ"); defineParam(sR, "sR"); defineParam(sK, "sK"); defineParam(sT, "sT"); defineParam(sForm, "sForm");
    defineParam(sRoll, "sRoll"); defineParam(sSA, "sSA"); defineParam(sCoat, "sCoat"); defineParam(sLayers, "sLayers");
    defineParam(sTint, "sTint"); defineParam(sStrength, "sStrength"); defineParam(sN, "sN");
    defineParam(lam, "lam"); defineParam(cmf, "cmf"); defineParam(gQ, "gQ"); defineParam(gP, "gP");
    defineParam(blades, "blades", 0); defineParam(irisRot, "irisRot", 0.35f); defineParam(fnoOpen, "fnoOpen", 2.0f);
    defineParam(fno, "fno", 2.0f); defineParam(clearStop, "clearStop", 1);
    defineParam(halfX, "halfX", 18.0f); defineParam(halfY, "halfY", 12.0f); defineParam(fmtW, "fmtW", 1920.0f); defineParam(fmtH, "fmtH", 1080.0f);
    defineParam(lightX, "lightX", 960.0f); defineParam(lightY, "lightY", 540.0f); defineParam(efl, "efl", 50.0f);
    defineParam(mEP, "mEP", 1.0f);
    defineParam(aimMode, "aimMode", 0); defineParam(aimTX, "aimTX", 0.0f); defineParam(aimTY, "aimTY", 0.0f);
    defineParam(lightSize, "lightSize", 0.0f); defineParam(smoothSpec, "smoothSpec", 0);
"""

COMMON_LOCALS = r"""
  float tX; float tY; float irisSemi; float irisClear; float R0; float pbox[4];
"""

# The optics. Every function mirrors optics.py line for line.
TRACE = r"""
  float sag(int k, float r) {
    float R = sR[k];
    float invR = R != 0.0f ? 1.0f / R : 0.0f;
    float r2 = r * r;
    float D = 1.0f - (1.0f + sK[k]) * invR * invR * r2;
    if (D <= 0.0f) return 1e30f;
    float z = invR * r2 / (1.0f + sqrt(D));
    float rp = r2 * r2;
    for (int i = 0; i < @NT@; i++) { z += sT[k * @NT@ + i] * rp; rp *= r2; }
    return z;
  }

  // d(sag)/dr, exact (a finite difference is noise in 32-bit float on the GPU)
  float dsag(int k, float r) {
    float R = sR[k];
    float c = R != 0.0f ? 1.0f / R : 0.0f;
    float D = 1.0f - (1.0f + sK[k]) * c * c * r * r;
    if (D <= 0.0f) return 0.0f;
    float g = c * r / sqrt(D);
    float rp = r * r * r;
    for (int i = 0; i < @NT@; i++) { g += float(2 * i + 4) * sT[k * @NT@ + i] * rp; rp *= r * r; }
    return g;
  }

  // nearest valid root to the vertex among roots ahead of the ray; -1 if none
  float pickRoot(float t1, float t2, float pz, float dz, float zv) {
    bool v1 = t1 > 1e-7f;
    bool v2 = t2 > 1e-7f;
    bool closer2 = fabs(pz + t2 * dz - zv) < fabs(pz + t1 * dz - zv);
    if (v2 && (!v1 || closer2)) return t2;
    if (v1) return t1;
    return -1.0f;
  }

  // intersect surface k: h = hit, n = unit normal against the ray. 1 = ok.
  int isect(int k, float p[], float d[], float h[], float n[]) {
    float zv = sZ[k];
    float R = sR[k];
    int form = sForm[k];
    float t = -1.0f;
    if ((form == 2 || form == 3) && R != 0.0f) {
      float a0 = sRoll[k] * 0.017453292519943295f;
      float c = cos(a0);
      float s = sin(a0);
      float lx = c * p[0] + s * p[1];
      float ly = -s * p[0] + c * p[1];
      float ldx = c * d[0] + s * d[1];
      float ldy = -s * d[0] + c * d[1];
      float pu = form == 2 ? lx : ly;
      float du = form == 2 ? ldx : ldy;
      float zc = zv + R;
      float pv = p[2] - zc;
      float aa = du * du + d[2] * d[2];
      float bb = pu * du + pv * d[2];
      float cc = pu * pu + pv * pv - R * R;
      float disc = bb * bb - aa * cc;
      if (disc < 0.0f || fabs(aa) < 1e-15f) return 0;
      float sq = sqrt(disc);
      t = pickRoot((-bb - sq) / aa, (-bb + sq) / aa, p[2], d[2], zv);
      if (t < 0.0f) return 0;
      h[0] = p[0] + t * d[0]; h[1] = p[1] + t * d[1]; h[2] = p[2] + t * d[2];
      float lhx = c * h[0] + s * h[1];
      float lhy = -s * h[0] + c * h[1];
      float nu = (form == 2 ? lhx : lhy) / R;
      float lnx = form == 2 ? nu : 0.0f;
      float lny = form == 2 ? 0.0f : nu;
      n[0] = c * lnx - s * lny; n[1] = s * lnx + c * lny; n[2] = (h[2] - zc) / R;
    } else if (R == 0.0f) {
      if (fabs(d[2]) < 1e-15f) return 0;
      t = (zv - p[2]) / d[2];
      if (!(t > 1e-7f)) return 0;
      h[0] = p[0] + t * d[0]; h[1] = p[1] + t * d[1]; h[2] = p[2] + t * d[2];
      n[0] = 0.0f; n[1] = 0.0f; n[2] = -1.0f;
    } else {
      float cz = zv + R;
      float ox = p[0];
      float oy = p[1];
      float oz = p[2] - cz;
      float b = ox * d[0] + oy * d[1] + oz * d[2];
      float cc = ox * ox + oy * oy + oz * oz - R * R;
      float disc = b * b - cc;
      if (disc < 0.0f) return 0;
      float sq = sqrt(disc);
      t = pickRoot(-b - sq, -b + sq, p[2], d[2], zv);
      if (t < 0.0f) return 0;
      if (form == 1) {
        float invR = 1.0f / R;
        float eps = 1e-4f;
        for (int it = 0; it < 24; it++) {
          float hx = p[0] + t * d[0];
          float hy = p[1] + t * d[1];
          float hz = p[2] + t * d[2];
          float r = sqrt(hx * hx + hy * hy);
          float F = hz - zv - sag(k, r);
          float drdt = r > 1e-12f ? (hx * d[0] + hy * d[1]) / r : 0.0f;
          float dzr = dsag(k, r);
          float dF = d[2] - dzr * drdt;
          float step = fabs(dF) > 1e-12f ? F / dF : 0.0f;
          t -= clamp(step, -50.0f, 50.0f);
        }
        h[0] = p[0] + t * d[0]; h[1] = p[1] + t * d[1]; h[2] = p[2] + t * d[2];
        float r = sqrt(h[0] * h[0] + h[1] * h[1]);
        if (!(t > 1e-7f) || fabs(h[2] - zv - sag(k, r)) >= 1e-3f) return 0;
        float dzr = dsag(k, r);
        float ux = r > 1e-12f ? h[0] / r : 0.0f;
        float uy = r > 1e-12f ? h[1] / r : 0.0f;
        float nx = -dzr * ux;
        float ny = -dzr * uy;
        float L = sqrt(nx * nx + ny * ny + 1.0f);
        n[0] = nx / L; n[1] = ny / L; n[2] = 1.0f / L;
      } else {
        h[0] = p[0] + t * d[0]; h[1] = p[1] + t * d[1]; h[2] = p[2] + t * d[2];
        n[0] = h[0] / R; n[1] = h[1] / R; n[2] = (h[2] - cz) / R;
      }
    }
    if (n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0.0f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    return 1;
  }

  float fresnelR(float cosi, float n1, float n2) {
    cosi = fabs(cosi);
    float eta = n1 / n2;
    float s2 = eta * eta * (1.0f - cosi * cosi);
    if (s2 >= 1.0f) return 1.0f;
    float ct = sqrt(1.0f - s2);
    float rs = (n1 * cosi - n2 * ct) / (n1 * cosi + n2 * ct);
    float rp = (n2 * cosi - n1 * ct) / (n2 * cosi + n1 * ct);
    return 0.5f * (rs * rs + rp * rp);
  }

  float surfaceR(int k, float cosi, float n1, float n2, float lamNm) {
    int model = sCoat[k];
    if (model == 2) {
      float inv2s2 = 1.0f / (2.0f * 65.0f * 65.0f);
      float br = exp(-(lamNm - 650.0f) * (lamNm - 650.0f) * inv2s2);
      float bg = exp(-(lamNm - 550.0f) * (lamNm - 550.0f) * inv2s2);
      float bb = exp(-(lamNm - 450.0f) * (lamNm - 450.0f) * inv2s2);
      float R = sStrength[k] * (sTint[k * 3] * br + sTint[k * 3 + 1] * bg + sTint[k * 3 + 2] * bb) / (br + bg + bb);
      return clamp(R, 0.0f, 1.0f);
    }
    if (model == 1 && sLayers[k] > 0) {
      cosi = fabs(cosi);
      float cn = 1.38f;
      float dnm = 550.0f / (4.0f * 1.38f);
      float s2c = (n1 / cn) * (n1 / cn) * (1.0f - cosi * cosi);
      if (s2c >= 1.0f) return fresnelR(cosi, n1, n2);
      float ccos = sqrt(1.0f - s2c);
      float delta = 2.0f * 3.14159265358979f * cn * dnm * ccos / lamNm;
      float r01 = (n1 * cosi - cn * ccos) / (n1 * cosi + cn * ccos);
      float s22 = (cn / n2) * (cn / n2) * (1.0f - ccos * ccos);
      if (s22 >= 1.0f) return fresnelR(cosi, n1, n2);
      float c2 = sqrt(1.0f - s22);
      float r12 = (cn * ccos - n2 * c2) / (cn * ccos + n2 * c2);
      float c2d = cos(2.0f * delta);
      float num = r01 * r01 + r12 * r12 + 2.0f * r01 * r12 * c2d;
      float den = 1.0f + r01 * r01 * r12 * r12 + 2.0f * r01 * r12 * c2d;
      float R = clamp(num / den, 0.0f, 1.0f);
      for (int i = 1; i < sLayers[k]; i++) R *= 0.25f;
      return clamp(R, 0.0f, 1.0f);
    }
    return fresnelR(cosi, n1, n2);
  }

  int irisOK(float x, float y) {
    float r = sqrt(x * x + y * y);
    if (blades >= 3) {
      float seg = 6.283185307179586f / float(blades);
      // the engine's check_aperture(): a blade tip (vertex) at irisRot
      float a = atan2(y, x) - irisRot;
      a = a - seg * floor(a / seg) - 0.5f * seg;
      if (r * cos(a) > irisSemi * cos(0.5f * seg)) return 0;
      if (irisClear > 0.0f && r > irisClear) return 0;
      return 1;
    }
    return r <= irisSemi ? 1 : 0;
  }

  // signed distance (mm) of a stop hit inside the iris edge: > 0 inside, < 0 clipped
  float irisMargin(float x, float y) {
    float r = sqrt(x * x + y * y);
    if (blades >= 3) {
      float seg = 6.283185307179586f / float(blades);
      float a = atan2(y, x) - irisRot;
      a = a - seg * floor(a / seg) - 0.5f * seg;
      float m = irisSemi * cos(0.5f * seg) - r * cos(a);
      if (irisClear > 0.0f) m = min(m, irisClear - r);
      return m;
    }
    return irisSemi - r;
  }

  // one ray, launched at pupil point (ux, uy) on the front-vertex plane.
  // q < 0: the direct path. clip: 0 = geometry only, 1 = rims + iris + launch disc,
  // 2 = iris only, 3 = geometry only and stop AT the stop (direct path): out = the hit there,
  // 4 = geometry, but out[2] = 0 where mode 1 would have clipped (both answers in one pass),
  // 5 = geometry, out[2] = the unclipped weight, out[3] = the clip margin: the smallest signed
  //     distance (mm) inside the launch disc, every rim and the iris (>= 0: mode 1 keeps it),
  // 6 = rims and launch disc clip, the iris does NOT: out[3] = how many times the ray crossed
  //     the stop, out[4 + 2c], out[5 + 2c] = where (c < 3) -- the raster renderer tests the
  //     iris on sub-samples interpolated from these (the C++ node; out needs 10 floats).
  // out = (x mm, y mm, weight[, margin]). 1 = ok.
  int traceRay(int q, int pp, int li, float ux, float uy, float tx, float ty, int clip, float out[]) {
    float dzz = sqrt(max(1.0f - tx * tx - ty * ty, 1e-12f));
    if ((clip == 1 || clip == 6) && ux * ux + uy * uy > R0 * R0) return 0;
    int nStop = 0;
    int alive = (clip == 4 && ux * ux + uy * uy > R0 * R0) ? 0 : 1;
    float marg = R0 - sqrt(ux * ux + uy * uy);
    float p[3]; float d[3]; float h[3]; float n[3];
    p[0] = ux - tx / dzz * 12.0f; p[1] = uy - ty / dzz * 12.0f; p[2] = sZ[0] - 12.0f;
    d[0] = tx; d[1] = ty; d[2] = dzz;
    float w = 1.0f;
    float lamNm = lam[li];
    int nSteps = q < 0 ? nS : 2 * pp - 2 * q + nS;
    for (int step = 0; step < nSteps; step++) {
      int k = step;
      int refl = 0;
      if (q >= 0) {
        int s = step;
        if (s < pp) { k = s; }
        else {
          s -= pp;
          if (s == 0) { k = pp; refl = 1; }
          else {
            s -= 1;
            if (s < pp - q - 1) { k = pp - 1 - s; }
            else {
              s -= pp - q - 1;
              if (s == 0) { k = q; refl = 1; }
              else { k = q + s; }
            }
          }
        }
      }
      if (isect(k, p, d, h, n) == 0) return 0;
      if (clip == 3 && k == stopIdx) { out[0] = h[0]; out[1] = h[1]; out[2] = 1.0f; return 1; }
      if (clip == 6) {
        if (k == stopIdx) { if (nStop < 3) { out[4 + 2 * nStop] = h[0]; out[5 + 2 * nStop] = h[1]; } nStop++; }
        else if (h[0] * h[0] + h[1] * h[1] > sSA[k] * sSA[k]) return 0;
      }
      if (clip == 1 || clip == 2) {
        if (k == stopIdx) { if (irisOK(h[0], h[1]) == 0) return 0; }
        else if (clip == 1) { if (h[0] * h[0] + h[1] * h[1] > sSA[k] * sSA[k]) return 0; }
      } else if (clip == 4 && alive == 1) {
        if (k == stopIdx) { if (irisOK(h[0], h[1]) == 0) alive = 0; }
        else if (h[0] * h[0] + h[1] * h[1] > sSA[k] * sSA[k]) alive = 0;
      } else if (clip == 5) {
        marg = min(marg, k == stopIdx ? irisMargin(h[0], h[1]) : sSA[k] - sqrt(h[0] * h[0] + h[1] * h[1]));
      }
      float n1 = k > 0 ? sN[(k - 1) * @ML@ + li] : 1.0f;
      float n2 = sN[k * @ML@ + li];
      float na = d[2] < 0.0f ? n2 : n1;
      float nb = d[2] < 0.0f ? n1 : n2;
      float cosi = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
      if (refl == 1) {
        d[0] += 2.0f * cosi * n[0]; d[1] += 2.0f * cosi * n[1]; d[2] += 2.0f * cosi * n[2];
        w *= surfaceR(k, fabs(cosi), na, nb, lamNm);
      } else {
        float eta = na / nb;
        float kk = 1.0f - eta * eta * (1.0f - cosi * cosi);
        if (kk < 0.0f) return 0;
        float f = eta * cosi - sqrt(kk);
        float ox = eta * d[0] + f * n[0];
        float oy = eta * d[1] + f * n[1];
        float oz = eta * d[2] + f * n[2];
        float L = sqrt(ox * ox + oy * oy + oz * oz);
        d[0] = ox / L; d[1] = oy / L; d[2] = oz / L;
        w *= 1.0f - surfaceR(k, fabs(cosi), na, nb, lamNm);
      }
      p[0] = h[0]; p[1] = h[1]; p[2] = h[2];
    }
    if (fabs(d[2]) < 1e-15f) return 0;
    float t = -p[2] / d[2];
    if (!(t > 0.0f)) return 0;
    out[0] = p[0] + t * d[0]; out[1] = p[1] + t * d[1]; out[2] = alive == 1 ? w : 0.0f;
    if (clip == 5) out[3] = marg;
    if (clip == 6) out[3] = float(nStop < 3 ? nStop : 3);
    return 1;
  }

  // sensor mm -> Nuke pixel (y up; +y mm is DOWN the frame, as in the CPU renders)
  float toPxX(float x) { return (x / (2.0f * halfX) + 0.5f) * fmtW; }
  float toPxY(float y) { return (0.5f - y / (2.0f * halfY)) * fmtH; }

  // area of the round stop Rc inside a regular polygon of corner radius Rh
  float openArea(float Rc, float Rh) {
    float b = float(blades);
    float rin = Rh * cos(3.14159265358979f / b);
    if (Rc <= rin) return 3.14159265358979f * Rc * Rc;
    if (Rc >= Rh) return 0.5f * b * Rh * Rh * sin(6.283185307179586f / b);
    float seg = Rc * Rc * acos(rin / Rc) - rin * sqrt(Rc * Rc - rin * rin);
    return 3.14159265358979f * Rc * Rc - b * seg;
  }

  // The direct beam. Its entrance pupil can be a millimetre across on a 60 mm front element
  // (stopped down), so it is never sampled over the whole front disc: chiefRay finds the launch
  // point of the ray through the stop centre, pupilBox the box around it that holds every ray
  // clearing the iris, and both the aim and the light's energy sample that box.
  int chiefRay(float tx, float ty, float res[]) {      // res: guess in, launch point out
    float o[3]; float a[3]; float b[3]; float t[3];
    float u = res[0];
    float v = res[1];
    int li = nL / 2;
    if (traceRay(-1, -1, li, u, v, tx, ty, 3, o) == 0) {
      // the guess misses a surface (steep elements at wide angles): seed from a coarse scan
      float best = 1e30f;
      int found = 0;
      for (int i = 0; i < 17; i++) for (int j = 0; j < 17; j++) {
        float su = R0 * (-1.5f + 3.0f * float(i) / 16.0f);
        float sv = R0 * (-1.5f + 3.0f * float(j) / 16.0f);
        if (traceRay(-1, -1, li, su, sv, tx, ty, 3, t) == 1 && t[0] * t[0] + t[1] * t[1] < best) {
          best = t[0] * t[0] + t[1] * t[1]; u = su; v = sv; found = 1;
        }
      }
      if (found == 0) return 0;
      traceRay(-1, -1, li, u, v, tx, ty, 3, o);
    }
    float h = 1e-3f * R0;
    for (int it = 0; it < 30; it++) {
      float r2 = o[0] * o[0] + o[1] * o[1];
      if (r2 < 1e-10f) break;
      float hu = h;
      float hv = h;
      if (traceRay(-1, -1, li, u + hu, v, tx, ty, 3, a) == 0) { hu = -h; if (traceRay(-1, -1, li, u + hu, v, tx, ty, 3, a) == 0) return 0; }
      if (traceRay(-1, -1, li, u, v + hv, tx, ty, 3, b) == 0) { hv = -h; if (traceRay(-1, -1, li, u, v + hv, tx, ty, 3, b) == 0) return 0; }
      float j11 = (a[0] - o[0]) / hu;
      float j21 = (a[1] - o[1]) / hu;
      float j12 = (b[0] - o[0]) / hv;
      float j22 = (b[1] - o[1]) / hv;
      float det = j11 * j22 - j12 * j21;
      if (fabs(det) < 1e-12f) return 0;
      float du = -(j22 * o[0] - j12 * o[1]) / det;
      float dv = -(-j21 * o[0] + j11 * o[1]) / det;
      float st = sqrt(du * du + dv * dv);
      if (st > 0.5f * R0) { du *= 0.5f * R0 / st; dv *= 0.5f * R0 / st; }
      // backtrack while the step lands where a surface is missed, or does not improve
      int moved = 0;
      for (int bt = 0; bt < 10; bt++) {
        if (traceRay(-1, -1, li, u + du, v + dv, tx, ty, 3, t) == 1 && t[0] * t[0] + t[1] * t[1] < r2) { moved = 1; break; }
        du *= 0.5f; dv *= 0.5f;
      }
      if (moved == 0) break;
      u += du; v += dv; o[0] = t[0]; o[1] = t[1];
    }
    if (o[0] * o[0] + o[1] * o[1] > 0.01f * irisSemi * irisSemi) return 0;
    res[0] = u; res[1] = v;
    return 1;
  }

  // box[] = (u0, v0, u1, v1): launch-plane box holding every direct ray that clears the iris
  // (rims ignored), found by sampling around (uc, vc): grow until the hits sit inside, zoom
  // in when they fill little of it, then keep one sample spacing of margin.
  int pupilBox(float tx, float ty, float uc, float vc, float box[]) {
    float o[3];
    int li = nL / 2;
    int n = 24;
    float r = 1.6f * max(fabs(mEP), 0.05f) * irisSemi + 1e-3f * R0;
    float cu = uc;
    float cv = vc;
    for (int pass = 0; pass < 12; pass++) {
      float c = 2.0f * r / float(n);
      float u0 = 1e30f; float v0 = 1e30f; float u1 = -1e30f; float v1 = -1e30f;
      int cnt = 0;
      for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        float u = cu - r + c * (float(i) + 0.5f);
        float v = cv - r + c * (float(j) + 0.5f);
        if (traceRay(-1, -1, li, u, v, tx, ty, 2, o) == 1) {
          u0 = min(u0, u); u1 = max(u1, u); v0 = min(v0, v); v1 = max(v1, v); cnt++;
        }
      }
      int big = r >= 3.0f * R0 ? 1 : 0;
      if (cnt == 0) { if (big == 1) return 0; r *= 2.0f; continue; }
      int edge = (u0 < cu - r + c || u1 > cu + r - c || v0 < cv - r + c || v1 > cv + r - c) ? 1 : 0;
      if (edge == 1 && big == 0) { cu = 0.5f * (u0 + u1); cv = 0.5f * (v0 + v1); r *= 2.0f; continue; }
      float hw = 0.5f * max(u1 - u0, v1 - v0) + c;
      if (hw < 0.5f * r && pass < 11) { cu = 0.5f * (u0 + u1); cv = 0.5f * (v0 + v1); r = 1.2f * hw; continue; }
      box[0] = u0 - c; box[1] = v0 - c; box[2] = u1 + c; box[3] = v1 + c;
      return 1;
    }
    return 0;
  }

  // centroid on the sensor of the direct bundle through the iris (rims ignored, so it stays
  // defined off the frame), over the pupil box rel[] (relative to the chief ray) carried along
  // with the chief ray; ch[]: chief-ray guess in, solution out
  float centroid(float tx, float ty, float rel[], float ch[], float res[]) {
    if (chiefRay(tx, ty, ch) == 0) return 0.0f;
    int n = 24; int cnt = 0;
    float sx = 0.0f; float sy = 0.0f;
    float out[3];
    int li = nL / 2;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
      float u = ch[0] + rel[0] + (rel[2] - rel[0]) * (float(i) + 0.5f) / float(n);
      float v = ch[1] + rel[1] + (rel[3] - rel[1]) * (float(j) + 0.5f) / float(n);
      if (traceRay(-1, -1, li, u, v, tx, ty, 2, out) == 1) { sx += out[0]; sy += out[1]; cnt++; }
    }
    if (cnt == 0) return 0.0f;
    res[0] = sx / float(cnt); res[1] = sy / float(cnt);
    return float(cnt);
  }

  // the iris for the f-number: res = (corner radius, clear-stop radius or 0), area-matched
  void solveIris(float res[]) {
    float Rc = sSA[stopIdx];
    float f = max(fno, fnoOpen);
    float target = 3.14159265358979f * (Rc * fnoOpen / f) * (Rc * fnoOpen / f);
    res[1] = 0.0f;
    if (blades < 3) { res[0] = Rc * fnoOpen / f; return; }
    if (clearStop != 0) res[1] = Rc;
    float hi = Rc / cos(3.14159265358979f / float(blades));
    if (clearStop == 0) { // polygon alone, sized by area
      res[0] = sqrt(target / (0.5f * float(blades) * sin(6.283185307179586f / float(blades))));
      return;
    }
    if (target >= 3.14159265358979f * Rc * Rc * 0.999999f) { res[0] = hi; return; }
    float lo = 1e-6f;
    for (int i = 0; i < 50; i++) {
      float mid = 0.5f * (lo + hi);
      if (openArea(Rc, mid) < target) lo = mid; else hi = mid;
    }
    res[0] = 0.5f * (lo + hi);
  }

  // the light's direction cosines from its position in the frame (aimMode 0: Newton on the
  // direct bundle's centroid, so lens distortion is honoured), plus the pupil box there.
  // res = (tx, ty, u0, v0, u1, v1)
  void solveAim(float res[]) {
    float tx = aimTX;
    float ty = aimTY;
    float ch[2]; float box[4]; float rel[4];
    if (aimMode != 1) {
      float X = (lightX / fmtW - 0.5f) * 2.0f * halfX;
      float Y = (0.5f - lightY / fmtH) * 2.0f * halfY;
      tx = sin(atan(X / efl));
      ty = sin(atan(Y / efl));
      for (int pass = 0; pass < 2; pass++) {
        ch[0] = 0.0f; ch[1] = 0.0f;
        if (chiefRay(tx, ty, ch) == 0) { ch[0] = 0.0f; ch[1] = 0.0f; }
        if (pupilBox(tx, ty, ch[0], ch[1], box) == 0) break;
        rel[0] = box[0] - ch[0]; rel[1] = box[1] - ch[1]; rel[2] = box[2] - ch[0]; rel[3] = box[3] - ch[1];
        float c0[2]; float c1[2]; float c2[2];
        float g1[2]; float g2[2];
        int iters = pass == 0 ? 10 : 4;
        for (int it = 0; it < iters; it++) {
          if (centroid(tx, ty, rel, ch, c0) == 0.0f) break;
          float ex = X - c0[0];
          float ey = Y - c0[1];
          if (ex * ex + ey * ey < 1e-10f) break;
          float h = 2e-4f;
          g1[0] = ch[0]; g1[1] = ch[1]; g2[0] = ch[0]; g2[1] = ch[1];
          if (centroid(tx + h, ty, rel, g1, c1) == 0.0f) break;
          if (centroid(tx, ty + h, rel, g2, c2) == 0.0f) break;
          float a = (c1[0] - c0[0]) / h;
          float b = (c2[0] - c0[0]) / h;
          float c = (c1[1] - c0[1]) / h;
          float dd = (c2[1] - c0[1]) / h;
          float det = a * dd - b * c;
          if (fabs(det) < 1e-12f) break;
          float stx = (dd * ex - b * ey) / det;
          float sty = (-c * ex + a * ey) / det;
          tx = clamp(tx + stx, -0.99f, 0.99f);
          ty = clamp(ty + sty, -0.99f, 0.99f);
          if (tx * tx + ty * ty > 0.98f) { float sc = sqrt(0.98f / (tx * tx + ty * ty)); tx *= sc; ty *= sc; }
        }
      }
    }
    res[0] = tx; res[1] = ty;
    ch[0] = 0.0f; ch[1] = 0.0f;
    if (chiefRay(tx, ty, ch) == 0) { ch[0] = 0.0f; ch[1] = 0.0f; }
    if (pupilBox(tx, ty, ch[0], ch[1], box) == 0) { box[0] = -R0; box[1] = -R0; box[2] = R0; box[3] = R0; }
    res[2] = box[0]; res[3] = box[1]; res[4] = box[2]; res[5] = box[3];
  }

  // energy of the direct beam at wavelength l, per unit irradiance over the front disc (the
  // ghosts' unit): rims, iris and Fresnel losses, 64 x 64 samples over the pupil box
  float directEnergy(int l) {
    float o[3];
    int n = 64;
    float e = 0.0f;
    float cu = (pbox[2] - pbox[0]) / float(n);
    float cv = (pbox[3] - pbox[1]) / float(n);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
      float u = pbox[0] + cu * (float(i) + 0.5f);
      float v = pbox[1] + cv * (float(j) + 0.5f);
      if (traceRay(-1, -1, l, u, v, tX, tY, 1, o) == 1) e += o[2];
    }
    return e * cu * cv / (3.14159265358979f * R0 * R0);
  }
"""


def _sub(s):
    return (s.replace("@MSNT@", str(MS * NT)).replace("@MSML@", str(MS * ML)).replace("@MS3@", str(MS * 3))
             .replace("@ML3@", str(ML * 3)).replace("@MS@", str(MS)).replace("@ML@", str(ML))
             .replace("@MG@", str(MG)).replace("@NT@", str(NT)).replace("@ME@", str(ME)).replace("@BS@", str(BS)))


def _kernel(name, images, extra_params, extra_define, extra_locals, init_body, body):
    return _sub("""kernel %s : ImageComputationKernel<ePixelWise>
{
%s
  param:
%s%s
  local:
%s%s
  void define() {
%s%s
  }
%s
  void init() {
    // locals are written here only (helpers return through arrays)
    R0 = sSA[0];
    float irisRes[2];
    solveIris(irisRes);
    irisSemi = irisRes[0];
    irisClear = irisRes[1];
    float aimRes[6];
    solveAim(aimRes);
    tX = aimRes[0];
    tY = aimRes[1];
    pbox[0] = aimRes[2]; pbox[1] = aimRes[3]; pbox[2] = aimRes[4]; pbox[3] = aimRes[5];
%s
  }

%s
};
""" % (name, images, COMMON_PARAMS, extra_params, COMMON_LOCALS, extra_locals, COMMON_DEFINE, extra_define,
       TRACE, init_body, body))


# --------------------------------------------------------------------------- box
# Each ghost's mesh covers only where its rays survive (the engine's concentrate_samples):
# a ghost whose survivors fill a tenth of the front element gets ten times the mesh density.
BOX = _kernel("GLbox",
    "  Image<eRead, eAccessPoint, eEdgeClamped> fmt;\n  Image<eWrite> dst;",
    "", "", "", "", r"""
  // survivors of ghost g over an n x n probe of the box (u0, v0)-(u1, v1), at the shortest,
  // middle and longest wavelength; res = their bounding box. Returns the count.
  int probe(int g, float u0, float v0, float u1, float v1, int n, float res[]) {
    float o[4];
    float bu0 = 1e30f; float bv0 = 1e30f; float bu1 = -1e30f; float bv1 = -1e30f;
    int cnt = 0;
    for (int k = 0; k < 3; k++) {
      int l = k == 0 ? 0 : (k == 1 ? nL / 2 : nL - 1);
      if ((k == 1 && l == 0) || (k == 2 && l == nL / 2)) continue;
      for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        float u = u0 + (u1 - u0) * (float(i) + 0.5f) / float(n);
        float v = v0 + (v1 - v0) * (float(j) + 0.5f) / float(n);
        if (traceRay(gQ[g], gP[g], l, u, v, tX, tY, 5, o) == 1 && o[3] >= 0.0f && o[2] > 0.0f) {
          bu0 = min(bu0, u); bu1 = max(bu1, u); bv0 = min(bv0, v); bv1 = max(bv1, v); cnt++;
        }
      }
    }
    res[0] = bu0; res[1] = bv0; res[2] = bu1; res[3] = bv1;
    return cnt;
  }

  // pixel g: (u0, v0, u1, v1) on the front-vertex plane, mm. Empty: u0 > u1.
  void process(int2 pos) {
    int g = pos.x;
    float4 none = float4(1.0f, 1.0f, 0.0f, 0.0f);
    if (g < 0 || g >= nG || pos.y != 0) { dst() = none; return; }
    // probe spacing: 48 across the front element, finer when the direct pupil is small
    // (stopped down, a ghost's survivors can be a millimetre across a 60 mm element)
    float pw = min(pbox[2] - pbox[0], pbox[3] - pbox[1]);
    int n = 48;
    if (pw > 0.0f && 12.0f * R0 / pw > 48.0f) n = int(min(12.0f * R0 / pw, 160.0f));
    float b[4];
    if (probe(g, -R0, -R0, R0, R0, n, b) == 0) { dst() = none; return; }
    float c = 2.0f * R0 / float(n);
    float u0 = max(b[0] - 1.5f * c, -R0);
    float v0 = max(b[1] - 1.5f * c, -R0);
    float u1 = min(b[2] + 1.5f * c, R0);
    float v1 = min(b[3] + 1.5f * c, R0);
    // a finer probe of what was found tightens the box to 1.5 of ITS cells
    float b2[4];
    if (probe(g, u0, v0, u1, v1, 32, b2) > 0) {
      float cu = (u1 - u0) / 32.0f;
      float cv = (v1 - v0) / 32.0f;
      u0 = max(b2[0] - 1.5f * cu, u0); v0 = max(b2[1] - 1.5f * cv, v0);
      u1 = min(b2[2] + 1.5f * cu, u1); v1 = min(b2[3] + 1.5f * cv, v1);
    }
    // soft edges (light size, smooth spectrum) reach past a point light's survivors
    float pad = (lightSize > 0.0f || smoothSpec != 0) ? 0.15f : 0.02f;
    float hu = 0.5f * (u1 - u0);
    float hv = 0.5f * (v1 - v0);
    u0 = max(u0 - pad * hu, -1.05f * R0); u1 = min(u1 + pad * hu, 1.05f * R0);
    v0 = max(v0 - pad * hv, -1.05f * R0); v1 = min(v1 + pad * hv, 1.05f * R0);
    dst() = float4(u0, v0, u1, v1);
  }
""")


# --------------------------------------------------------------------------- mesh
# Mesh node = (pixel x, pixel y, clip margin mm, unclipped weight). The margin is >= 0 where
# a point light's ray survives; GEO_BAD (-1e20) where the unclipped trace missed a surface.
MESH = _kernel("GLmesh",
    "  Image<eRead, eAccessRandom, eEdgeClamped> box;\n  Image<eRead, eAccessPoint, eEdgeClamped> fmt;\n  Image<eWrite> dst;",
    "  int Nc;\n", '    defineParam(Nc, "Nc", 48);\n', "", "", r"""
  // x = ghost * Nc + i, y = wavelength * Nc + j: node (i, j) of the ghost's box
  void process(int2 pos) {
    int g = pos.x / Nc;
    int i = pos.x - g * Nc;
    int l = pos.y / Nc;
    int j = pos.y - l * Nc;
    float4 bad = float4(0.0f, 0.0f, -1e20f, 0.0f);
    if (g >= nG || l >= nL || pos.x < 0 || pos.y < 0) { dst() = bad; return; }
    float4 bx = box(g, 0);
    if (bx.x > bx.z) { dst() = bad; return; }
    float u = bx.x + (bx.z - bx.x) * float(i) / float(Nc - 1);
    float v = bx.y + (bx.w - bx.y) * float(j) / float(Nc - 1);
    float o[4];
    if (traceRay(gQ[g], gP[g], l, u, v, tX, tY, 5, o) == 1) dst() = float4(toPxX(o[0]), toPxY(o[1]), o[3], o[2]);
    else dst() = bad;
  }
""")


# Shared by stats / tiles / gather. Node predicates on .z: > -1e18 traced, > -5e19 usable
# (traced or extrapolated, -1e19), >= 0 survives a point light.
CAND = r"""
  // any surviving node in the 3x3 around (i, j)
  int cand(int g, int l, int i, int j) {
    for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) {
      int ii = i + a;
      int jj = j + b;
      if (ii < 0 || jj < 0 || ii >= Nc || jj >= Nc) continue;
      if (mesh(g * Nc + ii, l * Nc + jj).z >= 0.0f) return 1;
    }
    return 0;
  }

  // A mesh node. Where the unclipped trace failed (the ray missed a surface -- e.g. a surface
  // bulging back past the stop plane, which cuts the beam much as a rim does), a linear
  // extrapolation from traced neighbours (z = -1e19: usable, dead, margin unknown), so the cells
  // straddling that edge still exist and the exact per-pixel trace decides inside them.
  float4 node(int g, int l, int i, int j) {
    float4 m = mesh(g * Nc + i, l * Nc + j);
    if (m.z > -1e18f) return m;
    float sx = 0.0f; float sy = 0.0f; float sw = 0.0f; int n = 0;
    for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) {
      if (a == 0 && b == 0) continue;
      int i2 = i + 2 * a;
      int j2 = j + 2 * b;
      if (i2 < 0 || j2 < 0 || i2 >= Nc || j2 >= Nc) continue;
      float4 p1 = mesh(g * Nc + i + a, l * Nc + j + b);
      if (p1.z < -1e18f) continue;
      float4 p2 = mesh(g * Nc + i2, l * Nc + j2);
      if (p2.z < -1e18f) continue;
      sx += 2.0f * p1.x - p2.x; sy += 2.0f * p1.y - p2.y; sw += p1.w; n++;
    }
    if (n == 0) return float4(0.0f, 0.0f, -1e20f, 0.0f);
    return float4(sx / float(n), sy / float(n), -1e19f, sw / float(n));
  }

  // the four corners of cell (i, j) of layer l into q[16] (x, y, z, w each); 1 = usable. A cell
  // with untraced corners is completed by extrapolation only if a surviving node is near it.
  int corners(int g, int l, int i, int j, float q[]) {
    float4 a = mesh(g * Nc + i, l * Nc + j);
    float4 b = mesh(g * Nc + i + 1, l * Nc + j);
    float4 c = mesh(g * Nc + i, l * Nc + j + 1);
    float4 d = mesh(g * Nc + i + 1, l * Nc + j + 1);
    int nv = (a.z > -1e18f ? 1 : 0) + (b.z > -1e18f ? 1 : 0) + (c.z > -1e18f ? 1 : 0) + (d.z > -1e18f ? 1 : 0);
    if (nv == 0) return 0;
    if (nv < 4) {
      if (cand(g, l, i, j) == 0 && cand(g, l, i + 1, j + 1) == 0) return 0;
      if (a.z < -1e18f) a = node(g, l, i, j);
      if (b.z < -1e18f) b = node(g, l, i + 1, j);
      if (c.z < -1e18f) c = node(g, l, i, j + 1);
      if (d.z < -1e18f) d = node(g, l, i + 1, j + 1);
      // one corner still missing: complete the parallelogram (exact for a locally affine map)
      if (a.z < -5e19f && b.z > -5e19f && c.z > -5e19f && d.z > -5e19f) a = float4(b.x + c.x - d.x, b.y + c.y - d.y, -1e19f, b.w);
      if (b.z < -5e19f && a.z > -5e19f && c.z > -5e19f && d.z > -5e19f) b = float4(a.x + d.x - c.x, a.y + d.y - c.y, -1e19f, a.w);
      if (c.z < -5e19f && a.z > -5e19f && b.z > -5e19f && d.z > -5e19f) c = float4(a.x + d.x - b.x, a.y + d.y - b.y, -1e19f, a.w);
      if (d.z < -5e19f && a.z > -5e19f && b.z > -5e19f && c.z > -5e19f) d = float4(b.x + c.x - a.x, b.y + c.y - a.y, -1e19f, b.w);
      if (a.z < -5e19f || b.z < -5e19f || c.z < -5e19f || d.z < -5e19f) return 0;
    }
    q[0] = a.x; q[1] = a.y; q[2] = a.z; q[3] = a.w;
    q[4] = b.x; q[5] = b.y; q[6] = b.z; q[7] = b.w;
    q[8] = c.x; q[9] = c.y; q[10] = c.z; q[11] = c.w;
    q[12] = d.x; q[13] = d.y; q[14] = d.z; q[15] = d.w;
    return 1;
  }

  // Can cell q light anything within reach px of where its margin crosses zero? A lower bound
  // of the margin's gradient (mm per px, along the cell's edges and diagonals) keeps it
  // conservative. With reach 0 this is the point light's 3x3 survivor test.
  int lit(int g, int l, int i, int j, float q[], float reach) {
    if (q[2] >= 0.0f || q[6] >= 0.0f || q[10] >= 0.0f || q[14] >= 0.0f) return 1;
    if (cand(g, l, i, j) == 1 || cand(g, l, i + 1, j + 1) == 1) return 1;
    if (reach <= 0.0f) return 0;
    if (q[2] < -1e18f || q[6] < -1e18f || q[10] < -1e18f || q[14] < -1e18f) return 0;
    float mmax = max(max(q[2], q[6]), max(q[10], q[14]));
    float G = 0.0f;
    G = max(G, fabs(q[6] - q[2]) / max(sqrt((q[4] - q[0]) * (q[4] - q[0]) + (q[5] - q[1]) * (q[5] - q[1])), 0.25f));
    G = max(G, fabs(q[10] - q[2]) / max(sqrt((q[8] - q[0]) * (q[8] - q[0]) + (q[9] - q[1]) * (q[9] - q[1])), 0.25f));
    G = max(G, fabs(q[14] - q[2]) / max(sqrt((q[12] - q[0]) * (q[12] - q[0]) + (q[13] - q[1]) * (q[13] - q[1])), 0.25f));
    G = max(G, fabs(q[10] - q[6]) / max(sqrt((q[8] - q[4]) * (q[8] - q[4]) + (q[9] - q[5]) * (q[9] - q[5])), 0.25f));
    return -mmax <= G * (reach + 1.0f) ? 1 : 0;
  }
"""


# --------------------------------------------------------------------------- stats
STATS = _kernel("GLstats",
    "  Image<eRead, eAccessRandom, eEdgeClamped> mesh;\n  Image<eRead, eAccessRandom, eEdgeClamped> box;\n"
    "  Image<eRead, eAccessPoint, eEdgeClamped> fmt;\n  Image<eWrite> dst;",
    "  int Nc; float margin;\n", '    defineParam(Nc, "Nc", 48); defineParam(margin, "margin", 0.25f);\n', "", "",
    CAND + r"""
  // weighted centroid (px) of ghost g's surviving rays, light at angles (ax, ay) radians
  // (sampled over the box grown by half its size each way: when the light moves, the survivors
  // move in the pupil too, and a box cut to them would clip the moved set and bias its centroid)
  int centroidAt(int g, float ax, float ay, float res[]) {
    float4 bx = box(g, 0);
    float gu = 0.5f * (bx.z - bx.x);
    float gv = 0.5f * (bx.w - bx.y);
    float u0 = max(bx.x - gu, -1.05f * R0); float u1 = min(bx.z + gu, 1.05f * R0);
    float v0 = max(bx.y - gv, -1.05f * R0); float v1 = min(bx.w + gv, 1.05f * R0);
    float o[4];
    float sx = 0.0f; float sy = 0.0f; float sw = 0.0f; int n = 0;
    int l = nL / 2;
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) {
      float u = u0 + (u1 - u0) * (float(i) + 0.5f) / 32.0f;
      float v = v0 + (v1 - v0) * (float(j) + 0.5f) / 32.0f;
      if (traceRay(gQ[g], gP[g], l, u, v, sin(ax), sin(ay), 5, o) == 1 && o[3] >= 0.0f && o[2] > 0.0f) {
        sx += toPxX(o[0]) * o[2]; sy += toPxY(o[1]) * o[2]; sw += o[2]; n++;
      }
    }
    if (n < 8 || sw <= 0.0f) return 0;
    res[0] = sx / sw; res[1] = sy / sw;
    return 1;
  }

  // Three pixels per ghost.
  //   y = 0: (x0, y0, x1, y1), the pixels it can light: its surviving nodes at every wavelength,
  //          grown by the soft-edge reach, clamped to the frame + margin. Empty: x0 > x1.
  //   y = 1: its field Jacobian F = d(pixel) / d(light angle), px per radian, columns x then y
  //          (tools/extended_source.field_jacobian): an extended light blurs it by F x the disc.
  //   y = 2: (light-size reach, spectral reach, 0, 0) px.
  void process(int2 pos) {
    int g = pos.x;
    int row = pos.y;
    float4 none = float4(1.0f, 1.0f, 0.0f, 0.0f);
    if (g >= nG || g < 0 || row < 0 || row > 2) { dst() = none; return; }
    float F[4]; F[0] = 0.0f; F[1] = 0.0f; F[2] = 0.0f; F[3] = 0.0f;
    float rho = 0.5f * lightSize * 0.017453292519943295f;      // disc radius, radians
    float4 bx = box(g, 0);
    if (rho > 0.0f && bx.x <= bx.z) {
      float ax = asin(clamp(tX, -0.999f, 0.999f));
      float ay = asin(clamp(tY, -0.999f, 0.999f));
      float dlt = max(rho, 0.05f * 0.017453292519943295f);
      float p0[2]; float p1[2]; float p2[2]; float p3[2];
      if (centroidAt(g, ax + dlt, ay, p0) == 1 && centroidAt(g, ax - dlt, ay, p1) == 1 &&
          centroidAt(g, ax, ay + dlt, p2) == 1 && centroidAt(g, ax, ay - dlt, p3) == 1) {
        F[0] = (p0[0] - p1[0]) / (2.0f * dlt); F[1] = (p0[1] - p1[1]) / (2.0f * dlt);
        F[2] = (p2[0] - p3[0]) / (2.0f * dlt); F[3] = (p2[1] - p3[1]) / (2.0f * dlt);
      }
    }
    if (row == 1) { dst() = float4(F[0], F[1], F[2], F[3]); return; }
    float rSrc = rho * sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2] + F[3] * F[3]);
    float x0 = 1e30f; float y0 = 1e30f; float x1 = -1e30f; float y1 = -1e30f;
    float rLam = 0.0f; float sLam = 0.0f; int nLam = 0;
    for (int l = 0; l < nL; l++) for (int j = 0; j < Nc; j++) for (int i = 0; i < Nc; i++) {
      if (cand(g, l, i, j) == 0) continue;
      float4 m = node(g, l, i, j);
      if (m.z < -5e19f) continue;
      x0 = min(x0, m.x); x1 = max(x1, m.x); y0 = min(y0, m.y); y1 = max(y1, m.y);
      if (smoothSpec != 0 && l + 1 < nL && m.z >= 0.0f) {
        float4 m2 = mesh(g * Nc + i, (l + 1) * Nc + j);
        if (m2.z >= 0.0f) {
          float dl = sqrt((m2.x - m.x) * (m2.x - m.x) + (m2.y - m.y) * (m2.y - m.y));
          rLam = max(rLam, dl); sLam += dl; nLam++;
        }
      }
    }
    // a node at a fold can move thousands of px between wavelengths (the map is singular there);
    // the band's spread is capped at 4x the ghost's mean, and the gather clamps each cell to it
    if (nLam > 0) rLam = min(rLam, 4.0f * sLam / float(nLam) + 2.0f);
    if (row == 2) { dst() = float4(rSrc, rLam, 0.0f, 0.0f); return; }
    float pad = 1.0f + rSrc + rLam;
    float mx = margin * fmtW;
    float my = margin * fmtH;
    x0 = max(x0 - pad, -mx); y0 = max(y0 - pad, -my); x1 = min(x1 + pad, fmtW + mx); y1 = min(y1 + pad, fmtH + my);
    if (x0 > x1 || y0 > y1) { dst() = none; return; }
    dst() = float4(x0, y0, x1, y1);
  }
""")

# --------------------------------------------------------------------------- blocks
BLOCKS = _kernel("GLblocks",
    "  Image<eRead, eAccessRandom, eEdgeClamped> mesh;\n  Image<eRead, eAccessRandom, eEdgeClamped> stats;\n"
    "  Image<eRead, eAccessPoint, eEdgeClamped> fmt;\n  Image<eWrite> dst;",
    "  int Nc;\n", '    defineParam(Nc, "Nc", 48);\n', "", "",
    CAND + r"""
  // x = ghost * NB + bi, y = wavelength * NB + bj: the pixel bounds (x0, y0, x1, y1) of the usable,
  // possibly lit cells in block (bi, bj) -- @BS@ x @BS@ cells -- so the tiles skip whole blocks.
  void process(int2 pos) {
    int NB = (Nc - 2) / @BS@ + 1;
    int g = pos.x / NB;
    int bi = pos.x - g * NB;
    int l = pos.y / NB;
    int bj = pos.y - l * NB;
    float4 none = float4(1.0f, 1.0f, 0.0f, 0.0f);
    if (g >= nG || l >= nL || pos.x < 0 || pos.y < 0) { dst() = none; return; }
    float4 rr = stats(g, 2);
    float reach = rr.x + rr.y;
    float x0 = 1e30f; float y0 = 1e30f; float x1 = -1e30f; float y1 = -1e30f;
    for (int j = bj * @BS@; j < bj * @BS@ + @BS@ && j < Nc - 1; j++) for (int i = bi * @BS@; i < bi * @BS@ + @BS@ && i < Nc - 1; i++) {
      float q[16];
      if (corners(g, l, i, j, q) == 0) continue;
      if (lit(g, l, i, j, q, reach) == 0) continue;
      x0 = min(x0, min(min(q[0], q[4]), min(q[8], q[12]))); x1 = max(x1, max(max(q[0], q[4]), max(q[8], q[12])));
      y0 = min(y0, min(min(q[1], q[5]), min(q[9], q[13]))); y1 = max(y1, max(max(q[1], q[5]), max(q[9], q[13])));
    }
    if (x0 > x1) { dst() = none; return; }
    dst() = float4(x0, y0, x1, y1);
  }
""")

# --------------------------------------------------------------------------- tiles
TILES = _kernel("GLtiles",
    "  Image<eRead, eAccessRandom, eEdgeClamped> mesh;\n  Image<eRead, eAccessRandom, eEdgeClamped> stats;\n"
    "  Image<eRead, eAccessRandom, eEdgeClamped> blocks;\n  Image<eRead, eAccessPoint, eEdgeClamped> fmt;\n  Image<eWrite> dst;",
    "  int Nc; int T;\n", '    defineParam(Nc, "Nc", 48); defineParam(T, "T", 32);\n', "", "",
    CAND + r"""
  // x = ghost * T + tx, y = wavelength * T + ty: the index range (i0, j0, i1, j1) of the cells of
  // that wavelength that can light the tile (grown by the soft-edge reach). None = i0 > i1.
  void process(int2 pos) {
    int g = pos.x / T;
    int tx = pos.x - g * T;
    int l = pos.y / T;
    int ty = pos.y - l * T;
    float4 none = float4(1.0f, 1.0f, 0.0f, 0.0f);
    if (g >= nG || g < 0 || l >= nL || l < 0 || pos.y < 0) { dst() = none; return; }
    float4 bb = stats(g, 0);
    if (bb.x > bb.z) { dst() = none; return; }
    float4 rr = stats(g, 2);
    float reach = rr.x + rr.y;
    float tw = (bb.z - bb.x) / float(T);
    float th = (bb.w - bb.y) / float(T);
    float X0 = bb.x + float(tx) * tw - 1.0f - reach;
    float X1 = bb.x + float(tx + 1) * tw + 1.0f + reach;
    float Y0 = bb.y + float(ty) * th - 1.0f - reach;
    float Y1 = bb.y + float(ty + 1) * th + 1.0f + reach;
    int NB = (Nc - 2) / @BS@ + 1;
    int i0 = 1000000; int j0 = 1000000; int i1 = -1; int j1 = -1;
    for (int bj = 0; bj < NB; bj++) for (int bi = 0; bi < NB; bi++) {
      float4 kb = blocks(g * NB + bi, l * NB + bj);
      if (kb.x > kb.z || kb.z < X0 || kb.x > X1 || kb.w < Y0 || kb.y > Y1) continue;
      for (int j = bj * @BS@; j < bj * @BS@ + @BS@ && j < Nc - 1; j++) for (int i = bi * @BS@; i < bi * @BS@ + @BS@ && i < Nc - 1; i++) {
        if (i >= i0 && i <= i1 && j >= j0 && j <= j1) continue;
        float q[16];
        if (corners(g, l, i, j, q) == 0) continue;
        float qx0 = min(min(q[0], q[4]), min(q[8], q[12]));
        float qx1 = max(max(q[0], q[4]), max(q[8], q[12]));
        float qy0 = min(min(q[1], q[5]), min(q[9], q[13]));
        float qy1 = max(max(q[1], q[5]), max(q[9], q[13]));
        if (qx1 < X0 || qx0 > X1 || qy1 < Y0 || qy0 > Y1) continue;
        if (lit(g, l, i, j, q, reach) == 0) continue;
        i0 = i < i0 ? i : i0; i1 = i > i1 ? i : i1; j0 = j < j0 ? j : j0; j1 = j > j1 ? j : j1;   // ints: Blink's min/max are float
      }
    }
    if (i1 < 0) { dst() = none; return; }
    dst() = float4(float(i0), float(j0), float(i1), float(j1));
  }
""")

# --------------------------------------------------------------------------- gather
GATHER = _kernel("GLgather",
    "  Image<eRead, eAccessPoint, eEdgeClamped> src;\n  Image<eRead, eAccessRandom, eEdgeClamped> mesh;\n"
    "  Image<eRead, eAccessRandom, eEdgeClamped> stats;\n  Image<eRead, eAccessRandom, eEdgeClamped> tiles;\n"
    "  Image<eRead, eAccessRandom, eEdgeClamped> box;\n  Image<eRead, eAccessRandom, eEdgeClamped> blocks;\n  Image<eWrite> dst;",
    "  int Nc; int T; int newton; int ss; float gain; float detMinScale; float lightEnergy; float3 tint; int addSrc; int raw;\n",
    '    defineParam(Nc, "Nc", 48); defineParam(T, "T", 32); defineParam(newton, "newton", 1); defineParam(ss, "ss", 1);\n'
    '    defineParam(gain, "gain", 1.0f); defineParam(detMinScale, "detMinScale", 1.0f); defineParam(lightEnergy, "lightEnergy", 1000.0f);\n'
    '    defineParam(tint, "tint", float3(1.0f, 1.0f, 1.0f)); defineParam(addSrc, "addSrc", 0); defineParam(raw, "raw", 0);\n',
    "  float scale; float detMin; float rho;\n", r"""
    // direct-image energy (luminance), so lightEnergy = the light's total energy on the plate
    float eDir = 0.0f;
    for (int l = 0; l < nL; l++) eDir += directEnergy(l) * cmf[l * 3 + 1];
    scale = raw != 0 ? 1.0f : (eDir > 1e-12f ? gain * lightEnergy / eDir : 0.0f);
    // Fold limit only. A focused ghost has a tiny |det J| and is meant to be bright (many pupil
    // cells pile into few pixels -- the raster renderer adds them all), so |det J| is floored only
    // where a fold makes it vanish: 1e-4 of the frame's own scale, (pixels per mm)^2.
    float ppmm = fmtW / (2.0f * halfX);
    detMin = detMinScale * 1e-4f * ppmm * ppmm;
    rho = 0.5f * lightSize * 0.017453292519943295f;
""", r"""
  float cross2(float ax, float ay, float bx, float by) { return ax * by - ay * bx; }

  // share of a unit disc on the inner side of a line x radii from its centre
  float discFrac(float m, float r) {
    if (!(r > 1e-12f)) return m >= 0.0f ? 1.0f : 0.0f;
    float x = m / r;
    if (x >= 1.0f) return 1.0f;
    if (x <= -1.0f) return 0.0f;
    return (acos(-x) + x * sqrt(1.0f - x * x)) / 3.14159265358979f;
  }

  // roots (s, t) in [0,1)^2 of the bilinear quad a(0,0) b(1,0) c(0,1) d(1,1) through P. returns count.
  int invBilinear(float Px, float Py, float4 a, float4 b, float4 c, float4 d, float st[]) {
    float ex = b.x - a.x; float ey = b.y - a.y;
    float fx = c.x - a.x; float fy = c.y - a.y;
    float gx = a.x - b.x - c.x + d.x; float gy = a.y - b.y - c.y + d.y;
    float hx = Px - a.x; float hy = Py - a.y;
    float k2 = cross2(gx, gy, fx, fy);
    float k1 = cross2(ex, ey, fx, fy) + cross2(hx, hy, gx, gy);
    float k0 = cross2(hx, hy, ex, ey);
    float ts[2]; int nt = 0;
    float sc = fabs(ex * fy) + fabs(ey * fx) + 1e-12f;
    if (fabs(k2) < 1e-6f * sc) {
      if (fabs(k1) < 1e-12f) return 0;
      ts[0] = -k0 / k1; nt = 1;
    } else {
      float disc = k1 * k1 - 4.0f * k2 * k0;
      if (disc < 0.0f) return 0;
      float sq = sqrt(disc);
      ts[0] = (-k1 - sq) / (2.0f * k2); ts[1] = (-k1 + sq) / (2.0f * k2); nt = 2;
    }
    int n = 0;
    for (int r = 0; r < nt; r++) {
      float t = ts[r];
      if (!(t >= 0.0f && t < 1.0f)) continue;
      float dx = ex + gx * t;
      float dy = ey + gy * t;
      float s = fabs(dx) > fabs(dy) ? (hx - fx * t) / dx : (hy - fy * t) / dy;
      if (!(s >= 0.0f && s < 1.0f)) continue;
      st[n * 2] = s; st[n * 2 + 1] = t; n++;
    }
    return n;
  }

  // Deposit of a thin cell into the pixel centred at (Px, Py): sub-samples at half-pixel spacing
  // along the cell, each with a tent of half-width W px (1 = the raster renderer's bilinear
  // splat; wider for an extended light / smooth spectrum) and its share of the cell's energy.
  float splatCell(float Px, float Py, float4 a, float4 b, float4 c, float4 d, float ls, float lt, float W, float cellA) {
    int Ns = int(clamp(ceil(2.0f * ls), 1.0f, 256.0f));
    int Nt = int(clamp(ceil(2.0f * lt), 1.0f, 256.0f));
    // where along the cell the pixel sits: least squares on the parallelogram a + E s + F t
    float ex = 0.5f * ((b.x - a.x) + (d.x - c.x)); float ey = 0.5f * ((b.y - a.y) + (d.y - c.y));
    float fx = 0.5f * ((c.x - a.x) + (d.x - b.x)); float fy = 0.5f * ((c.y - a.y) + (d.y - b.y));
    float mx = 0.25f * (a.x + b.x + c.x + d.x); float my = 0.25f * (a.y + b.y + c.y + d.y);
    float ee = ex * ex + ey * ey; float ff = fx * fx + fy * fy;
    float s0 = ee > 1e-12f ? 0.5f + ((Px - mx) * ex + (Py - my) * ey) / ee : 0.5f;
    float t0 = ff > 1e-12f ? 0.5f + ((Px - mx) * fx + (Py - my) * fy) / ff : 0.5f;
    float ws = ls > 1e-6f ? 2.0f * W / ls : 2.0f;
    float wt = lt > 1e-6f ? 2.0f * W / lt : 2.0f;
    int ia = int(max(0.0f, floor((s0 - ws) * float(Ns))));
    int ib = int(min(float(Ns - 1), ceil((s0 + ws) * float(Ns))));
    int ja = int(max(0.0f, floor((t0 - wt) * float(Nt))));
    int jb = int(min(float(Nt - 1), ceil((t0 + wt) * float(Nt))));
    float sum = 0.0f;
    for (int jj = ja; jj <= jb; jj++) for (int ii = ia; ii <= ib; ii++) {
      float s = (float(ii) + 0.5f) / float(Ns);
      float t = (float(jj) + 0.5f) / float(Nt);
      float f00 = (1.0f - s) * (1.0f - t); float f10 = s * (1.0f - t); float f01 = (1.0f - s) * t; float f11 = s * t;
      float x = f00 * a.x + f10 * b.x + f01 * c.x + f11 * d.x;
      float y = f00 * a.y + f10 * b.y + f01 * c.y + f11 * d.y;
      float k = max(0.0f, 1.0f - fabs(x - Px) / W) * max(0.0f, 1.0f - fabs(y - Py) / W);
      if (k <= 0.0f) continue;
      float m = f00 * a.z + f10 * b.z + f01 * c.z + f11 * d.z;
      if (m < 0.0f) continue;
      sum += k * (f00 * a.w + f10 * b.w + f01 * c.w + f11 * d.w);
    }
    return sum * cellA / (W * W) / (3.14159265358979f * R0 * R0) / float(Ns * Nt);
  }

  // at (s, t) of a cell: res = (image distance px from the nearest fold -- 1e30 if none --,
  // the fold's unit normal on the image x, y, det J)
  void foldAt(float4 a, float4 b, float4 c, float4 d, float hu, float hv, float s, float t, float res[]) {
    float gx2 = a.x - b.x - c.x + d.x;
    float gy2 = a.y - b.y - c.y + d.y;
    float j11 = ((b.x - a.x) + gx2 * t) / hu;
    float j21 = ((b.y - a.y) + gy2 * t) / hu;
    float j12 = ((c.x - a.x) + gx2 * s) / hv;
    float j22 = ((c.y - a.y) + gy2 * s) / hv;
    float det = j11 * j22 - j12 * j21;
    float gdu = cross2(b.x - a.x, b.y - a.y, gx2, gy2) / (hu * hu * hv);
    float gdv = cross2(gx2, gy2, c.x - a.x, c.y - a.y) / (hu * hv * hv);
    float gradDet = sqrt(gdu * gdu + gdv * gdv);
    float fro = j11 * j11 + j12 * j12 + j21 * j21 + j22 * j22;
    float sMax = sqrt(0.5f * (fro + sqrt(max(fro * fro - 4.0f * det * det, 0.0f))));
    res[0] = gradDet * sMax > 1e-20f ? det * det / (2.0f * sMax * gradDet) : 1e30f;
    res[1] = 0.0f; res[2] = 0.0f; res[3] = det;
    if (fabs(det) > 1e-20f) {
      float nx = (gdu * j22 - gdv * j21) / det;
      float ny = (-gdu * j12 + gdv * j11) / det;
      float nn = sqrt(nx * nx + ny * ny);
      if (nn > 0.0f) { res[1] = nx / nn; res[2] = ny / nn; }
    }
  }

  // A cell's light deposited through the blur kernel K (covariance px^2; the uniform ellipse
  // x^T (4K)^-1 x <= 1, area 4 pi sqrt(det K), edge anti-aliased): sub-samples along the cell
  // at most 0.35 of the kernel's minor radius apart, those that survive the clip, near the pixel.
  float splatKernel(float Px, float Py, float4 a, float4 b, float4 c, float4 d, float ls, float lt, float cellA,
                    float K11, float K12, float K22) {
    float dK = K11 * K22 - K12 * K12;
    if (!(dK > 1e-12f)) return 0.0f;
    float i11 = K22 / (4.0f * dK);
    float i12 = -K12 / (4.0f * dK);
    float i22 = K11 / (4.0f * dK);
    float tr = 4.0f * (K11 + K22);
    float dd = sqrt(max(0.25f * tr * tr - 16.0f * dK, 0.0f));
    float Rmax = sqrt(0.5f * tr + dd);
    float Rmin = sqrt(max(0.5f * tr - dd, 0.0833f));
    float h = max(0.5f, 0.35f * Rmin);
    float eps = max(1.0f, h) / Rmin;
    int Ns = int(clamp(ceil(ls / h), 1.0f, 128.0f));
    int Nt = int(clamp(ceil(lt / h), 1.0f, 128.0f));
    float ex = 0.5f * ((b.x - a.x) + (d.x - c.x)); float ey = 0.5f * ((b.y - a.y) + (d.y - c.y));
    float fx = 0.5f * ((c.x - a.x) + (d.x - b.x)); float fy = 0.5f * ((c.y - a.y) + (d.y - b.y));
    float mx = 0.25f * (a.x + b.x + c.x + d.x); float my = 0.25f * (a.y + b.y + c.y + d.y);
    float ee = ex * ex + ey * ey; float ff = fx * fx + fy * fy;
    float s0 = ee > 1e-12f ? 0.5f + ((Px - mx) * ex + (Py - my) * ey) / ee : 0.5f;
    float t0 = ff > 1e-12f ? 0.5f + ((Px - mx) * fx + (Py - my) * fy) / ff : 0.5f;
    float ws = ls > 1e-6f ? (Rmax + h + 1.0f) / ls : 2.0f;
    float wt = lt > 1e-6f ? (Rmax + h + 1.0f) / lt : 2.0f;
    int ia = int(max(0.0f, floor((s0 - ws) * float(Ns))));
    int ib = int(min(float(Ns - 1), ceil((s0 + ws) * float(Ns))));
    int ja = int(max(0.0f, floor((t0 - wt) * float(Nt))));
    int jb = int(min(float(Nt - 1), ceil((t0 + wt) * float(Nt))));
    float rcut = (1.0f + 0.5f * eps) * (1.0f + 0.5f * eps);
    float sum = 0.0f;
    for (int jj = ja; jj <= jb; jj++) for (int ii = ia; ii <= ib; ii++) {
      float s = (float(ii) + 0.5f) / float(Ns);
      float t = (float(jj) + 0.5f) / float(Nt);
      float f00 = (1.0f - s) * (1.0f - t); float f10 = s * (1.0f - t); float f01 = (1.0f - s) * t; float f11 = s * t;
      float x = f00 * a.x + f10 * b.x + f01 * c.x + f11 * d.x - Px;
      float y = f00 * a.y + f10 * b.y + f01 * c.y + f11 * d.y - Py;
      float r2 = i11 * x * x + 2.0f * i12 * x * y + i22 * y * y;
      if (r2 >= rcut) continue;
      float m = f00 * a.z + f10 * b.z + f01 * c.z + f11 * d.z;
      if (m < 0.0f) continue;
      float prof = clamp((1.0f - sqrt(r2)) / eps + 0.5f, 0.0f, 1.0f);
      sum += prof * (f00 * a.w + f10 * b.w + f01 * c.w + f11 * d.w);
    }
    // the profile's exact integral: 1 inside r1 = 1 - eps/2, a linear ramp to 0 at r2 = 1 + eps/2
    // (in units of the ellipse, area factor 4 sqrt(det K))
    float r1 = max(1.0f - 0.5f * eps, 0.0f);
    float r2 = 1.0f + 0.5f * eps;
    float I = 6.283185307179586f * (0.5f * r1 * r1 + (0.5f * r2 * (r2 * r2 - r1 * r1) - (r2 * r2 * r2 - r1 * r1 * r1) / 3.0f) / eps);
    return sum * cellA / float(Ns * Nt) / (3.14159265358979f * R0 * R0) / (I * 4.0f * sqrt(dK));
  }

  // (margin, x, y) at (s, t) of cell (i, j) in another wavelength layer; 0 if not all traced
  int layerAt(int g, int l, int i, int j, float s, float t, float res[]) {
    float4 a = mesh(g * Nc + i, l * Nc + j);
    float4 b = mesh(g * Nc + i + 1, l * Nc + j);
    float4 c = mesh(g * Nc + i, l * Nc + j + 1);
    float4 d = mesh(g * Nc + i + 1, l * Nc + j + 1);
    if (a.z < -1e18f || b.z < -1e18f || c.z < -1e18f || d.z < -1e18f) return 0;
    float f00 = (1.0f - s) * (1.0f - t); float f10 = s * (1.0f - t); float f01 = (1.0f - s) * t; float f11 = s * t;
    res[0] = f00 * a.z + f10 * b.z + f01 * c.z + f11 * d.z;
    res[1] = f00 * a.x + f10 * b.x + f01 * c.x + f11 * d.x;
    res[2] = f00 * a.y + f10 * b.y + f01 * c.y + f11 * d.y;
    return 1;
  }

  // energy at pixel point (Px, Py) from every ghost and wavelength
  void gatherAt(float Px, float Py, float acc[]) {
    float st[4]; float o[4]; float o1[3]; float o2[3]; float la[3]; float lb[3];
    for (int g = 0; g < nG; g++) {
      float4 bb = stats(g, 0);
      if (bb.x > bb.z || Px < bb.x - 1.0f || Px > bb.z + 1.0f || Py < bb.y - 1.0f || Py > bb.w + 1.0f) continue;
      float4 FJ = stats(g, 1);
      float4 rr = stats(g, 2);
      float reach = rr.x + rr.y;
      float4 bx = box(g, 0);
      // the light's disc through this ghost's field Jacobian: covariance rho^2/4 F F^T, px^2
      float S11 = 0.25f * rho * rho * (FJ.x * FJ.x + FJ.z * FJ.z);
      float S12 = 0.25f * rho * rho * (FJ.x * FJ.y + FJ.z * FJ.w);
      float S22 = 0.25f * rho * rho * (FJ.y * FJ.y + FJ.w * FJ.w);
      int soft = (rho > 0.0f || smoothSpec != 0) ? 1 : 0;
      float hu = (bx.z - bx.x) / float(Nc - 1);
      float hv = (bx.w - bx.y) / float(Nc - 1);
      float cellA = hu * hv;
      float tw = (bb.z - bb.x) / float(T);
      float th = (bb.w - bb.y) / float(T);
      int tx = tw > 0.0f ? int(floor((Px - bb.x) / tw)) : 0;
      int ty = th > 0.0f ? int(floor((Py - bb.y) / th)) : 0;
      tx = tx < 0 ? 0 : (tx >= T ? T - 1 : tx);
      ty = ty < 0 ? 0 : (ty >= T ? T - 1 : ty);
      float rad = 1.0f + reach;
      for (int l = 0; l < nL; l++) {
        float4 rc = tiles(g * T + tx, l * T + ty);
        if (rc.x > rc.z) continue;
        int i0 = int(rc.x); int j0 = int(rc.y); int i1 = int(rc.z); int j1 = int(rc.w);
        float e = 0.0f;
        // whole blocks of cells first (a folded ghost's tile range spans much of its mesh)
        int NB = (Nc - 2) / @BS@ + 1;
        for (int bj = j0 / @BS@; bj <= j1 / @BS@; bj++) for (int bi = i0 / @BS@; bi <= i1 / @BS@; bi++) {
        float4 kb = blocks(g * NB + bi, l * NB + bj);
        if (kb.x > kb.z || Px < kb.x - rad || Px > kb.z + rad || Py < kb.y - rad || Py > kb.w + rad) continue;
        int ja = j0 > bj * @BS@ ? j0 : bj * @BS@;
        int jb = j1 < bj * @BS@ + @BS@ - 1 ? j1 : bj * @BS@ + @BS@ - 1;
        int ia = i0 > bi * @BS@ ? i0 : bi * @BS@;
        int ib = i1 < bi * @BS@ + @BS@ - 1 ? i1 : bi * @BS@ + @BS@ - 1;
        for (int j = ja; j <= jb; j++) for (int i = ia; i <= ib; i++) {
          float q[16];
          if (corners(g, l, i, j, q) == 0) continue;
          float4 a = float4(q[0], q[1], q[2], q[3]);
          float4 b = float4(q[4], q[5], q[6], q[7]);
          float4 c = float4(q[8], q[9], q[10], q[11]);
          float4 d = float4(q[12], q[13], q[14], q[15]);
          // most cells of the tile's index range are nowhere near this pixel: reject on the
          // quad's bounds first (the thin-cell tent and soft edges reach rad px past them)
          if (Px < min(min(a.x, b.x), min(c.x, d.x)) - rad || Px > max(max(a.x, b.x), max(c.x, d.x)) + rad ||
              Py < min(min(a.y, b.y), min(c.y, d.y)) - rad || Py > max(max(a.y, b.y), max(c.y, d.y)) + rad) continue;
          if (lit(g, l, i, j, q, reach) == 0) continue;
          // all four corners traced and surviving: the surviving region is an intersection of
          // convex sets, so no clip edge crosses this cell -- interpolate, no trace
          int inner = (a.z >= 0.0f && b.z >= 0.0f && c.z >= 0.0f && d.z >= 0.0f) ? 1 : 0;
          float area = 0.5f * fabs(cross2(d.x - a.x, d.y - a.y, c.x - b.x, c.y - b.y));
          float ls = max(sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)), sqrt((d.x - c.x) * (d.x - c.x) + (d.y - c.y) * (d.y - c.y)));
          float lt = max(sqrt((c.x - a.x) * (c.x - a.x) + (c.y - a.y) * (c.y - a.y)), sqrt((d.x - b.x) * (d.x - b.x) + (d.y - b.y) * (d.y - b.y)));
          // the band's spread at this node (neighbouring wavelength layers, cell centre)
          float dLx = 0.0f; float dLy = 0.0f; float dLm = 0.0f;
          if (soft == 1 && smoothSpec != 0 && nL > 1) {
            int up = l + 1 < nL ? layerAt(g, l + 1, i, j, 0.5f, 0.5f, la) : 0;
            int dn = l > 0 ? layerAt(g, l - 1, i, j, 0.5f, 0.5f, lb) : 0;
            float cx = 0.25f * (a.x + b.x + c.x + d.x);
            float cy = 0.25f * (a.y + b.y + c.y + d.y);
            float cm = 0.25f * (a.z + b.z + c.z + d.z);
            if (up == 1 && dn == 1) { dLx = 0.5f * (la[1] - lb[1]); dLy = 0.5f * (la[2] - lb[2]); dLm = 0.5f * (la[0] - lb[0]); }
            else if (up == 1) { dLx = la[1] - cx; dLy = la[2] - cy; dLm = la[0] - cm; }
            else if (dn == 1) { dLx = cx - lb[1]; dLy = cy - lb[2]; dLm = cm - lb[0]; }
            float dLn = sqrt(dLx * dLx + dLy * dLy);
            if (dLn > rr.y && dLn > 0.0f) { float sc = rr.y / dLn; dLx *= sc; dLy *= sc; dLm *= sc; }
          }
          if (soft == 0) {
            // A cell thinner than a pixel (a line caustic -- an anamorphic streak --, a fold, or a
            // ghost focused to a few pixels) is missed by pixel centres: deposit it as the raster
            // renderer does, from sub-samples near the pixel.
            if (area < 1.0f * max(max(ls, lt), 1.0f)) {
              if (Px < min(min(a.x, b.x), min(c.x, d.x)) - 1.0f || Px > max(max(a.x, b.x), max(c.x, d.x)) + 1.0f ||
                  Py < min(min(a.y, b.y), min(c.y, d.y)) - 1.0f || Py > max(max(a.y, b.y), max(c.y, d.y)) + 1.0f) continue;
              e += splatCell(Px, Py, a, b, c, d, ls, lt, 1.0f, cellA);
              continue;
            }
          } else {
            // An extended light / a band of wavelengths blurs this ghost by a kernel K (covariance,
            // px^2): the light's disc through the ghost's field Jacobian, the band's spread, the
            // pixel. Cells small next to K, and cells at a fold (where the per-point density is
            // singular), are deposited THROUGH K -- the exact convolution, so focused ghosts become
            // images of the light and caustic rims blur on both sides; large smooth cells go on
            // below, per point with soft clip edges.
            float K11 = S11 + 0.0833f + dLx * dLx / 12.0f;
            float K12 = S12 + dLx * dLy / 12.0f;
            float K22 = S22 + 0.0833f + dLy * dLy / 12.0f;
            float fi[4];
            foldAt(a, b, c, d, hu, hv, 0.5f, 0.5f, fi);
            float hwn = 2.0f * sqrt(max(fi[1] * fi[1] * K11 + 2.0f * fi[1] * fi[2] * K12 + fi[2] * fi[2] * K22, 0.0f));
            // "small" against the light's own kernel (the band's spread alone is handled per
            // point by the soft edges below unless the cell sits at a fold)
            float areaL = 12.566370614359172f * sqrt(max((S11 + 0.0833f) * (S22 + 0.0833f) - S12 * S12, 1e-12f));
            if (area < 0.25f * areaL || fi[0] < 2.0f * hwn) {
              e += splatKernel(Px, Py, a, b, c, d, ls, lt, cellA, K11, K12, K22);
              continue;
            }
          }
          int nr = invBilinear(Px, Py, a, b, c, d, st);
          for (int r = 0; r < nr; r++) {
            float s = st[r * 2];
            float t = st[r * 2 + 1];
            float u = bx.x + hu * (float(i) + s);
            float v = bx.y + hv * (float(j) + t);
            // Jacobian of the bilinear cell (pixels per pupil mm)
            float gx2 = a.x - b.x - c.x + d.x;
            float gy2 = a.y - b.y - c.y + d.y;
            float j11 = ((b.x - a.x) + gx2 * t) / hu;
            float j21 = ((b.y - a.y) + gy2 * t) / hu;
            float j12 = ((c.x - a.x) + gx2 * s) / hv;
            float j22 = ((c.y - a.y) + gy2 * s) / hv;
            if (newton != 0) {
              float dl = min(hu, hv) * 0.05f;
              if (traceRay(gQ[g], gP[g], l, u, v, tX, tY, 0, o) == 1
                  && traceRay(gQ[g], gP[g], l, u + dl, v, tX, tY, 0, o1) == 1
                  && traceRay(gQ[g], gP[g], l, u, v + dl, tX, tY, 0, o2) == 1) {
                float fx0 = toPxX(o[0]); float fy0 = toPxY(o[1]);
                j11 = (toPxX(o1[0]) - fx0) / dl; j21 = (toPxY(o1[1]) - fy0) / dl;
                j12 = (toPxX(o2[0]) - fx0) / dl; j22 = (toPxY(o2[1]) - fy0) / dl;
                float det0 = j11 * j22 - j12 * j21;
                if (fabs(det0) > 1e-20f) {
                  float rx = Px - fx0;
                  float ry = Py - fy0;
                  float du = (j22 * rx - j12 * ry) / det0;
                  float dv = (-j21 * rx + j11 * ry) / det0;
                  if (fabs(du) < hu && fabs(dv) < hv) { u += du; v += dv; }
                }
              }
            }
            float f00 = (1.0f - s) * (1.0f - t); float f10 = s * (1.0f - t); float f01 = (1.0f - s) * t; float f11 = s * t;
            float wh; float mh;
            if (inner == 1 && newton == 0) {
              wh = f00 * a.w + f10 * b.w + f01 * c.w + f11 * d.w;
              mh = f00 * a.z + f10 * b.z + f01 * c.z + f11 * d.z;
            } else {
              if (traceRay(gQ[g], gP[g], l, u, v, tX, tY, 5, o) == 0) continue;
              wh = o[2]; mh = o[3];
            }
            float det = j11 * j22 - j12 * j21;
            float adet = sqrt(det * det + detMin * detMin);
            // Soft clip edges: gP = the margin's gradient over the image (mm per px); the light's
            // disc moves the ghost by F delta, so the margin at this pixel moves by gP.F.delta;
            // across the band it moves by dLm - gP.dL. The share of both that keeps the ray alive.
            float sig2 = 0.0f;
            if (soft == 1 && a.z > -1e18f && b.z > -1e18f && c.z > -1e18f && d.z > -1e18f && fabs(det) > 1e-20f) {
              float dms = ((b.z - a.z) + (a.z - b.z - c.z + d.z) * t) / hu;
              float dmt = ((c.z - a.z) + (a.z - b.z - c.z + d.z) * s) / hv;
              float gPx = (dms * j22 - dmt * j21) / det;
              float gPy = (-dms * j12 + dmt * j11) / det;
              float sx = gPx * FJ.x + gPy * FJ.y;
              float sy = gPx * FJ.z + gPy * FJ.w;
              float dm = dLm - gPx * dLx - gPy * dLy;
              sig2 = rho * rho * (sx * sx + sy * sy) + dm * dm / 3.0f;
            }
            float frac = discFrac(mh, sqrt(sig2));
            if (frac <= 0.0f) continue;
            // Fold caustics: near a fold x(u) ~ a u^2 and the point value 1/|det| diverges, while
            // the pixel's true (box) average stays finite. det is linear across a bilinear cell, so
            // its gradient comes from the cell; with the larger stretch sMax of J that gives the
            // hit's image distance from the fold, xf = det^2 / (2 sMax |grad det|) px, and the exact
            // pixel average of a 1/sqrt(x) fold relative to its point value:
            //   C(xf) = 2 sqrt(xf) (sqrt(xf + 1/2) - sqrt(max(xf - 1/2, 0)))  (-> 1 far from folds)
            float fh[4];
            foldAt(a, b, c, d, hu, hv, s, t, fh);
            float xf = fh[0];
            float corr = xf < 64.0f ? 2.0f * sqrt(xf) * (sqrt(xf + 0.5f) - sqrt(max(xf - 0.5f, 0.0f))) : 1.0f;
            e += wh * frac * corr / (3.14159265358979f * R0 * R0 * adet);
          }
        }
        }
        acc[0] += e * cmf[l * 3]; acc[1] += e * cmf[l * 3 + 1]; acc[2] += e * cmf[l * 3 + 2];
      }
    }
  }

  void process(int2 pos) {
    // a BlinkScript's region is the union of its inputs' (the mesh can be wider than the frame)
    if (pos.x < 0 || pos.y < 0 || float(pos.x) >= fmtW || float(pos.y) >= fmtH) { dst() = float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    float acc[3];
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f;
    int n = ss < 1 ? 1 : ss;
    for (int b = 0; b < n; b++) for (int a = 0; a < n; a++)
      gatherAt(float(pos.x) + (float(a) + 0.5f) / float(n), float(pos.y) + (float(b) + 0.5f) / float(n), acc);
    float k = scale / float(n * n);
    float4 s = src();
    float4 out = float4(acc[0] * k * tint.x, acc[1] * k * tint.y, acc[2] * k * tint.z, 0.0f);
    if (addSrc != 0) out = float4(out.x + s.x, out.y + s.y, out.z + s.z, s.w);
    dst() = out;
  }
""".replace("void process", CAND + "\n  void process", 1))

# --------------------------------------------------------------------------- starburst
STAR = _kernel("GLstar",
    "  Image<eRead, eAccessPoint, eEdgeClamped> src;\n  Image<eWrite> dst;",
    "  float gain; float lightEnergy; float3 tint; float rMinPx; int raw;\n",
    '    defineParam(gain, "gain", 1.0f); defineParam(lightEnergy, "lightEnergy", 1000.0f);\n'
    '    defineParam(tint, "tint", float3(1.0f, 1.0f, 1.0f)); defineParam(rMinPx, "rMinPx", 2.0f); defineParam(raw, "raw", 0);\n',
    "  float eDirL[@ML@]; float eDirLum; float edgeN[@ME@]; float edgeL[@ME@]; int nEdge; float arcA[@ME@]; float arcB[@ME@]; int nArc;"
    " float aStop; float srcX; float srcY; float ppm;\n", r"""
    // direct energy per wavelength (same units as the ghosts)
    eDirLum = 0.0f;
    for (int l = 0; l < @ML@; l++) eDirL[l] = 0.0f;
    for (int l = 0; l < nL; l++) {
      eDirL[l] = directEnergy(l);
      eDirLum += eDirL[l] * cmf[l * 3 + 1];
    }
    // the iris: straight edges (normal, chord length) and round arcs (angle ranges), stop coordinates
    nEdge = 0; nArc = 0;
    float Rc = irisClear;
    float Rh = irisSemi;
    if (blades >= 3) {
      float sector = 6.283185307179586f / float(blades);
      float rin = Rh * cos(0.5f * sector);
      if (Rc <= 0.0f || Rc >= Rh) {
        for (int k = 0; k < blades && k < @ME@; k++) { edgeN[k] = irisRot + (float(k) + 0.5f) * sector; edgeL[k] = 2.0f * Rh * sin(0.5f * sector); }
        nEdge = blades < @ME@ ? blades : @ME@;
      } else if (Rc > rin) {
        float c = sqrt(Rc * Rc - rin * rin);
        float a = atan2(c, rin);
        for (int k = 0; k < blades && k < @ME@; k++) {
          float th = irisRot + (float(k) + 0.5f) * sector;
          edgeN[k] = th; edgeL[k] = 2.0f * c; arcA[k] = th + a; arcB[k] = th + sector - a;
        }
        nEdge = blades < @ME@ ? blades : @ME@; nArc = nEdge;
      } else { arcA[0] = 0.0f; arcB[0] = 6.283185307179586f; nArc = 1; }
      aStop = openArea(Rc > 0.0f ? Rc : 1e9f, Rh);
    } else {
      arcA[0] = 0.0f; arcB[0] = 6.283185307179586f; nArc = 1; Rc = Rh; aStop = 3.14159265358979f * Rh * Rh;
    }
    srcX = (lightX / fmtW - 0.5f) * 2.0f * halfX;
    srcY = (0.5f - lightY / fmtH) * 2.0f * halfY;
    ppm = fmtW / (2.0f * halfX);
""", r"""
  float wrap(float a) { return a - 6.283185307179586f * floor(a / 6.283185307179586f); }

  // sine integral Si(z) and Cin(z) = gamma + ln z - Ci(z), z >= 0: series below 4,
  // Abramowitz & Stegun 5.2.38-39 auxiliary functions above (|error| < 6e-7)
  void sici(float z, float res[]) {
    if (z < 4.0f) {
      float z2 = z * z;
      float p = z; float fa = 1.0f; float si = z;
      for (int k = 1; k < 16; k++) { p *= -z2; fa *= float(2 * k) * float(2 * k + 1); si += p / (float(2 * k + 1) * fa); }
      float q = 1.0f; float fb = 1.0f; float cin = 0.0f;
      for (int k = 1; k < 16; k++) { q *= -z2; fb *= float(2 * k - 1) * float(2 * k); cin -= q / (float(2 * k) * fb); }
      res[0] = si; res[1] = cin;
      return;
    }
    float y = z * z;
    float f = (((y + 38.027264f) * y + 265.187033f) * y + 335.677320f) * y + 38.102495f;
    f /= ((((y + 40.021433f) * y + 322.624911f) * y + 570.236280f) * y + 157.105423f) * z;
    float g = (((y + 42.242855f) * y + 302.757865f) * y + 352.018498f) * y + 21.821899f;
    g /= ((((y + 48.196927f) * y + 482.485984f) * y + 1114.978885f) * y + 449.690326f) * y;
    float cz = cos(z);
    float sz = sin(z);
    res[0] = 1.5707963267948966f - f * cz - g * sz;
    res[1] = 0.5772156649015329f + log(z) - (f * sz - g * cz);
  }

  // second antiderivative of the unit sinc^2 profile, less its linear part (which a second
  // difference cancels anyway)
  float psi2(float X) {
    float ax = fabs(X);
    float z = 6.283185307179586f * ax;
    float sc[2];
    sici(z, sc);
    return (ax * sc[0] - sc[1] / 6.283185307179586f + cos(z) / 6.283185307179586f) / 3.14159265358979f;
  }

  // an edge's spike seen across: the sinc^2 profile with first nulls at +-w px (unit integral),
  // through the 1-px bilinear tent, at offset a px. Far out, its oscillation-averaged tail.
  float edgeProfile(float a, float w) {
    float aa = fabs(a);
    if (w < 0.02f) return max(0.0f, 1.0f - aa);
    if (aa > max(6.0f, 16.0f * w)) return w / (2.0f * 9.8696044f) * log(aa * aa / (aa * aa - 1.0f));
    return w * (psi2((a + 1.0f) / w) - 2.0f * psi2(a / w) + psi2((a - 1.0f) / w));
  }

  void process(int2 pos) {
    float xm = ((float(pos.x) + 0.5f) / fmtW - 0.5f) * 2.0f * halfX - srcX;
    float ym = (0.5f - (float(pos.y) + 0.5f) / fmtH) * 2.0f * halfY - srcY;
    float rad = sqrt(xm * xm + ym * ym);
    float4 s = src();
    // an extended light: the pattern is convolved with the light's own image, radius rSrc px
    float rSrc = 0.5f * lightSize * 0.017453292519943295f * efl * ppm;
    float rMin = rSrc >= 0.75f ? 0.0f : rMinPx;
    if (rad * ppm < rMin || eDirLum <= 0.0f) { dst() = float4(0.0f, 0.0f, 0.0f, 0.0f); return; }
    // the 1/r^2 and 1/r^3 falloffs averaged over the light's image (mm): finite at its centre
    float soft2 = 0.25f * (rSrc / ppm) * (rSrc / ppm);
    float phi = atan2(ym, xm);
    float acc[3]; acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f;
    float px = 1.0f / ppm;
    for (int l = 0; l < nL; l++) {
      float lamMm = lam[l] * 1e-6f;
      float e = 0.0f;
      // spikes: each straight edge throws a line along +-normal with energy per length
      //   L lambda f / (4 pi^2 m r^2) per unit pupil energy, and across it the edge's sinc^2
      //   (first nulls at lambda f / (m L)), as tools/starburst.py deposits it
      for (int k = 0; k < nEdge; k++) {
        float c = cos(edgeN[k]);
        float sn = sin(edgeN[k]);
        float along = xm * c + ym * sn;
        float aAlong = fabs(along) * ppm;
        if (aAlong < rMin && rSrc < 0.75f) continue;
        float across = -xm * sn + ym * c;
        float wpx = lamMm * efl / (mEP * edgeL[k]) * ppm;
        float prof = 0.0f;
        if (rSrc < 0.75f) prof = edgeProfile(across * ppm, wpx);
        else {
          // the spike across = the light's disc seen edge-on (a semicircle), widened by the
          // edge's own sinc^2 and the pixel; unit integral
          float R = sqrt(rSrc * rSrc + 0.25f * wpx * wpx + 0.333f);
          float aa = across * ppm;
          prof = 2.0f * sqrt(max(R * R - aa * aa, 0.0f)) / (3.14159265358979f * R * R);
        }
        if (prof <= 0.0f) continue;
        // an edge's exact far field is L^2 q_n^2 / q^4 sinc^2(L q_t / 2): the 1/along^2 line times
        // the transverse sinc^2, times cos^4 of the angle off the normal, which takes the tail
        // smoothly to nothing beside the spike
        float c2 = (along * along + soft2) / (along * along + soft2 + across * across);
        float lineE = eDirL[l] * edgeL[k] * lamMm * efl / (4.0f * 9.8696044f * mEP * aStop) / (along * along + soft2);
        e += lineE * px * prof * c2 * c2;        // energy per unit length x one pixel of length
      }
      // round arcs: Airy-like far field, R lambda f / (4 pi^2 m r^3) per arc point facing the pixel
      if (nArc > 0) {
        float cnt = 0.0f;
        for (int k = 0; k < nArc; k++) {
          float a0 = arcA[k];
          float w = arcB[k] - arcA[k];
          if (wrap(phi - a0) <= w) cnt += 1.0f;
          if (wrap(phi + 3.14159265358979f - a0) <= w) cnt += 1.0f;
        }
        float Rc = blades >= 3 ? irisClear : irisSemi;
        e += eDirL[l] * cnt * Rc * lamMm * efl / (4.0f * 9.8696044f * mEP * aStop) / pow(rad * rad + soft2, 1.5f) * px * px;
      }
      acc[0] += e * cmf[l * 3]; acc[1] += e * cmf[l * 3 + 1]; acc[2] += e * cmf[l * 3 + 2];
    }
    float k = raw == 1 ? 1.0f : gain * lightEnergy / eDirLum;
    dst() = float4(acc[0] * k * tint.x, acc[1] * k * tint.y, acc[2] * k * tint.z, 0.0f);
  }
""")

ALL = {"GLbox": BOX, "GLmesh": MESH, "GLstats": STATS, "GLblocks": BLOCKS, "GLtiles": TILES, "GLgather": GATHER, "GLstar": STAR}


def param_table(src):
    """{param: (type, length)} declared in a kernel's param: section."""
    import re
    sec = src.split("param:", 1)[1].split("local:", 1)[0]
    return dict((m.group(2), (m.group(1), int(m.group(3)) if m.group(3) else 1))
                for m in re.finditer(r'\b(float3|float|int|bool)\s+(\w+)\s*(?:\[(\d+)\])?\s*;', sec))


PARAMS = dict((name, param_table(src)) for name, src in ALL.items())


def knob(kernel, param):
    """BlinkScript names a param's knob <kernel>_<label>; every label here is the param's own name."""
    return "%s_%s" % (kernel, param)
