R"GLMSL(

  float sag(int k, float r) const constant {
    float R = sR[k];
    float invR = R != 0.0f ? 1.0f / R : 0.0f;
    float r2 = r * r;
    float D = 1.0f - (1.0f + sK[k]) * invR * invR * r2;
    if (D <= 0.0f) return 1e30f;
    float z = invR * r2 / (1.0f + sqrt(D));
    float rp = r2 * r2;
    for (int i = 0; i < 8; i++) { z += sT[k * 8 + i] * rp; rp *= r2; }
    return z;
  }

  // d(sag)/dr, exact (a finite difference is noise in 32-bit float on the GPU)
  float dsag(int k, float r) const constant {
    float R = sR[k];
    float c = R != 0.0f ? 1.0f / R : 0.0f;
    float D = 1.0f - (1.0f + sK[k]) * c * c * r * r;
    if (D <= 0.0f) return 0.0f;
    float g = c * r / sqrt(D);
    float rp = r * r * r;
    for (int i = 0; i < 8; i++) { g += float(2 * i + 4) * sT[k * 8 + i] * rp; rp *= r * r; }
    return g;
  }

  // nearest valid root to the vertex among roots ahead of the ray; -1 if none
  float pickRoot(float t1, float t2, float pz, float dz, float zv) const constant {
    bool v1 = t1 > 1e-7f;
    bool v2 = t2 > 1e-7f;
    bool closer2 = fabs(pz + t2 * dz - zv) < fabs(pz + t1 * dz - zv);
    if (v2 && (!v1 || closer2)) return t2;
    if (v1) return t1;
    return -1.0f;
  }

  // intersect surface k: h = hit, n = unit normal against the ray. 1 = ok.
  int isect(int k, thread float* p, thread float* d, thread float* h, thread float* n) const constant {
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

  float fresnelR(float cosi, float n1, float n2) const constant {
    cosi = fabs(cosi);
    float eta = n1 / n2;
    float s2 = eta * eta * (1.0f - cosi * cosi);
    if (s2 >= 1.0f) return 1.0f;
    float ct = sqrt(1.0f - s2);
    float rs = (n1 * cosi - n2 * ct) / (n1 * cosi + n2 * ct);
    float rp = (n2 * cosi - n1 * ct) / (n2 * cosi + n1 * ct);
    return 0.5f * (rs * rs + rp * rp);
  }

  float surfaceR(int k, float cosi, float n1, float n2, float lamNm) const constant {
    int model = sCoat[k];
    if (model == 3) {
      float ci = fabs(cosi);
      float s = n1 * sqrt(max(0.0f, 1.0f - ci * ci));
      if (s >= 0.9995f) return fresnelR(ci, n1, n2);
      float a = asin(s) * 7.081501f;
      int ia = min(int(a), 10);
      float fa = a - float(ia);
      float b = clamp((lamNm - 380.0f) * 0.05f, 0.0f, 19.999f);
      int ib = min(int(b), 19);
      float fb = b - float(ib);
      int o = (sLayers[k] * 21 + ib) * 12 + ia;
      float r0 = coatR[o] + fa * (coatR[o + 1] - coatR[o]);
      float r1 = coatR[o + 12] + fa * (coatR[o + 13] - coatR[o + 12]);
      return clamp(r0 + fb * (r1 - r0), 0.0f, 1.0f);
    }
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

  // signed distance (mm) of a stop hit inside the iris edge: > 0 inside, < 0 clipped. Straight blades as the
  // engine's check_aperture() (a blade tip at irisRot). bladeCurve (0..1): each blade is an arc through its two
  // tips, 1 = a circle. bladeWear: per-blade angle (bladeDA) and distance (bladeDR) errors.
  float irisMargin(float x, float y) const constant {
    float r = sqrt(x * x + y * y);
    if (blades >= 3) {
      float seg = 6.283185307179586f / float(blades);
      float hs = 0.5f * seg;
      float apo = irisSemi * cos(hs);
      float phi = bladeCurve * hs;
      float m = 1e30f;
      if (bladeWear == 0) {
        float a = atan2(y, x) - irisRot;
        a = a - seg * floor(a / seg) - 0.5f * seg;
        if (bladeCurve <= 0.0f) { m = apo - r * cos(a); }
        else {
          float Rb = irisSemi * sin(hs) / sin(phi);
          float dx = r * cos(a) - (apo - Rb * cos(phi));
          float dy = r * sin(a);
          m = Rb - sqrt(dx * dx + dy * dy);
        }
      } else {
        for (int k = 0; k < blades && k < 16; k++) {
          float ang = irisRot + (float(k) + 0.5f) * seg + bladeDA[k];
          float lx = x * cos(ang) + y * sin(ang);
          float ap = apo * (1.0f + bladeDR[k]);
          float v = ap - lx;
          if (bladeCurve > 0.0f) {
            float ly = -x * sin(ang) + y * cos(ang);
            float Rb = irisSemi * sin(hs) / sin(phi);
            float dx = lx - (ap - Rb * cos(phi));
            v = Rb - sqrt(dx * dx + ly * ly);
          }
          m = min(m, v);
        }
      }
      if (irisClear > 0.0f) m = min(m, irisClear - r);
      return m;
    }
    return irisSemi - r;
  }

  int irisOK(float x, float y) const constant {
    if (bladeCurve > 0.0f || bladeWear != 0) return irisMargin(x, y) >= 0.0f ? 1 : 0;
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

  // ---- the metal aperture rings (src/gl_rings.h)
  // signed distance (mm) to blade b's own edge (b 1 .. blades), > 0 on its metal: irisMargin's edge, carried on past the
  // opening's corners, with the edge's curve `cv`
  float bladeEdge(float x, float y, int b, float cv) const constant {
    float hs = 3.141592653589793f / float(blades);
    float ang = irisRot + (float(b) - 0.5f) * 2.0f * hs;
    float ap = irisSemi * cos(hs);
    if (bladeWear != 0) { ang += bladeDA[b - 1]; ap *= 1.0f + bladeDR[b - 1]; }
    float lx = x * cos(ang) + y * sin(ang);
    if (cv <= 0.0f) return lx - ap;
    float ly = -x * sin(ang) + y * cos(ang);
    float Rb = irisSemi * sin(hs) / sin(cv * hs);
    float dx = lx - (ap - Rb * cos(cv * hs));
    return sqrt(dx * dx + ly * ly) - Rb;
  }
  // the blade lying on blade b, on the side it is seen from: the blades lie over each other in a ring, so from the front it
  // is the one before, from behind the one after
  int bladeOver(int b, int front) const constant { return front == 1 ? (b == 1 ? blades : b - 1) : (b == blades ? 1 : b + 1); }
  float seamCurve() const constant { return min(bladeCurve, 0.6f); }      // (blades curved all the way round would never cross)

  // signed distance (mm) of a hit inside the metal: > 0 on it. mb: 0 all of it, 1 .. blades one blade as far as it shows --
  // outside its own edge, and not under the blade that lies on it -- 255 the plate round the clear opening.
  float metalMargin(float x, float y, int front, int mb) const constant {
    float r = sqrt(x * x + y * y);
    if (mb == 255) return r - irisClear;
    if (mb == 0) return -irisMargin(x, y);
    float cs = seamCurve();
    float m = min(bladeEdge(x, y, mb, bladeCurve), min(bladeEdge(x, y, mb, cs), -bladeEdge(x, y, bladeOver(mb, front), cs)));
    return irisClear > 0.0f ? min(m, irisClear - r) : m;
  }
  // the blades are solid: how far a ray along d clears the blade lying on this one and the plate in front of both, > 0 past them
  float metalClear(float x, float y, float dx, float dy, float dz, int front, int mb) const constant {
    if (mb < 1 || mb > 16) return 1e9f;
    float a = 1.0f / max(fabs(dz), 0.05f);
    float m = -bladeEdge(x + dx * a * mThick, y + dy * a * mThick, bladeOver(mb, front), seamCurve());
    if (irisClear > 0.0f) {
      float px = x + dx * a * mPlate;
      float py = y + dy * a * mPlate;
      m = min(m, irisClear - sqrt(px * px + py * py));
    }
    return m;
  }

  float mHash(int i, int j, int k) const constant {
    unsigned int h = (unsigned int)(i) * 374761393u + (unsigned int)(j) * 668265263u + (unsigned int)(k) * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float((h ^ (h >> 16)) & 65535u) / 65535.0f;
  }
  // smooth noise, 0 .. 1, and its slopes: o = value, d/du, d/dv
  void mNoise(float u, float v, int k, thread float* o) const constant {
    float fu = floor(u);
    float fv = floor(v);
    float a = u - fu;
    float b = v - fv;
    int i = int(fu);
    int j = int(fv);
    float da = 6.0f * a * (1.0f - a);
    float db = 6.0f * b * (1.0f - b);
    a = a * a * (3.0f - 2.0f * a);
    b = b * b * (3.0f - 2.0f * b);
    float h0 = mHash(i, j, k);
    float h1 = mHash(i + 1, j, k);
    float h2 = mHash(i, j + 1, k);
    float h3 = mHash(i + 1, j + 1, k);
    o[0] = (1.0f - b) * ((1.0f - a) * h0 + a * h1) + b * ((1.0f - a) * h2 + a * h3);
    o[1] = da * ((1.0f - b) * (h1 - h0) + b * (h3 - h2));
    o[2] = db * ((1.0f - a) * (h2 - h0) + a * (h3 - h1));
  }

  // The metal's surface, lit: how much of facet ml's reflection this point (mm) sends on, at wavelength li. The surface is
  // a height map -- grain, brushing and scratches along the blade (the next blade slides over it there), a little warp, and
  // the blade's edge worn round -- and a point reflects into facet ml as far as its own slope is that facet's. Summed over
  // the facets it is 1 on average. fw: mm of metal one pixel covers; slopes finer than that widen the point's own spread.
  float metalShade(float x, float y, int front, int mb, int ml, int li, float fw) const constant {
    if (mLobeN <= 1) return 1.0f;
    float r = max(sqrt(x * x + y * y), 1e-4f);
    float ax = x / r;                                      // unit vector across the scratches (the other one is along them)
    float ay = y / r;
    float across = r;
    float along = 0.0f;
    float lean = 0.0f;
    int part = mb;
    float edge = 1e9f;
    if (mb == 255 || blades < 3) { along = atan2(y, x) * max(irisClear, irisSemi); part = 255; if (mb == 255) edge = r - irisClear; }   // turned on a lathe: rings
    else {
      float seg = 6.283185307179586f / float(blades);
      if (mb == 0) part = int(floor((atan2(y, x) - irisRot) / seg + 64.0f)) % blades + 1;
      float a = irisRot + (float(part) - 0.5f) * seg;
      ax = cos(a);
      ay = sin(a);
      along = y * ax - x * ay;
      // the next blade slides over this one in an arc round the two blades' pins, which sit a little outside the clear hole
      float bend = 5.2f * max(irisClear, irisSemi) * sin(0.5f * seg);
      float sd = front == 1 ? 1.0f : -1.0f;
      across = x * ax + y * ay + 0.22f * sd * along + along * along / (2.0f * bend);
      lean = 0.22f * sd + along / bend;
      edge = bladeEdge(x, y, part, bladeCurve);
    }
    int k = part * 16 + (front == 1 ? 0 : 8) + mSeed * 4096;
    float o[3];
    float sig = mLobe;
    float su = 0.0f;                                       // the slope here, across and along
    float sv = 0.0f;
    float lost = 0.0f;                                     // slope variance a pixel cannot show
    float refl = 1.0f;                                     // and how bright the metal is
    mNoise(across / 2.3f, along / 1.7f, k + 6, o);         // (nothing on a used blade is quite parallel)
    float ac = across + 0.35f * o[0];
    float g = clamp(1.6f - fw / 0.045f, 0.0f, 1.0f) * mTex;
    lost += 0.17f * (1.0f - g * g);
    float groove = 0.0f;
    if (g > 0.0f) {
      // grain: flecks a few times longer than wide along the blade, in two layers that lean different ways (one alone shows its grid)
      mNoise((ac + 0.12f * along) / 0.030f, along / 0.16f, k, o);
      su += 0.30f / 0.385f * g * o[1];
      sv += 0.30f / 0.385f * g * (0.12f * o[1] + 0.19f * o[2]);
      refl += 0.45f * g * (o[0] - 0.5f);
      mNoise((ac - 0.20f * along) / 0.043f, (along + 7.3f) / 0.10f, k + 7, o);
      su += 0.28f / 0.385f * g * o[1];
      sv += 0.28f / 0.385f * g * (-0.20f * o[1] + 0.43f * o[2]);
      refl += 0.45f * g * (o[0] - 0.5f);
      for (int i = 0; i < 2; i++) {                                                                // single deep scratches, two ways
        mNoise((ac + (i == 0 ? 0.10f : -0.17f) * along) / 0.034f, along / (i == 0 ? 0.9f : 0.45f), k + 1 + 2048 * i, o);
        float n2 = o[0] * o[0];
        float n4 = n2 * n2;
        su += 2.2f * g * n4 * n2 * o[0] * o[1];
        groove = max(groove, n4 * n4);
        refl += 1.1f * g * (n4 * n4 - 0.035f);
      }
    }
    g = clamp(1.6f - fw / 0.11f, 0.0f, 1.0f) * mTex;
    lost += 0.16f * (1.0f - g * g);
    if (g > 0.0f) {
      mNoise(ac / 0.11f, along / 1.9f, k + 2, o);                                                  // brushed along the blade
      su += 0.40f / 0.385f * g * o[1];
      sv += 0.40f / 0.385f * g * o[2] * 0.06f;
      refl += 0.35f * g * (o[0] - 0.5f);
    }
    g = clamp(1.6f - fw / 0.4f, 0.0f, 1.0f) * mTex;
    lost += 0.07f * (1.0f - g * g);
    if (g > 0.0f) {
      mNoise(ac / 0.42f, along / 3.5f, k + 3, o);
      su += 0.26f / 0.385f * g * o[1];
      refl += 0.45f * g * (o[0] - 0.5f);
    }
    lost += 0.12f * (1.0f - mTex * mTex);
    mNoise(ac / 1.7f, along / 2.6f, k + 4, o);                                                     // warp, and patches of wear
    su += 0.34f / 0.385f * mTex * o[1];
    sv += 0.34f / 0.385f * mTex * 0.65f * o[2];
    refl += mTex * 0.6f * (o[0] - 0.5f);
    if (part != 255) refl += mTex * 0.35f * (mHash(part, front, mSeed + 77) - 0.5f);               // no two blades quite alike
    su *= sig;
    sv *= sig;
    // the edge, worn round over its last 0.03 mm: it falls away from the side it is seen from
    if (edge < 0.03f) { float e = 1.0f - max(edge, 0.0f) / 0.03f; su += (front == 1 ? -0.22f : 0.22f) * e * e; }
    // how far this point is from facet ml. Light passing within d of an edge bends by about lambda / 4 pi d
    float fx = mFacet[4 * ml];
    float fy = mFacet[4 * ml + 1];
    float du = fx * ax + fy * ay - su;
    float dv = -fx * ay + fy * ax - (sv + lean * su);
    float s2 = mFacet[4 * ml + 2] * mFacet[4 * ml + 2] + lost * sig * sig;
    float bendE = lam[li] * 1e-6f / (12.566f * max(edge, 0.0015f));
    float u2 = s2 + bendE * bendE;
    float e = mFacet[4 * ml + 3] / (6.2831853f * sqrt(u2 * s2)) * exp(-0.5f * (du * du / u2 + dv * dv / s2));
    // a groove's two walls interfere: its colour turns with the angle
    if (groove > 0.02f) e *= 1.0f + 0.8f * min(1.0f, 3.0f * groove) * cos(6.2831853f * 2.0f * (0.010f + 0.022f * mHash(part, int(floor(ac / 0.034f)), k + 9)) * (fx * ax + fy * ay) / (lam[li] * 1e-6f));
    return e * max(refl, 0.0f);
  }

  // a path's stop crossings: how many, and which one is the metal (-1: none)
  int stopCrossings(int q, int pp) const constant { int b = pp & 255; return (q == stopIdx || b == stopIdx) ? 2 : ((q < stopIdx && stopIdx < b) ? 3 : 1); }
  int metalCrossing(int q, int pp) const constant { return (pp & 255) == stopIdx ? 0 : (q == stopIdx ? 1 : -1); }
  float crossMargin(int q, int pp, int c, float x, float y) const constant {
    if (c == metalCrossing(q, pp)) return metalMargin(x, y, c == 0 ? 1 : 0, (pp >> 8) & 255);
    return irisMargin(x, y);
  }
  // ghost g's p for light s: on a metal path every light also takes its own facet of the finish
  int pathP(int g, int s) const constant { return (gQ[g] == stopIdx || (gP[g] & 255) == stopIdx) ? gP[g] + ((s % max(mLobeN, 1)) << 16) : gP[g]; }
  float ringTex(int q, int pp, int c, float x, float y, float fw, int li) const constant { return c == metalCrossing(q, pp) ? metalShade(x, y, c == 0 ? 1 : 0, (pp >> 8) & 255, pp >> 16, li, fw) : 1.0f; }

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
  int traceRay(int q, int pp, int li, float ux, float uy, float tx, float ty, int clip, thread float* out) const constant {
    int mb = 0;
    int ml = 0;
    if (pp > 255) { ml = pp >> 16; mb = (pp >> 8) & 255; pp = pp & 255; }
    float dzz = sqrt(max(1.0f - tx * tx - ty * ty, 1e-12f));
    float rx = tx;
    float ry = ty;
    float rz = dzz;
    if (lightDist > 0.0f) {
      float qx = ux + tx * lightDist;
      float qy = uy + ty * lightDist;
      float qz = dzz * lightDist;
      float qn = sqrt(qx * qx + qy * qy + qz * qz);
      rx = qx / qn; ry = qy / qn; rz = qz / qn;
    }
    if ((clip == 1 || clip == 6) && ux * ux + uy * uy > R0 * R0) return 0;
    int nStop = 0;
    int alive = (clip == 4 && ux * ux + uy * uy > R0 * R0) ? 0 : 1;
    float marg = R0 - sqrt(ux * ux + uy * uy);
    if (hoodType > 0 && clip != 0 && clip != 2 && clip != 3) {
      float hdx = ux - rx / rz * hoodL;
      float hdy = uy - ry / rz * hoodL;
      float hm = hoodType == 1 ? hoodX - sqrt(hdx * hdx + hdy * hdy) : min(hoodX - fabs(hdx), hoodY - fabs(hdy));
      if (hm < 0.0f && (clip == 1 || clip == 6)) return 0;
      if (hm < 0.0f && clip == 4) alive = 0;
      marg = min(marg, hm);
    }
    float p[3]; float d[3]; float h[3]; float n[3];
    p[0] = ux - rx / rz * 12.0f; p[1] = uy - ry / rz * 12.0f; p[2] = sZ[0] - 12.0f;
    d[0] = rx; d[1] = ry; d[2] = rz;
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
      if (refl == 1 && k == stopIdx && mb > 0) {
        // the metal is solid: a blade leans on the next (its plane passes through the axis), the plate sits in front of them
        float ta = mb <= 16 ? mSlope[2 * mb - 2] : 0.0f;
        float tb = mb <= 16 ? mSlope[2 * mb - 1] : 0.0f;
        float off = (mb == 255 ? mPlate : 0.0f) * (d[2] > 0.0f ? -1.0f : 1.0f);
        float tt = (off + ta * h[0] + tb * h[1]) / (d[2] - ta * d[0] - tb * d[1]);
        h[0] += tt * d[0]; h[1] += tt * d[1]; h[2] += tt * d[2];
        if (clip == 1 || clip == 5 || clip == 7) {
          float mc = metalClear(h[0], h[1], -d[0], -d[1], d[2], d[2] > 0.0f ? 1 : 0, mb);
          if (clip == 1 && mc < 0.0f) return 0;
          marg = min(marg, mc);
        }
      }
      if (clip == 1 && refl == 1 && k == stopIdx) { int c = d[2] > 0.0f ? 0 : 1; out[4 + 2 * c] = h[0]; out[5 + 2 * c] = h[1]; }   // where it hit the metal (ringTex)
      if (clip == 3 && k == stopIdx) { out[0] = h[0]; out[1] = h[1]; out[2] = 1.0f; return 1; }
      if (clip == 6) {
        if (k == stopIdx) { if (nStop < 3) { out[4 + 2 * nStop] = h[0]; out[5 + 2 * nStop] = h[1]; } nStop++; }
        else if (h[0] * h[0] + h[1] * h[1] > sSA[k] * sSA[k]) return 0;
      }
      if (clip == 7) {
        if (k == stopIdx) { if (nStop < 3) { out[4 + 2 * nStop] = h[0]; out[5 + 2 * nStop] = h[1]; } nStop++; }
        else marg = min(marg, sSA[k] - sqrt(h[0] * h[0] + h[1] * h[1]));
      }
      if (clip == 1 || clip == 2) {
        if (k == stopIdx) { if (refl == 1 ? metalMargin(h[0], h[1], d[2] > 0.0f ? 1 : 0, mb) < 0.0f : irisOK(h[0], h[1]) == 0) return 0; }
        else if (clip == 1) { if (h[0] * h[0] + h[1] * h[1] > sSA[k] * sSA[k]) return 0; }
      } else if (clip == 4 && alive == 1) {
        if (k == stopIdx) { if (refl == 1 ? metalMargin(h[0], h[1], d[2] > 0.0f ? 1 : 0, mb) < 0.0f : irisOK(h[0], h[1]) == 0) alive = 0; }
        else if (h[0] * h[0] + h[1] * h[1] > sSA[k] * sSA[k]) alive = 0;
      } else if (clip == 5) {
        marg = min(marg, k == stopIdx ? (refl == 1 ? metalMargin(h[0], h[1], d[2] > 0.0f ? 1 : 0, mb) : irisMargin(h[0], h[1])) : sSA[k] - sqrt(h[0] * h[0] + h[1] * h[1]));
      }
      float n1 = k > 0 ? sN[(k - 1) * 64 + li] : 1.0f;
      float n2 = sN[k * 64 + li];
      float na = d[2] < 0.0f ? n2 : n1;
      float nb = d[2] < 0.0f ? n1 : n2;
      float cosi = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
      if (refl == 1 && k == stopIdx) {
        // metal: the blade's own lean and facet ml of its finish, as slopes of the plane (how much of the surface lies that
        // way is metalShade's to say, point by point)
        float sa = 0.0f;
        float sb = 0.0f;
        if (mb > 0 && mb <= 16) { sa = mSlope[2 * mb - 2]; sb = mSlope[2 * mb - 1]; }
        if (mLobeN > 1) { sa += mFacet[4 * ml]; sb += mFacet[4 * ml + 1]; }
        float sg = n[2];
        float nl = sqrt(1.0f + sa * sa + sb * sb);
        n[0] = -sg * sa / nl; n[1] = -sg * sb / nl; n[2] = sg / nl;
        cosi = -(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
        if (cosi <= 0.0f) return 0;
        int fr = d[2] > 0.0f ? 1 : 0;
        d[0] += 2.0f * cosi * n[0]; d[1] += 2.0f * cosi * n[1]; d[2] += 2.0f * cosi * n[2];
        if (d[2] * (fr == 1 ? 1.0f : -1.0f) >= 0.0f) return 0;
        if (clip == 1 || clip == 5 || clip == 7) {
          float mc = metalClear(h[0], h[1], d[0], d[1], d[2], fr, mb);
          if (clip == 1 && mc < 0.0f) return 0;
          marg = min(marg, mc);
        }
        float c1 = 1.0f - cosi;
        w *= mR[li] + (1.0f - mR[li]) * c1 * c1 * c1 * c1 * c1;
      } else if (refl == 1) {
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
    float t = (sensorDz - p[2]) / d[2];
    if (!(t > 0.0f)) return 0;
    out[0] = p[0] + (sensorDzX - p[2]) / d[2] * d[0]; out[1] = p[1] + t * d[1]; out[2] = alive == 1 ? w : 0.0f;
    if (clip == 5 || clip == 7) out[3] = marg;
    if (clip == 6) out[3] = float(nStop < 3 ? nStop : 3);
    return 1;
  }

  // sensor mm -> Nuke pixel (y up; +y mm is DOWN the frame, as in the CPU renders)
  float toPxX(float x) const constant { return (x / (2.0f * halfX) + 0.5f) * fmtW; }
  float toPxY(float y) const constant { return (0.5f - y / (2.0f * halfY)) * fmtH; }

)GLMSL"
