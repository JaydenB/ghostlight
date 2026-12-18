// loops_cli lens out.f32 key=value ...: renders the metal loops (gl_loops.h) alone: [loops, glow] x H x W x 3 floats, row 0 = the top
#include <cstdio>
#include <cstring>
#include "gl_loops.h"
int main(int c, char** v) {
  gll::Settings S; bf::Settings& B = S.b; B.W = 900; B.H = 600; B.ircut = bf::kNoFilter; B.light[0] = B.light[1] = B.light[2] = 1; double x = 0.5, y = 0.5; int coat = 0;
  for (int i = 3; i < c; ++i) { char* e = strchr(v[i], '='); const std::string k(v[i], e - v[i]); const double a = atof(e + 1);
    if (k == "W") B.W = int(a); else if (k == "H") B.H = int(a); else if (k == "x") x = a; else if (k == "y") y = a; else if (k == "light") B.lightSizeDeg = float(a); else if (k == "nL") B.nL = int(a); else if (k == "space") B.space = int(a);
    else if (k == "loops") S.loops = a != 0; else if (k == "bevel") S.bevel = a != 0; else if (k == "lip") S.lip = a != 0; else if (k == "lipfrac") S.lipFrac = float(a); else if (k == "halfX") B.halfX = float(a); else if (k == "bmarks") S.bevelMarks = int(a); else if (k == "bdeg") S.bevelDeg = float(a); else if (k == "bmm") S.bevelMm = float(a);
    else if (k == "metal") S.metal = int(a); else if (k == "satin") S.satinUm = float(a); else if (k == "marks") S.markDepthUm = float(a); else if (k == "pitch") S.markPitchUm = float(a); else if (k == "streak") S.streakDeg = float(a); else if (k == "seed") S.seed = int(a); else if (k == "glints") S.glints = a != 0; else if (k == "gmarks") S.glintMarks = a != 0; else if (k == "gband") S.glintBand = float(a); else if (k == "facet") S.facetUm = float(a); else if (k == "facetx") S.facetAcrossUm = float(a); else if (k == "fjit") S.facetJitter = float(a); else if (k == "lobe") S.lobeDeg = float(a); else if (k == "lobet") S.lobeTDeg = float(a);
    else if (k == "focus") S.focusMm = float(a); else if (k == "rays") S.raysM = float(a); else if (k == "smooth") S.smoothPx = float(a); else if (k == "fno") B.fno = float(a); else if (k == "blades") B.blades = int(a); else if (k == "hood") B.hood = int(a); else if (k == "hood_depth") B.hoodDepth = float(a); else if (k == "ir") B.ircut = int(a); else if (k == "coating") B.coatPreset = int(a); else { fprintf(stderr, "key %s\n", v[i]); return 2; } }
  B.lightX = float(x * B.W); B.lightY = float(y * B.H);
  const char* t = bf::presetText(atoi(v[1])); glc::LensData L; std::string err; if (!t || !glc::parseLens(t, L, err)) { fprintf(stderr, "lens: %s\n", err.c_str()); return 1; }
  gll::Result R; if (!gll::render(L, S, R, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  printf("loops %.4f%% glow %.4f%% in %.2f s\n", 100 * R.loopShare, 100 * R.glowShare, R.seconds);
  FILE* f = fopen(v[2], "wb"); for (auto* I : {&R.loops, &R.glow}) for (int j = B.H - 1; j >= 0; --j) fwrite(&(*I)[size_t(j) * B.W * 3], 4, size_t(B.W) * 3, f); fclose(f);
}
