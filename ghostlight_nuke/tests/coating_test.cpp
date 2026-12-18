// gl_coating.h: the thin-film reflectance against tools/coating_lab.py (the engine's tmm.h), and the presets' seeds.
#include "gl_coating.h"
#include <cstdio>
#include <map>
#include <set>
int main() {
  int bad = 0;
  auto check = [&](const char* n, bool ok, double a, double b) { std::printf("%-58s %s %.3g %.3g\n", n, ok ? "ok  " : "FAIL", a, b); bad += !ok; };
  // R from tools/coating_lab.tmm_reflectance on glass n = 1.6: (aoi, lambda, two-layer amber, four-layer multicoat)
  struct P { double aoi, lam, r2, r4; };
  const P ref[] = {{0, 400, 0.01243, 0.00838}, {0, 600, 0.01211, 0.00706}, {30, 500, 0.01047, 0.01236}, {30, 700, 0.02032, 0.02443}, {60, 400, 0.04001, 0.03937}, {60, 700, 0.06986, 0.09435}};
  const glc::Stack a2{{glc::MgF2, 87.16}, {glc::Al2O3, 184.34}}, a4{{glc::MgF2, 82.24}, {glc::ZrO2, 127.13}, {glc::Al2O3, 31.44}, {glc::ZrO2, 9.81}};
  double worst = 0;
  for (const P& p : ref) {
    const double s = std::sin(p.aoi * M_PI / 180);
    worst = std::max({worst, std::fabs(glc::stackR(a2, 1, 1.6, p.lam, s) - p.r2), std::fabs(glc::stackR(a4, 1, 1.6, p.lam, s) - p.r4)});
  }
  check("thin films vs coating_lab.py (12 values, |dR|)", worst < 2e-5, worst, 0);
  // no coat = bare Fresnel; a quarter wave of MgF2 on n = 1.9 (its own index squared) is nearly perfect at its wavelength
  const double bare = glc::stackR({}, 1, 1.5, 550, 0), qw = glc::stackR({{glc::MgF2, 550 / (4 * glc::filmIndex(glc::MgF2, 550))}}, 1, std::pow(glc::filmIndex(glc::MgF2, 550), 2), 550, 0);
  check("bare glass n 1.5: R 4%", std::fabs(bare - 0.04) < 1e-9, bare, 0.04);
  check("ideal quarter wave: R 0", qw < 1e-9, qw, 0);
  // seeds: every seed deals its make's seed-0 coats to other surfaces (Helios: odd seeds are its second make)
  for (int preset : {2, 3, 4}) {
    const glc::CoatFamily F = glc::presetFamily(preset);
    for (int m : {6, 8, 10, 17}) {
      bool same = true, moved = false; int makes = 0;
      for (int seed = 1; seed <= 10; ++seed) {
        const glc::CoatFamily& G = glc::makeOf(F, seed);
        makes += &G != &F;
        std::map<int, int> base, c; const std::vector<int> k0 = glc::drawKinds(G, m, 0), k = glc::drawKinds(G, m, seed);
        for (int i = 0; i < m; ++i) { base[k0[i]]++; c[k[i]]++; moved = moved || k[i] != k0[i]; }
        same = same && c == base;
      }
      char nm[96]; std::snprintf(nm, sizeof nm, "preset %d: seeds 1-10 deal their make's coats elsewhere (%d)", preset, m);
      check(nm, same && moved && (preset != 3 || makes == 7), m, makes);
    }
  }
  // only seed 0 may leave a surface bare
  { bool none = true; const glc::CoatFamily F = glc::presetFamily(3);
    for (int seed = 1; seed <= 10; ++seed) for (int m : {6, 8, 10, 17}) for (const glc::Stack& st : glc::drawStacks(F, m, seed)) none = none && !st.empty();
    int bare0 = 0; for (const glc::Stack& st : glc::drawStacks(F, 8, 0)) bare0 += st.empty();
    check("Helios: one bare surface at seed 0, none at seeds 1-10", none && bare0 == 1, bare0, 0); }
  // Helios seeds 2-4 mix the purple make's coats (505, 540 nm) and the blue one's (620 nm)
  { const glc::CoatFamily F = glc::presetFamily(3); bool mixed = true;
    for (int seed : {2, 3, 4}) {
      bool purple = false, blue = false;
      for (const glc::Stack& st : glc::drawStacks(F, 8, seed)) { const double d = 4 * st[0].nm * glc::filmIndex(glc::MgF2, 550); purple = purple || d < 580; blue = blue || d > 590; }
      mixed = mixed && purple && blue;
    }
    check("Helios seeds 2-4: purple and blue coats on one lens", mixed, 0, 0); }
  // Helios seed 0 is the matched arrangement: one bare surface, 3rd of the Helios 44-2's eight
  { const std::vector<int> k = glc::drawKinds(glc::presetFamily(3), 8, 0);
    check("Helios seed 0: the matched arrangement", k == std::vector<int>({1, 1, 0, 1, 2, 1, 1, 2}), k[2], 0); }
  // the generics (5-8): every seed a different make; vintage keeps bare surfaces, modern has none; warm makes' ghosts lean
  // red, cool makes' away from red (every pair of a make's coats, weighted by how often it occurs, at normal incidence: a
  // proxy -- dev/coatings/render_palette.py checks the makes as rendered)
  for (int preset = 5; preset <= 8; ++preset) {
    const glc::CoatFamily F = glc::presetFamily(preset);
    std::set<const glc::CoatFamily*> makes;
    for (int seed = 0; seed <= 10; ++seed) makes.insert(&glc::makeOf(F, seed));
    char nm[120]; std::snprintf(nm, sizeof nm, "preset %d (%s): eleven seeds, eleven makes", preset, glc::kCoatPresets[preset]);
    check(nm, makes.size() == 11, double(makes.size()), 11);
    int bareSeeds = 0;
    for (int seed = 1; seed <= 10; ++seed) for (const glc::Stack& st : glc::drawStacks(F, 10, seed)) bareSeeds += st.empty();
    const bool vintage = preset == 5 || preset == 6;
    std::snprintf(nm, sizeof nm, "preset %d: %s", preset, vintage ? "some seeds keep bare surfaces" : "nothing bare");
    check(nm, vintage ? bareSeeds > 0 : bareSeeds == 0, bareSeeds, 0);
    const bool warm = preset == 5 || preset == 7;
    int wrong = 0;
    for (int seed = 0; seed <= 10; ++seed) {
      const glc::CoatFamily& G = glc::makeOf(F, seed);
      double tot = 0; for (const glc::CoatKind& k : G.kinds) tot += k.share;
      double red = 0, blue = 0, bluegreen = 0;
      for (const glc::CoatKind& a : G.kinds) for (const glc::CoatKind& b : G.kinds)
        for (double l = 400; l <= 700; l += 10) {
          const double g = a.share * b.share / (tot * tot) * glc::stackR(a.stack, 1.0, 1.6, l, 0.0) * glc::stackR(b.stack, 1.0, 1.6, l, 0.0);
          if (l >= 590) red += g; else { if (l <= 480) blue += g; if (l <= 560) bluegreen += g; }
        }
      wrong += warm ? !(red > blue) : !(bluegreen > red);
    }
    std::snprintf(nm, sizeof nm, "preset %d: every make's ghosts lean %s", preset, warm ? "red" : "away from red");
    check(nm, wrong == 0, wrong, 0);
  }
  return bad;
}
