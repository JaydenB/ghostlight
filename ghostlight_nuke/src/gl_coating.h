// Lens coatings: real thin-film stacks, baked to reflectance tables the tracer reads (coat model 3).
//
//   A coated air-glass surface carries a stack of dielectric films (MgF2, Al2O3, ZrO2 ...), listed from the air side in.
//   Its reflectance at each wavelength and angle comes from the transfer-matrix method (Macleod; the engine's tmm.h,
//   tools/coating_lab.py), unpolarised, on the lens's own glass at that wavelength. The tracer looks it up by wavelength
//   and the angle in air (n sin(theta) is the same on both sides, and a lossless stack reflects the same from either
//   side), so ghosts take the coatings' colours through every reflection and transmission.
//
//   A preset is a family of coatings, not one lens: every air-glass surface draws its stack from the family. Seed 0 is
//   the family's balanced draw (its mix spread evenly over the surfaces); seeds 1-10 are other lenses of the same make.
//   Cemented and air-air surfaces stay bare.
#pragma once
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace glc {

// ---------------------------------------------------------------------------- the tables (shared with gl_trace.inc)
constexpr int MCT = 32;                    // tables per lens (coated surfaces)
constexpr int NCL = 21;                    // wavelengths 380 .. 780 nm, 20 nm apart
constexpr int NCS = 12;                    // angles in air 0 .. 89 deg, evenly
constexpr float CL0 = 380.0f, CLD = 20.0f, CAMAX = 89.0f;

// ---------------------------------------------------------------------------- films
// Evaporated-film indices, Cauchy in micrometres (tools/coating_lab.py FILM; film values run below bulk crystal).
enum Film { MgF2 = 0, SiO2, Al2O3, CeF3, ZrO2, Ta2O5, ZnS, TiO2, NFILM };
inline double filmIndex(int f, double lamNm) {
  static const double C[NFILM][3] = {{1.3693, 0.00423, 0}, {1.4483, 0.00411, 0}, {1.6103, 0.00590, 0}, {1.6088, 0.00640, 0},
                                     {2.0384, 0.01790, 0.00050}, {2.0702, 0.02070, 0}, {2.2337, 0.03250, 0}, {2.2882, 0.03280, 0.00110}};
  const double u2 = (lamNm * 1e-3) * (lamNm * 1e-3);
  return C[f][0] + C[f][1] / u2 + C[f][2] / (u2 * u2);
}
struct CoatLayer { int film; double nm; };
typedef std::vector<CoatLayer> Stack;      // from the air side in

// Unpolarised reflectance of air (n0) -> stack -> glass (ns) at lamNm, for the invariant s = n0 sin(theta0).
inline double stackR(const Stack& st, double n0, double ns, double lamNm, double s) {
  typedef std::complex<double> C;
  auto cosIn = [&](double n) { const C c = std::sqrt(C(1.0 - (s / n) * (s / n), 0.0)); return c; };
  double R = 0;
  for (int pol = 0; pol < 2; ++pol) {                       // s, then p
    auto eta = [&](double n) { const C c = cosIn(n); return pol == 0 ? n * c : n / c; };
    C m00(1, 0), m01(0, 0), m10(0, 0), m11(1, 0);
    for (const CoatLayer& L : st) {
      const double nf = filmIndex(L.film, lamNm);
      const C cf = cosIn(nf), e = eta(nf), d = 2.0 * M_PI * L.nm / lamNm * nf * cf;
      const C cd = std::cos(d), isd = C(0, 1) * std::sin(d);
      const C a00 = m00 * cd + m01 * isd * e, a01 = m00 * isd / e + m01 * cd, a10 = m10 * cd + m11 * isd * e, a11 = m10 * isd / e + m11 * cd;
      m00 = a00; m01 = a01; m10 = a10; m11 = a11;
    }
    const C e0 = eta(n0), es = eta(ns), B = m00 + m01 * es, Cc = m10 + m11 * es, r = (e0 * B - Cc) / (e0 * B + Cc);
    R += 0.5 * std::norm(r);
  }
  return std::min(1.0, std::max(0.0, R));
}
// one table: R at NCL wavelengths x NCS angles in air, on glass whose index at a wavelength is nGlass(lamNm)
template <class NG>
inline void bakeTable(const Stack& st, const NG& nGlass, float* out) {
  for (int l = 0; l < NCL; ++l) {
    const double lam = CL0 + CLD * l, ns = nGlass(lam);
    for (int a = 0; a < NCS; ++a) out[l * NCS + a] = float(stackR(st, 1.0, ns, lam, std::sin(CAMAX * M_PI / 180.0 * a / (NCS - 1))));
  }
}

// ---------------------------------------------------------------------------- presets
// Presets 2-4 are matched to real lenses; 5-8 are generics (warm / cool, vintage / modern), each eleven different makes:
// seed 0 the family's own, seeds 1-10 a make each, so seeds differ wildly in colour and brightness, not only by the 2%.
// Vintage: single MgF2, quarter-quarter MgF2/Al2O3 and quarter-half-quarter coats, and bare surfaces; modern: broadband
// multicoats (coatings/design_bank.json), nothing bare. Composed in dev/coatings/generic_families.py from each coat's
// colour AS RENDERED (render_survey.txt; a multicoat's tiny residual renders far from what pair arithmetic predicts), and
// every make checked by rendering it on three lenses.
// A preset is a family: the coats its maker used, and how often. Each air-glass surface draws one. The coats are real stacks
// at their design thickness (coatings/vintage_ar.json, coatings/design_bank.json); the seeds' 2% (a coating chamber's
// tolerance) is what makes one lens of a make differ from another.
struct CoatKind { double share; Stack stack; const char* what; };
struct CoatFamily {
  std::vector<CoatKind> kinds;              // an empty stack: the surface is left bare
  double jitter = 0.02;                     // seeds 1-10: each coat's thickness off by this (1 sigma)
  int pattern = 0;                          // the arrangement seed 0 uses (0: the even spread; k: seed k's, which then gets 0's)
  std::vector<int> base;                    // or seed 0's kinds front to back, given (repeated past its end); the seeds shuffle them
  std::vector<CoatFamily> makes;            // other makes of the lens: seed s >= 1 is make s % (1 + makes.size()) (0 = this one)
  std::vector<int> seedMakes;               // ... or, given, seed s >= 1 is make seedMakes[s - 1] (0 = this one, k = makes[k - 1])
  bool keepBare = false;                    // seeds 1-10 keep their bare surfaces (else they take the make's main coat)
};
// the make a seed draws from
inline const CoatFamily& makeOf(const CoatFamily& F, int seed) {
  if (seed <= 0 || F.makes.empty()) return F;
  const int k = size_t(seed - 1) < F.seedMakes.size() ? F.seedMakes[size_t(seed - 1)] : seed % int(1 + F.makes.size());
  return k <= 0 || k > int(F.makes.size()) ? F : F.makes[size_t(k - 1)];
}
inline Stack singleMgF2(double designNm) { return {{MgF2, designNm / (4 * filmIndex(MgF2, designNm))}}; }   // a quarter wave there
struct CoatingSettings {
  int preset = 0;                           // 0 as the lens data says, 1 uncoated, 2 Canon FD, 3 Helios, 4 Vivitar,
                                            // 5 Warm Vintage, 6 Cool Vintage, 7 Warm Modern, 8 Cool Modern
  int seed = 0;                             // 0 .. 10
  bool custom = false; CoatFamily family;   // tests and fitting: this family instead of the preset's
};
static const char* const kCoatPresets[] = {"as in the lens data", "uncoated", "Canon FD", "Helios", "Vivitar", "Warm Vintage",
                                           "Cool Vintage", "Warm Modern", "Cool Modern", nullptr};
inline CoatFamily presetFamily(int preset) {
  CoatFamily f;
  if (preset == 2) {
    // Canon FD: gold and yellow ghosts, a little violet, no green. Three four-layer
    // multicoats whose residual reflection rises out of the blue and stays up, and a single coat reflecting blue AND red.
    // No pair may make green: a yellow coat that turns greenish at an angle, or one coat reflecting blue and green, would
    // (a yellow x blue ghost keeps only the green between them), so the yellow coat is design-bank 20 made 4% thicker
    // (gold-yellow from 0 to 40 deg) and the single coat is tuned to 570 nm (violet).
    f.kinds = {{0.25, {{MgF2, 82.24}, {ZrO2, 127.13}, {Al2O3, 31.44}, {ZrO2, 9.81}}, "gold multicoat (vintage_ar green_multicoat)"},
               {0.60, {{MgF2, 111.38}, {ZrO2, 8.32}, {Al2O3, 105.66}, {ZrO2, 8.32}}, "yellow multicoat (design bank 20, x1.04)"},
               {0.03, {{MgF2, 85.66}, {ZrO2, 129.68}, {Al2O3, 30.69}, {ZrO2, 15.39}}, "orange multicoat (vintage_ar gold_multicoat)"},
               {0.12, singleMgF2(570), "single MgF2, 570 nm (violet)"}};
  } else if (preset == 3) {
    // Helios: two makes of the Helios 44, and lenses that mix them. Seed 0 and seeds 6, 8, 10 are the first: lavender and purple, pink-magenta, orange-red rims on the
    // rings, a little neutral (the big pale disc wide open); single MgF2 coats tuned to 505 nm (pink-magenta) and 540 nm
    // (lavender), and one bare surface in eight. Seed 0 is the arrangement chosen on the Helios 44-2 (8 air-glass
    // surfaces; the bare one 3rd, where it pales the big disc at f/2). Seeds 1, 5, 7, 9 are the second make:
    // blue with periwinkle rims, single coats tuned to 620 nm. Seeds 2, 3, 4 mix the two (the
    // user: "a mix of the purple and blue"): the first make's coats and the blue one, about half each. Seeds 1-10 have no bare
    // surface (the user: their ghosts shouldn't go neutral): it takes the make's main coat.
    f.kinds = {{0.125, {}, "bare"}, {0.625, singleMgF2(505), "single MgF2, 505 nm (pink-magenta)"}, {0.25, singleMgF2(540), "single MgF2, 540 nm (lavender)"}};
    f.base = {1, 1, 0, 1, 2, 1, 1, 2};
    CoatFamily blue;
    blue.kinds = {{0.15, {}, "bare"}, {0.85, singleMgF2(620), "single MgF2, 620 nm (blue)"}};
    CoatFamily mixed;
    mixed.kinds = {{0.35, singleMgF2(505), "single MgF2, 505 nm (pink-magenta)"}, {0.20, singleMgF2(540), "single MgF2, 540 nm (lavender)"},
                   {0.45, singleMgF2(620), "single MgF2, 620 nm (blue)"}};
    f.makes = {blue, mixed};
    f.seedMakes = {1, 2, 2, 2, 1, 0, 1, 0, 1, 0};          // seeds 1..10
  } else if (preset == 4) {
    // Vivitar: amber-brown hexagons, small violet and pink ghosts. An orange multicoat, a yellow
    // one (an orange x yellow ghost is amber; more yellow, or a thinner yellow coat, turns olive at a wide-angle's steep angles) and a violet
    // single coat. On a wide-angle these multicoats are touchy: the light meets them steeply.
    f.kinds = {{0.50, {{MgF2, 85.66}, {ZrO2, 129.68}, {Al2O3, 30.69}, {ZrO2, 15.39}}, "orange multicoat (vintage_ar gold_multicoat)"},
               {0.30, {{MgF2, 113.53}, {ZrO2, 8.48}, {Al2O3, 107.70}, {ZrO2, 8.48}}, "yellow multicoat (design bank 20, x1.06: warmer at steep angles)"},
               {0.20, singleMgF2(570), "single MgF2, 570 nm (violet)"}};
  } else if (preset == 5) {
    // Warm Vintage (dev/coatings/generic_families.py): seed 0 amber; seeds 1-10 honey, rose gold, copper, tobacco, straw, tungsten, brass, cherry, peach, blush.
    f.kinds = {{0.45, {{MgF2, 79.07}}, "single440"}, {0.25, {{MgF2, 82.78}}, "single460"}, {0.15, {{MgF2, 71.65}}, "single400"}, {0.15, {}, "bare"}};
    f.keepBare = true;
    f.makes.resize(10);
    f.makes[0].kinds = {{0.50, {{MgF2, 71.65}}, "single400"}, {0.30, {{MgF2, 75.36}}, "single420"}, {0.20, {{MgF2, 71.65}, {ZrO2, 92.17}, {Al2O3, 60.71}}, "qhq400"}};   // 1: honey
    f.makes[1].kinds = {{0.45, {{MgF2, 90.17}}, "single500"}, {0.35, {{MgF2, 86.48}}, "single480"}, {0.20, {{MgF2, 82.78}}, "single460"}};   // 2: rose gold
    f.makes[2].kinds = {{0.50, {{MgF2, 79.07}, {ZrO2, 102.60}, {Al2O3, 67.04}}, "qhq440"}, {0.30, {{MgF2, 86.48}}, "single480"}, {0.20, {{MgF2, 82.24}, {ZrO2, 127.13}, {Al2O3, 31.44}, {ZrO2, 9.81}}, "ar_green_multicoat"}};   // 3: copper
    f.makes[3].kinds = {{0.30, {}, "bare"}, {0.40, {{MgF2, 79.07}, {ZrO2, 102.60}, {Al2O3, 67.04}}, "qhq440"}, {0.30, {{MgF2, 79.07}}, "single440"}};   // 4: tobacco
    f.makes[4].kinds = {{0.55, {{MgF2, 71.65}}, "single400"}, {0.25, {}, "bare"}, {0.20, {{MgF2, 71.65}, {ZrO2, 92.17}, {Al2O3, 60.71}}, "qhq400"}};   // 5: straw
    f.makes[5].kinds = {{0.50, {{MgF2, 75.36}}, "single420"}, {0.30, {{MgF2, 71.65}, {ZrO2, 92.17}, {Al2O3, 60.71}}, "qhq400"}, {0.20, {{MgF2, 82.78}}, "single460"}};   // 6: tungsten
    f.makes[6].kinds = {{0.50, {{MgF2, 71.65}, {ZrO2, 92.17}, {Al2O3, 60.71}}, "qhq400"}, {0.30, {{MgF2, 71.65}}, "single400"}, {0.20, {}, "bare"}};   // 7: brass
    f.makes[7].kinds = {{0.50, {{MgF2, 79.07}, {ZrO2, 102.60}, {Al2O3, 67.04}}, "qhq440"}, {0.30, {{MgF2, 90.17}}, "single500"}, {0.20, {{MgF2, 87.16}, {Al2O3, 184.34}}, "ar_amber_2layer"}};   // 8: cherry
    f.makes[8].kinds = {{0.55, {{MgF2, 82.78}}, "single460"}, {0.15, {}, "bare"}, {0.30, {{MgF2, 90.17}}, "single500"}};   // 9: peach
    f.makes[9].kinds = {{0.45, {{MgF2, 93.87}}, "single520"}, {0.35, {{MgF2, 87.16}, {Al2O3, 184.34}}, "ar_amber_2layer"}, {0.20, {{MgF2, 86.48}, {ZrO2, 112.91}, {Al2O3, 73.35}}, "qhq480"}};   // 10: blush
    f.seedMakes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  } else if (preset == 6) {
    // Cool Vintage (dev/coatings/generic_families.py): seed 0 steel blue; seeds 1-10 periwinkle, violet, azure, ice, indigo, cobalt, lavender blue, twilight, sky, deep blue.
    f.kinds = {{0.45, {{MgF2, 112.29}}, "single620"}, {0.25, {{MgF2, 123.33}}, "single680"}, {0.15, {{MgF2, 101.24}}, "single560"}, {0.15, {}, "bare"}};
    f.keepBare = true;
    f.makes.resize(10);
    f.makes[0].kinds = {{0.45, {{MgF2, 134.35}}, "single740"}, {0.35, {{MgF2, 130.68}}, "single720"}, {0.20, {}, "bare"}};   // 1: periwinkle
    f.makes[1].kinds = {{0.50, {{MgF2, 97.56}}, "single540"}, {0.30, {{MgF2, 101.24}}, "single560"}, {0.20, {{MgF2, 99.40}}, "bank54_single"}};   // 2: violet
    f.makes[2].kinds = {{0.40, {{MgF2, 123.33}, {ZrO2, 163.50}, {Al2O3, 104.74}}, "qhq680"}, {0.40, {{MgF2, 134.35}}, "single740"}, {0.20, {{MgF2, 93.87}, {ZrO2, 123.14}, {Al2O3, 79.65}}, "qhq520"}};   // 3: azure
    f.makes[3].kinds = {{0.50, {}, "bare"}, {0.30, {{MgF2, 130.68}}, "single720"}, {0.20, {{MgF2, 127.00}}, "single700"}};   // 4: ice
    f.makes[4].kinds = {{0.40, {{MgF2, 104.93}}, "single580"}, {0.40, {{MgF2, 108.61}, {ZrO2, 143.40}, {Al2O3, 92.21}}, "qhq600"}, {0.20, {{MgF2, 97.56}}, "single540"}};   // 5: indigo
    f.makes[5].kinds = {{0.50, {{MgF2, 115.97}}, "single640"}, {0.30, {{MgF2, 115.97}, {ZrO2, 153.47}, {Al2O3, 98.48}}, "qhq640"}, {0.20, {{MgF2, 123.33}, {Al2O3, 104.74}}, "vcoatAl680"}};   // 6: cobalt
    f.makes[6].kinds = {{0.40, {{MgF2, 97.56}}, "single540"}, {0.40, {{MgF2, 115.97}}, "single640"}, {0.20, {}, "bare"}};   // 7: lavender blue
    f.makes[7].kinds = {{0.50, {{MgF2, 101.24}, {ZrO2, 133.30}, {Al2O3, 85.94}}, "qhq560"}, {0.30, {{MgF2, 104.93}}, "single580"}, {0.20, {{MgF2, 94.63}, {ZrO2, 129.50}, {Al2O3, 21.74}, {ZrO2, 19.45}, {Al2O3, 50.37}}, "ar_magenta_multicoat"}};   // 8: twilight
    f.makes[8].kinds = {{0.35, {{MgF2, 130.68}, {ZrO2, 173.51}, {Al2O3, 111.00}}, "qhq720"}, {0.35, {{MgF2, 123.33}, {ZrO2, 163.50}, {Al2O3, 104.74}}, "qhq680"}, {0.30, {{MgF2, 134.35}}, "single740"}};   // 9: sky
    f.makes[9].kinds = {{0.50, {{MgF2, 119.65}}, "single660"}, {0.50, {{MgF2, 130.68}, {Al2O3, 111.00}}, "vcoatAl720"}};   // 10: deep blue
    f.seedMakes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  } else if (preset == 7) {
    // Warm Modern (dev/coatings/generic_families.py): seed 0 gold; seeds 1-10 amber, copper red, rose, saffron, blood orange, champagne, bronze, sunrise, tangerine, ruby.
    f.kinds = {{0.40, {{MgF2, 98.96}, {ZrO2, 10.88}, {Al2O3, 112.07}}, "bank38_qhq"}, {0.30, {{MgF2, 107.13}, {ZrO2, 8.00}, {Al2O3, 101.64}, {ZrO2, 8.00}}, "bank20_broadband4"}, {0.30, {{MgF2, 99.64}, {Ta2O5, 9.37}, {CeF3, 125.32}}, "bank33_qhq_ta"}};
    f.keepBare = true;
    f.makes.resize(10);
    f.makes[0].kinds = {{0.40, {{MgF2, 99.33}, {Ta2O5, 10.21}, {CeF3, 112.80}}, "bank39_qhq_ta"}, {0.30, {{MgF2, 84.43}, {ZrO2, 127.44}, {Al2O3, 29.70}, {ZrO2, 14.35}}, "bank26_broadband4"}, {0.30, {{MgF2, 86.21}, {ZrO2, 128.01}, {Al2O3, 30.94}, {ZrO2, 15.93}}, "bank31_broadband4"}};   // 1: amber
    f.makes[1].kinds = {{0.40, {{MgF2, 104.72}, {ZrO2, 8.00}, {Al2O3, 129.68}}, "bank13_qhq"}, {0.30, {{MgF2, 87.65}, {ZrO2, 127.53}, {Al2O3, 33.09}, {ZrO2, 16.86}}, "bank34_broadband4"}, {0.30, {{MgF2, 81.79}, {ZrO2, 125.11}, {Al2O3, 28.77}, {ZrO2, 8.83}}, "bank10_broadband4"}};   // 2: copper red
    f.makes[2].kinds = {{0.40, {{MgF2, 87.18}, {Ta2O5, 120.96}, {SiO2, 162.60}, {Ta2O5, 115.50}, {Al2O3, 83.15}}, "bank37_broadband5_ta"}, {0.35, {{MgF2, 92.89}, {ZrO2, 122.20}, {Al2O3, 30.56}, {ZrO2, 17.20}, {Al2O3, 181.48}}, "bank44_premium"}, {0.25, {{MgF2, 88.10}, {ZrO2, 122.70}, {Al2O3, 28.47}, {ZrO2, 19.60}, {Al2O3, 201.95}}, "bank32_broadband5"}};   // 3: rose
    f.makes[3].kinds = {{0.40, {{MgF2, 96.87}, {Ta2O5, 108.35}, {CeF3, 86.02}}, "bank29_qhq_ta"}, {0.40, {{MgF2, 107.13}, {ZrO2, 8.00}, {Al2O3, 101.64}, {ZrO2, 8.00}}, "bank20_broadband4"}, {0.20, {{MgF2, 98.96}, {ZrO2, 10.88}, {Al2O3, 112.07}}, "bank38_qhq"}};   // 4: saffron
    f.makes[4].kinds = {{0.40, {{SiO2, 103.70}, {ZnS, 8.00}, {Al2O3, 122.13}}, "bank25_qhq_zns"}, {0.30, {{SiO2, 103.06}, {ZnS, 8.84}, {Al2O3, 118.50}}, "bank30_qhq_zns"}, {0.30, {{MgF2, 81.81}, {ZrO2, 125.70}, {Al2O3, 28.69}, {ZrO2, 10.56}}, "bank15_broadband4"}};   // 5: blood orange
    f.makes[5].kinds = {{0.40, {{MgF2, 92.61}, {ZrO2, 116.50}, {Al2O3, 154.96}, {ZrO2, 105.04}, {Al2O3, 57.59}}, "bank36_broadband5"}, {0.30, {{MgF2, 99.21}, {TiO2, 12.48}, {Al2O3, 71.88}, {TiO2, 8.00}}, "bank35_broadband4_ti"}, {0.30, {{MgF2, 90.35}, {ZrO2, 116.21}, {Al2O3, 154.65}, {ZrO2, 108.85}, {Al2O3, 68.78}}, "bank47_premium"}};   // 6: champagne
    f.makes[6].kinds = {{0.40, {{MgF2, 87.65}, {ZrO2, 127.53}, {Al2O3, 33.09}, {ZrO2, 16.86}}, "bank34_broadband4"}, {0.30, {{MgF2, 86.21}, {ZrO2, 128.01}, {Al2O3, 30.94}, {ZrO2, 15.93}}, "bank31_broadband4"}, {0.30, {{MgF2, 84.43}, {ZrO2, 127.44}, {Al2O3, 29.70}, {ZrO2, 14.35}}, "bank26_broadband4"}};   // 7: bronze
    f.makes[7].kinds = {{0.35, {{MgF2, 92.89}, {ZrO2, 122.20}, {Al2O3, 30.56}, {ZrO2, 17.20}, {Al2O3, 181.48}}, "bank44_premium"}, {0.35, {{MgF2, 99.64}, {Ta2O5, 9.37}, {CeF3, 125.32}}, "bank33_qhq_ta"}, {0.30, {{MgF2, 107.13}, {ZrO2, 8.00}, {Al2O3, 101.64}, {ZrO2, 8.00}}, "bank20_broadband4"}};   // 8: sunrise
    f.makes[8].kinds = {{0.50, {{SiO2, 103.06}, {ZnS, 8.84}, {Al2O3, 118.50}}, "bank30_qhq_zns"}, {0.50, {{MgF2, 90.35}, {ZrO2, 116.21}, {Al2O3, 154.65}, {ZrO2, 108.85}, {Al2O3, 68.78}}, "bank47_premium"}};   // 9: tangerine
    f.makes[9].kinds = {{0.40, {{MgF2, 105.27}, {Ta2O5, 8.00}, {CeF3, 128.75}}, "bank14_qhq_ta"}, {0.30, {{MgF2, 88.22}, {ZrO2, 122.55}, {Al2O3, 30.87}, {ZrO2, 13.86}, {Al2O3, 37.65}}, "bank40_broadband5"}, {0.30, {{MgF2, 111.95}, {ZrO2, 8.00}, {Al2O3, 114.92}}, "bank0_qhq"}};   // 10: ruby
    f.seedMakes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  } else if (preset == 8) {
    // Cool Modern (dev/coatings/generic_families.py): seed 0 blue night; seeds 1-10 teal, violet, cobalt, cyan, emerald teal, arctic, ultramarine, azure, amethyst, sapphire.
    f.kinds = {{0.38, {{MgF2, 104.29}, {ZrO2, 11.64}, {Al2O3, 65.31}, {ZrO2, 13.48}, {Al2O3, 76.16}}, "bank17_broadband5"}, {0.12, {{MgF2, 109.00}, {Ta2O5, 17.29}, {SiO2, 45.45}, {Ta2O5, 17.02}, {Al2O3, 80.91}}, "bank18_broadband5_ta"}, {0.18, {{MgF2, 90.17}, {Al2O3, 76.50}}, "bank52_two_layer"}, {0.08, {{MgF2, 99.99}, {ZrO2, 112.10}, {Al2O3, 157.79}, {ZrO2, 110.31}, {Al2O3, 72.21}}, "bank8_broadband5"}, {0.24, {{MgF2, 87.30}, {ZrO2, 118.22}, {Al2O3, 144.85}, {ZrO2, 126.67}, {Al2O3, 79.05}}, "bank42_premium"}};
    f.keepBare = true;
    f.makes.resize(10);
    f.makes[0].kinds = {{0.45, {{MgF2, 102.80}, {TiO2, 9.26}, {Al2O3, 78.84}, {TiO2, 9.27}}, "bank7_broadband4_ti"}, {0.35, {{MgF2, 99.99}, {ZrO2, 112.10}, {Al2O3, 157.79}, {ZrO2, 110.31}, {Al2O3, 72.21}}, "bank8_broadband5"}, {0.20, {{MgF2, 118.59}, {Ta2O5, 21.48}, {SiO2, 41.56}, {Ta2O5, 21.56}, {Al2O3, 110.06}}, "bank9_broadband5_ta"}};   // 1: teal
    f.makes[1].kinds = {{0.40, {{MgF2, 95.09}, {ZrO2, 118.09}, {Al2O3, 28.78}, {ZrO2, 17.65}, {Al2O3, 195.85}}, "bank4_broadband5"}, {0.30, {{MgF2, 93.48}, {ZrO2, 120.68}, {Al2O3, 26.05}, {ZrO2, 18.62}, {Al2O3, 51.17}}, "bank50_broadband5"}, {0.30, {{MgF2, 92.69}, {ZrO2, 125.50}, {Al2O3, 23.87}, {ZrO2, 17.93}, {Al2O3, 40.24}}, "bank49_broadband5"}};   // 2: violet
    f.makes[2].kinds = {{0.40, {{MgF2, 104.29}, {ZrO2, 11.64}, {Al2O3, 65.31}, {ZrO2, 13.48}, {Al2O3, 76.16}}, "bank17_broadband5"}, {0.35, {{MgF2, 109.00}, {Ta2O5, 17.29}, {SiO2, 45.45}, {Ta2O5, 17.02}, {Al2O3, 80.91}}, "bank18_broadband5_ta"}, {0.25, {{MgF2, 87.30}, {ZrO2, 118.22}, {Al2O3, 144.85}, {ZrO2, 126.67}, {Al2O3, 79.05}}, "bank42_premium"}};   // 3: cobalt
    f.makes[3].kinds = {{0.45, {{MgF2, 109.52}, {Ta2O5, 30.98}, {SiO2, 22.13}, {Ta2O5, 39.78}, {Al2O3, 77.29}}, "bank12_broadband5_ta"}, {0.30, {{MgF2, 107.24}, {ZrO2, 12.62}, {Al2O3, 71.86}, {ZrO2, 13.93}, {Al2O3, 88.38}}, "bank27_broadband5"}, {0.25, {{MgF2, 115.14}, {TiO2, 16.26}, {SiO2, 44.19}, {TiO2, 16.01}, {Al2O3, 101.11}}, "bank43_premium_ti"}};   // 4: cyan
    f.makes[4].kinds = {{0.35, {{MgF2, 99.13}, {ZrO2, 111.43}, {Al2O3, 160.68}, {ZrO2, 108.48}, {Al2O3, 73.07}}, "bank11_broadband5"}, {0.40, {{MgF2, 99.99}, {ZrO2, 112.10}, {Al2O3, 157.79}, {ZrO2, 110.31}, {Al2O3, 72.21}}, "bank8_broadband5"}, {0.25, {{MgF2, 102.80}, {TiO2, 9.26}, {Al2O3, 78.84}, {TiO2, 9.27}}, "bank7_broadband4_ti"}};   // 5: emerald teal
    f.makes[5].kinds = {{0.40, {{MgF2, 110.79}, {TiO2, 14.56}, {SiO2, 50.93}, {TiO2, 12.35}, {Al2O3, 99.81}}, "bank46_premium_ti"}, {0.30, {{MgF2, 100.99}, {ZrO2, 23.97}, {Al2O3, 49.22}, {ZrO2, 19.87}, {Al2O3, 100.62}}, "bank48_premium"}, {0.30, {{MgF2, 106.21}, {ZrO2, 18.59}, {Al2O3, 57.38}, {ZrO2, 19.63}, {Al2O3, 86.25}}, "bank45_premium"}};   // 6: arctic
    f.makes[6].kinds = {{0.40, {{MgF2, 87.30}, {ZrO2, 118.22}, {Al2O3, 144.85}, {ZrO2, 126.67}, {Al2O3, 79.05}}, "bank42_premium"}, {0.30, {{MgF2, 104.29}, {ZrO2, 11.64}, {Al2O3, 65.31}, {ZrO2, 13.48}, {Al2O3, 76.16}}, "bank17_broadband5"}, {0.30, {{MgF2, 91.64}, {Ta2O5, 123.04}, {SiO2, 28.90}, {Ta2O5, 19.74}, {Al2O3, 235.00}}, "bank41_broadband5_ta"}};   // 7: ultramarine
    f.makes[7].kinds = {{0.40, {{MgF2, 106.84}, {ZrO2, 12.60}, {Al2O3, 67.90}, {ZrO2, 14.75}, {Al2O3, 82.33}}, "bank22_broadband5"}, {0.30, {{MgF2, 106.21}, {ZrO2, 18.59}, {Al2O3, 57.38}, {ZrO2, 19.63}, {Al2O3, 86.25}}, "bank45_premium"}, {0.30, {{MgF2, 98.38}, {ZrO2, 123.34}, {Al2O3, 36.41}, {ZrO2, 18.17}}, "bank6_broadband4"}};   // 8: azure
    f.makes[8].kinds = {{0.35, {{MgF2, 92.69}, {ZrO2, 125.50}, {Al2O3, 23.87}, {ZrO2, 17.93}, {Al2O3, 40.24}}, "bank49_broadband5"}, {0.35, {{MgF2, 91.64}, {Ta2O5, 123.04}, {SiO2, 28.90}, {Ta2O5, 19.74}, {Al2O3, 235.00}}, "bank41_broadband5_ta"}, {0.30, {{MgF2, 96.91}, {ZrO2, 124.51}, {Al2O3, 33.59}, {ZrO2, 17.16}}, "bank2_broadband4"}};   // 9: amethyst
    f.makes[9].kinds = {{0.40, {{MgF2, 98.38}, {ZrO2, 123.34}, {Al2O3, 36.41}, {ZrO2, 18.17}}, "bank6_broadband4"}, {0.30, {{MgF2, 104.29}, {ZrO2, 11.64}, {Al2O3, 65.31}, {ZrO2, 13.48}, {Al2O3, 76.16}}, "bank17_broadband5"}, {0.30, {{MgF2, 106.84}, {ZrO2, 12.60}, {Al2O3, 67.90}, {ZrO2, 14.75}, {Al2O3, 82.33}}, "bank22_broadband5"}};   // 10: sapphire
    f.seedMakes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  } else f.kinds = {{1.0, singleMgF2(550), "single MgF2, 550 nm"}};
  return f;
}

namespace coat_detail {
inline double hash01(uint32_t a, uint32_t b) {
  uint32_t x = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
  x ^= x >> 15; x *= 0x2C1B3C6Du; x ^= x >> 12; x *= 0x297A2D39u; x ^= x >> 15;
  return (x + 0.5) / 4294967296.0;
}
inline double normInv(double p) {                           // Acklam's rational approximation
  p = std::min(1 - 1e-9, std::max(1e-9, p));
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549671010322302e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
  if (p < 0.02425) { const double q = std::sqrt(-2 * std::log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  if (p > 1 - 0.02425) { const double q = std::sqrt(-2 * std::log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  const double q = p - 0.5, r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}
}  // namespace coat_detail

// The coats of a lens with m air-glass surfaces, front to back (indices into F.kinds). Seed 0 spreads the family's mix evenly
// over them (a low-discrepancy draw); every other seed deals the same coats to other surfaces (the same mix, so the same make).
inline std::vector<int> drawKinds(const CoatFamily& F, int m, int seed) {
  using namespace coat_detail;
  seed = seed == 0 ? F.pattern : seed == F.pattern ? 0 : seed;      // a family's own seed 0
  double tot = 0;
  for (const CoatKind& k : F.kinds) tot += std::max(0.0, k.share);
  std::vector<int> kind(m, 0);
  if (!F.base.empty())
    for (int i = 0; i < m; ++i) kind[i] = std::max(0, std::min(int(F.kinds.size()) - 1, F.base[size_t(i) % F.base.size()]));
  else for (int i = 0; i < m && !F.kinds.empty(); ++i) {
    const double u = std::fmod(0.5 + i * 0.6180339887498949, 1.0);
    double acc = 0; kind[i] = int(F.kinds.size()) - 1;
    for (size_t k = 0; k < F.kinds.size(); ++k) { acc += std::max(0.0, F.kinds[k].share) / std::max(1e-12, tot); if (u < acc) { kind[i] = int(k); break; } }
  }
  if (seed > 0)
    for (int i = m - 1; i > 0; --i) std::swap(kind[i], kind[std::min(i, int(hash01(uint32_t(seed) * 131u + 7u, uint32_t(i)) * (i + 1)))]);
  return kind;
}
// ... and their stacks, each with its own thickness error (seeds 1-10)
inline std::vector<Stack> drawStacks(const CoatFamily& F0, int m, int seed) {
  using namespace coat_detail;
  const CoatFamily& F = makeOf(F0, seed);
  std::vector<Stack> out;
  if (F.kinds.empty()) return std::vector<Stack>(m);
  const std::vector<int> kind = drawKinds(F, m, seed);
  // a bare surface is seed 0's alone (the matched lens's touch of neutral); the other seeds coat it with the make's main coat,
  // so none of their ghosts goes neutral
  int main = -1;
  for (size_t k = 0; k < F.kinds.size(); ++k) if (!F.kinds[k].stack.empty() && (main < 0 || F.kinds[k].share > F.kinds[size_t(main)].share)) main = int(k);
  for (int i = 0; i < m; ++i) {
    const double err = seed <= 0 ? 1.0 : std::max(0.8, std::min(1.2, 1.0 + F.jitter * normInv(hash01(uint32_t(seed) * 131u + 8u, uint32_t(i)))));
    Stack st = F.kinds[kind[i]].stack;
    if (seed > 0 && st.empty() && main >= 0 && !F0.keepBare) st = F.kinds[size_t(main)].stack;
    for (CoatLayer& L : st) L.nm *= err;
    out.push_back(st);
  }
  return out;
}

// Fill a tracer's coatings from the settings. glassN(surface, lamNm): the index of the medium AFTER a surface (1 = air).
// Returns the number of coated surfaces.
template <class K, class GN>
int applyCoatings(K& k, int nS, int stopIdx, const CoatingSettings& C, const GN& glassN) {
  if (C.preset == 0 && !C.custom) return 0;                  // as the lens data says
  const CoatFamily F = C.custom ? C.family : presetFamily(C.preset);
  std::vector<int> coated;                                  // the air-glass surfaces (the stop, cemented faces: bare)
  for (int s = 0; s < nS; ++s) {
    const bool airBefore = s == 0 || glassN(s - 1, 550.0) < 1.0001, airAfter = glassN(s, 550.0) < 1.0001;
    k.sCoat[s] = 0; k.sLayers[s] = 0;
    if (C.preset != 1 && s != stopIdx && airBefore != airAfter && int(coated.size()) < MCT) coated.push_back(s);
  }
  const std::vector<Stack> st = drawStacks(F, int(coated.size()), C.seed);
  int n = 0;
  for (int s : coated) {
    const bool airBefore = s == 0 || glassN(s - 1, 550.0) < 1.0001;
    const int g = airBefore ? s : s - 1;                    // the glass the coat sits on
    bakeTable(st[n], [&](double lam) { return glassN(g, lam); }, &k.coatR[size_t(n) * NCL * NCS]);
    k.sCoat[s] = 3; k.sLayers[s] = n;
    ++n;
  }
  return n;
}

}  // namespace glc
