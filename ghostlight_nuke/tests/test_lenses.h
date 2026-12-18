// The lenses the tests use, found by their names in the lens menu, so the same tests run on the development build's full
// menu and on the published copy's shorter one (its menu: dev/make_published_menu.py). A lens the build's menu doesn't
// have is -1, and the check that needs it says "skipped". (Include after gl_core.h.)
#pragma once
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
namespace tl {
inline int find(std::initializer_list<const char*> names) {     // the first of the names the menu has (one lens, each menu's name)
  for (const char* n : names)
    for (int i = 0; i < glc::kPresetCount; ++i) if (std::string(glc::kLensMenu[i]) == n) return i;
  return -1;
}
inline int must(std::initializer_list<const char*> names) {
  const int i = find(names);
  if (i < 0) { std::printf("FAIL: '%s' is not in the lens menu\n", *names.begin()); std::exit(1); }
  return i;
}
inline bool skip(int lens, const char* what) {                   // true, and says so, if the lens isn't in this build's menu
  if (lens >= 0) return false;
  std::printf("  skipped: %s (that lens isn't in this build's lens menu)\n", what);
  return true;
}
// in every build's menu
inline int helios() { return must({"Helios 44-2 58mm f/2"}); }
inline int mirFit() { return must({"Mir-1B 37mm f/2.8"}); }
inline int takumarFit() { return must({"Super-Takumar 50mm f/1.4"}); }
inline int canon095() { return must({"Canon 50mm f/0.95 Dream (JP S39-10178)"}); }
// in the development build's menu only
inline int mir() { return find({"Mir-1B 37mm f/2.8 (Flektogon patent, scaled)"}); }
inline int takumar() { return find({"Super-Takumar 50mm f/1.4 (US3451745)"}); }
inline int nikkor50() { return find({"Nikkor 50mm f/1.2 AI-S (US4621909)"}); }
inline int nikkor24() { return find({"Nikkor-N 24mm f/2.8 (US3622227)"}); }
inline int vivitar28() { return find({"Vivitar 28mm f/2.5"}); }
inline int vivitarZoom28() { return find({"Vivitar Series 1 28-90 @ 28.6mm (US4256381)"}); }
inline int sirui35() { return find({"Sirui 35mm f/1.8 1.33x anamorphic (US10831002)"}); }
inline int sirui50() { return find({"Sirui 50mm f/1.8 1.33x anamorphic (US10838171)"}); }
inline int panavisionC() { return find({"Panavision C-series (Wallin US2890622)"}); }
inline int cooke40() { return find({"Cooke 2x anamorphic zoom 40-125 (US9239449) @ 40mm"}); }
inline int zeiss50() { return find({"Zeiss 50mm f/1.9 2x anamorphic (US8858099)"}); }
}  // namespace tl
