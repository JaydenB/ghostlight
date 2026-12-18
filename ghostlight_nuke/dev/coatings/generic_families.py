"""The four generic coating families: Warm Vintage, Cool Vintage, Warm Modern, Cool Modern.

Each is eleven makes: seed 0 the family's own, seeds 1-10 one different make each (so seeds differ wildly, not just by a
coating chamber's 2%). Vintage = single MgF2 coats, early two-layer (quarter-quarter MgF2/Al2O3) and three-layer
(quarter-half-quarter) coats, and uncoated surfaces; modern = broadband multicoats from the design bank (coatings/
design_bank.json), low residual reflection, saturated residual colours, nothing bare. Warm = pink, red, orange, amber,
yellow ghosts; cool = teal, cyan, azure, blue, violet.

    python3 dev/coatings/generic_families.py check            the palette of every make (every pair of its coats)
    python3 dev/coatings/generic_families.py cpp               the C++ for gl_coating.h
"""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generic_design as G  # noqa: E402

C = G.candidates()


def B(i):
    return "bank%d_%s" % (i, G.BANK[i]["family"])


# Composed from the coats as GhostLight renders them (dev/coatings/render_survey.txt: each coat alone on three lenses,
# Rec.709): multicoats' tiny residuals render well away from what the pair arithmetic predicts (the 1980s "blue" multicoat
# renders yellow), so every make here was picked by rendered hue and checked by render_palette.py.
FAMILIES = {
    "Warm Vintage": [
        ("amber", [(0.45, "single440"), (0.25, "single460"), (0.15, "single400"), (0.15, "bare")]),
        ("honey", [(0.50, "single400"), (0.30, "single420"), (0.20, "qhq400")]),
        ("rose gold", [(0.45, "single500"), (0.35, "single480"), (0.20, "single460")]),
        ("copper", [(0.50, "qhq440"), (0.30, "single480"), (0.20, "ar_green_multicoat")]),
        ("tobacco", [(0.30, "bare"), (0.40, "qhq440"), (0.30, "single440")]),
        ("straw", [(0.55, "single400"), (0.25, "bare"), (0.20, "qhq400")]),
        ("tungsten", [(0.50, "single420"), (0.30, "qhq400"), (0.20, "single460")]),
        ("brass", [(0.50, "qhq400"), (0.30, "single400"), (0.20, "bare")]),
        ("cherry", [(0.50, "qhq440"), (0.30, "single500"), (0.20, "ar_amber_2layer")]),
        ("peach", [(0.55, "single460"), (0.15, "bare"), (0.30, "single500")]),
        ("blush", [(0.45, "single520"), (0.35, "ar_amber_2layer"), (0.20, "qhq480")]),
    ],
    "Cool Vintage": [
        ("steel blue", [(0.45, "single620"), (0.25, "single680"), (0.15, "single560"), (0.15, "bare")]),
        ("periwinkle", [(0.45, "single740"), (0.35, "single720"), (0.20, "bare")]),
        ("violet", [(0.50, "single540"), (0.30, "single560"), (0.20, B(54))]),
        ("azure", [(0.40, "qhq680"), (0.40, "single740"), (0.20, "qhq520")]),
        ("ice", [(0.50, "bare"), (0.30, "single720"), (0.20, "single700")]),
        ("indigo", [(0.40, "single580"), (0.40, "qhq600"), (0.20, "single540")]),
        ("cobalt", [(0.50, "single640"), (0.30, "qhq640"), (0.20, "vcoatAl680")]),
        ("lavender blue", [(0.40, "single540"), (0.40, "single640"), (0.20, "bare")]),
        ("twilight", [(0.50, "qhq560"), (0.30, "single580"), (0.20, "ar_magenta_multicoat")]),
        ("sky", [(0.35, "qhq720"), (0.35, "qhq680"), (0.30, "single740")]),
        ("deep blue", [(0.50, "single660"), (0.50, "vcoatAl720")]),
    ],
    "Warm Modern": [
        ("gold", [(0.40, B(38)), (0.30, B(20)), (0.30, B(33))]),
        ("amber", [(0.40, B(39)), (0.30, B(26)), (0.30, B(31))]),
        ("copper red", [(0.40, B(13)), (0.30, B(34)), (0.30, B(10))]),
        ("rose", [(0.40, B(37)), (0.35, B(44)), (0.25, B(32))]),
        ("saffron", [(0.40, B(29)), (0.40, B(20)), (0.20, B(38))]),
        ("blood orange", [(0.40, B(25)), (0.30, B(30)), (0.30, B(15))]),
        ("champagne", [(0.40, B(36)), (0.30, B(35)), (0.30, B(47))]),
        ("bronze", [(0.40, B(34)), (0.30, B(31)), (0.30, B(26))]),
        ("sunrise", [(0.35, B(44)), (0.35, B(33)), (0.30, B(20))]),
        ("tangerine", [(0.50, B(30)), (0.50, B(47))]),
        ("ruby", [(0.40, B(14)), (0.30, B(40)), (0.30, B(0))]),
    ],
    "Cool Modern": [
        # seed 0: blue ghosts, pale azure /
        # blue-white discs and dots, a little mint-teal and violet
        ("blue night", [(0.38, B(17)), (0.12, B(18)), (0.18, B(52)), (0.08, B(8)), (0.24, B(42))]),
        ("teal", [(0.45, B(7)), (0.35, B(8)), (0.20, B(9))]),
        ("violet", [(0.40, B(4)), (0.30, B(50)), (0.30, B(49))]),
        ("cobalt", [(0.40, B(17)), (0.35, B(18)), (0.25, B(42))]),
        ("cyan", [(0.45, B(12)), (0.30, B(27)), (0.25, B(43))]),
        ("emerald teal", [(0.35, B(11)), (0.40, B(8)), (0.25, B(7))]),
        ("arctic", [(0.40, B(46)), (0.30, B(48)), (0.30, B(45))]),
        ("ultramarine", [(0.40, B(42)), (0.30, B(17)), (0.30, B(41))]),
        ("azure", [(0.40, B(22)), (0.30, B(45)), (0.30, B(6))]),
        ("amethyst", [(0.35, B(49)), (0.35, B(41)), (0.30, B(2))]),
        ("sapphire", [(0.40, B(6)), (0.30, B(17)), (0.30, B(22))]),
    ],
}


def make_stacks(make):
    return [(s, C[k], k) for s, k in make]


def check():
    for fam, makes in FAMILIES.items():
        want = 1 if fam.startswith("Warm") else -1
        print("\n" + fam)
        for i, (name, make) in enumerate(makes):
            rows, S = G.palette(make_stacks(make))
            off = [r for r in rows if G.temp(r[2], r[3]) != want and math.hypot(r[2], r[3]) >= 6]
            offw = sum(r[0] for r in off)
            print("  seed %2d %-14s %-12s h %5.1f C %5.1f  bright %.3f  %s %.0f%%  off %.0f%% %s" % (
                i, name, S["hue"], S["h"], S["C"], S["Y"], "warm" if want > 0 else "cool",
                100 * (S["warm"] if want > 0 else S["cool"]), 100 * offw,
                ", ".join("%s x %s %s" % (r[4], r[5], G.hue_name(r[2], r[3])) for r in off[:3])))


FILM = {"MgF2": "MgF2", "SiO2": "SiO2", "Al2O3": "Al2O3", "CeF3": "CeF3", "ZrO2": "ZrO2", "Ta2O5": "Ta2O5", "ZnS": "ZnS",
        "TiO2": "TiO2"}


def cpp_stack(st):
    if not st:
        return "{}"
    return "{" + ", ".join("{%s, %.2f}" % (FILM[m], t) for m, t in st) + "}"


def cpp():
    out = []
    for pi, (fam, makes) in enumerate(FAMILIES.items()):
        out.append("  } else if (preset == %d) {" % (5 + pi))
        out.append("    // %s (dev/coatings/generic_families.py): seed 0 %s; seeds 1-10 %s." % (
            fam, makes[0][0], ", ".join(m[0] for m in makes[1:])))
        def fam_code(var, make):
            ks = ", ".join('{%.2f, %s, "%s"}' % (s, cpp_stack(C[k]), k) for s, k in make)
            return "    %s.kinds = {%s};" % (var, ks)
        out.append(fam_code("f", makes[0][1]))
        out.append("    f.keepBare = true;")
        out.append("    f.makes.resize(10);")
        for i, (name, make) in enumerate(makes[1:]):
            out.append(fam_code("f.makes[%d]" % i, make) + "   // %d: %s" % (i + 1, name))
        out.append("    f.seedMakes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};")
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        print(cpp())
