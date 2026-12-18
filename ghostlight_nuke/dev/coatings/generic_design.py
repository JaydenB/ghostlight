"""Generic coating families (warm / cool, vintage / modern): the coats and what their ghosts look like.

A ghost off surfaces a and b has the spectrum R_a(l) R_b(l) (a neutral light). A make is a mix of coats; its palette is
every pair of its coats, weighted by how often the pair occurs (share_a * share_b), at 0, 20 and 35 degrees in air, on a
mid-index glass. Colours are CIELAB (D65): hue angle and chroma, and brightness against bare x bare.

    GL_WORK=<scratch> python3 dev/coatings/generic_design.py           (prints every candidate coat's self-ghost, then the makes)
"""
import json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import coating_lab as CL  # noqa: E402

LAM = np.arange(380.0, 781.0, 5.0)
GLASS_N = 1.62
GLASSES = (1.52, 1.62, 1.72, 1.82, 1.92)    # a ghost's two surfaces sit on any of these (modern lenses run to 1.9)
ANGLES = (0.0, 20.0, 35.0)


def films_nm_single(design_nm):
    n = CL.FILM["MgF2"][0](np.array([design_nm]))[0]
    return [("MgF2", design_nm / (4 * n))]


BANK = json.load(open(ROOT / "coatings" / "design_bank.json"))
VINT = {e["key"]: [(l["material"], l["thickness_nm"]) for l in e["payload"]["layers"]]
        for e in json.load(open(ROOT / "coatings" / "vintage_ar.json"))["coatings"]}


def bank(i):
    e = BANK[i]
    return list(zip(e["materials"], e["thicknesses"]))


_RC = {}


def R(stack, angle, n=None):
    n = GLASS_N if n is None else n
    key = (tuple((m, round(d, 3)) for m, d in stack), angle, n)
    if key not in _RC:
        _RC[key] = CL.tmm_reflectance(stack, 1.0, n, LAM, angle)
    return _RC[key]


# CIE 1931 2-degree, D65 white, Lab
_xyz = None


def xyz_of(spd):
    global _xyz
    if _xyz is None:
        _xyz = CL.cie_xyz_bar(LAM)
    xb, yb, zb = _xyz
    return np.array([np.trapezoid(spd * xb, LAM), np.trapezoid(spd * yb, LAM), np.trapezoid(spd * zb, LAM)])


WHITE = None


def lab(spd):
    """Lab of a reflected spectrum under an equal-energy light, white = the equal-energy light itself"""
    global WHITE
    if WHITE is None:
        WHITE = xyz_of(np.ones_like(LAM))
    X, Y, Z = xyz_of(spd) / WHITE
    f = lambda t: np.cbrt(t) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29
    # chromaticity on the light's own scale: normalise Y to 1 so a dim ghost's colour reads like a bright one's
    s = 1.0 / max(Y, 1e-12)
    fx, fy, fz = f(X * s), f(Y * s), f(Z * s)
    L = 116 * fy - 16; a = 500 * (fx - fy); b = 200 * (fy - fz)
    return Y, a, b


def ghost(sa, sb, glasses=GLASSES):
    """the mean spectrum over angles and over the two surfaces' glasses: brightness (Y, against bare x bare on n 1.62)
    and Lab (a, b) of that mean ghost"""
    lab(np.ones_like(LAM))
    bare = np.mean([xyz_of(R([], t) * R([], t))[1] for t in ANGLES]) / WHITE[1]
    spd = np.zeros_like(LAM)
    for t in ANGLES:
        for na in glasses:
            for nb in glasses:
                spd += R(sa, t, na) * R(sb, t, nb)
    spd /= len(ANGLES) * len(glasses) ** 2
    Y, a, b = lab(spd)
    return Y / bare, a, b


# CIELAB hue angles of the sRGB primaries: red 40, yellow 103, green 136, cyan 196, blue 306, magenta 328
BANDS = [(0, 15, "pink-red"), (15, 50, "red"), (50, 72, "orange"), (72, 92, "amber/gold"), (92, 112, "yellow"),
         (112, 150, "green"), (150, 185, "teal"), (185, 230, "cyan"), (230, 285, "azure"), (285, 312, "blue"),
         (312, 335, "violet"), (335, 360, "magenta/pink")]


def hue_name(a, b):
    if math.hypot(a, b) < 6:
        return "neutral"
    h = math.degrees(math.atan2(b, a)) % 360
    return next(n for lo, hi, n in BANDS if lo <= h < hi)


def temp(a, b):
    """+1 warm (pink, red, orange, amber, yellow), -1 cool (teal, cyan, azure, blue, violet), 0 green / neutral"""
    if math.hypot(a, b) < 6:
        return 0
    h = math.degrees(math.atan2(b, a)) % 360
    if h >= 340 or h < 112:
        return 1
    if 150 <= h < 335:
        return -1
    return 0


def palette(make):
    """make: [(share, stack, label)] -> (pairs [(w, Y, a, b, la, lb)], summary)"""
    tot = sum(s for s, _, _ in make)
    rows = []
    for i, (sa, A, la) in enumerate(make):
        for j, (sb, B, lb) in enumerate(make):
            if j < i:
                continue
            w = sa * sb / tot ** 2 * (1 if i == j else 2)
            Y, a, b = ghost(A, B)
            rows.append((w, Y, a, b, la, lb))
    W = sum(r[0] for r in rows)
    warm = sum(r[0] for r in rows if temp(r[2], r[3]) > 0) / W
    cool = sum(r[0] for r in rows if temp(r[2], r[3]) < 0) / W
    green = sum(r[0] for r in rows if temp(r[2], r[3]) == 0 and math.hypot(r[2], r[3]) >= 6) / W
    Ym = sum(r[0] * r[1] for r in rows) / W
    am = sum(r[0] * r[2] for r in rows) / W; bm = sum(r[0] * r[3] for r in rows) / W
    return rows, {"warm": warm, "cool": cool, "green": green, "Y": Ym, "a": am, "b": bm, "hue": hue_name(am, bm),
                  "C": math.hypot(am, bm), "h": math.degrees(math.atan2(bm, am)) % 360}


def qw(mat, design_nm, waves=1.0):
    n = CL.FILM[mat][0](np.array([design_nm]))[0]
    return (mat, waves * design_nm / (4 * n))


def candidates():
    c = {"bare": []}
    for nm in range(400, 741, 20):
        c["single%d" % nm] = films_nm_single(nm)
    for nm in range(400, 741, 40):
        c["vcoatAl%d" % nm] = [qw("MgF2", nm), qw("Al2O3", nm)]                  # quarter-quarter (1960s two-layer)
        c["vcoatZr%d" % nm] = [qw("MgF2", nm), qw("ZrO2", nm, 0.5)]               # MgF2 over a thin high-index film
        c["qhq%d" % nm] = [qw("MgF2", nm), qw("ZrO2", nm, 2.0), qw("Al2O3", nm)]  # quarter-half-quarter (1970s)
    for k, v in VINT.items():
        c[k] = v
    for i, e in enumerate(BANK):
        c["bank%d_%s" % (i, e["family"])] = bank(i)
    return c


if __name__ == "__main__":
    C = candidates()
    print("self-ghosts (a coat on both surfaces): brightness vs bare, hue, chroma")
    for k, st in C.items():
        Y, a, b = ghost(st, st)
        print("  %-34s Y %6.3f  %-13s C %5.1f  h %5.1f" % (k, Y, hue_name(a, b), math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360))
