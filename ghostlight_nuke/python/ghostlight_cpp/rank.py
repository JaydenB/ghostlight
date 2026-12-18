"""The C++ node's ghost-path lists: every path that puts light on the sensor, in the order the node takes them.

The node traces the first `ghosts` paths of a lens's list (its "paths" knob; 48 by default, up to every one of them),
so the order is what matters. The shared ranking (optics.rank_pairs, the Blink node's) orders by the light each path
puts on the sensor and keeps at most 96. A lens of many surfaces has far more -- the Cooke anamorphic zoom 1540 -- and
light alone leaves out the small bright ghosts: a focused spot or a hairline holds little light but is what the eye
goes to. Checked against every path rendered on the nine patent-anamorphic preview frames, the 96 by light held 17 - 28
of the 30 brightest-peaked paths on six of the lenses (the zoom at 40 mm: 18). So every fourth pick is instead the
brightest left -- a path's light over the patch it lands on (its weighted spread on the sensor, no smaller than
PEAK_FLOOR mm a side), summed over the probe directions. On those frames 96 picked so hold all 30 brightest on every
lens, for 1 - 3% less of the total light. The order runs to the end of the list, so any cut keeps the same mix.

    rank_all(doc)            a custom lens (the Load button): [[q, p, share], ...]
    extend(doc, pairs)       a shared preset: its own list first, unchanged, then the rest of its paths
"""
import math

from . import optics, spectral
from .params import field_angles

MG = 2048                 # src/gl_core.h
BY_PEAK = 0.25
PEAK_FLOOR = 0.03         # mm: about two pixels of a 2K frame on a 35 mm gate


def angles_for(lens):
    """field_angles, but each axis from its own focal length (an anamorphic's frame is wider in angle by the squeeze)."""
    fy, fx = abs(lens.paraxial("y")[0]), abs(lens.paraxial("x")[0])
    return [(a[0], b[1]) for a, b in zip(field_angles(fx), field_angles(fy))]


def rank_both(lens, angles, half_x=18.0, half_y=12.0, grid=14, progress=None):
    """{(q, p): light}, {(q, p): brightness}. The light is optics.rank_pairs' to the bit (the same grid, directions and
    wavelength), so a shared preset's stored shares and these agree; the brightness is that light over its patch."""
    keys = [k for k in range(lens.N) if k != lens.stop]
    pairs = [(q, p) for i, q in enumerate(keys) for p in keys[i + 1:]]
    li = len(lens.lambdas) // 2
    E, B = {}, {}
    total, done = len(angles) * len(pairs), 0
    for (txd, tyd) in angles:
        tx, ty = math.sin(math.radians(txd)), math.sin(math.radians(tyd))
        cx, cy, rad = optics.effective_pupil(lens, tx, ty, li)
        pts = []
        for i in range(grid):
            for j in range(grid):
                u = -1.0 + 2.0 * (i + 0.5) / grid
                v = -1.0 + 2.0 * (j + 0.5) / grid
                if u * u + v * v <= 1.0:
                    pts.append((cx + 1.05 * rad * u, cy + 1.05 * rad * v))
        for qp in pairs:
            e = sx = sy = sxx = syy = 0.0
            for (u, v) in pts:
                r = optics.trace(lens, qp[0], qp[1], li, u, v, tx, ty)
                if r is not None and abs(r[0]) <= half_x and abs(r[1]) <= half_y and r[2] > 0:
                    w = r[2]
                    e += w; sx += w * r[0]; sy += w * r[1]; sxx += w * r[0] * r[0]; syy += w * r[1] * r[1]
            if e > 0:
                E[qp] = E.get(qp, 0.0) + e
                ex = math.sqrt(max(sxx / e - (sx / e) ** 2, 0.0))
                ey = math.sqrt(max(syy / e - (sy / e) ** 2, 0.0))
                B[qp] = B.get(qp, 0.0) + e / (max(ex, PEAK_FLOOR) * max(ey, PEAK_FLOOR))
            done += 1
            if progress and done % 50 == 0 and progress(done, total):
                raise KeyboardInterrupt("cancelled")
    return E, B


def choose(E, B, cap=MG, by_peak=BY_PEAK, skip=()):
    """Up to cap paths of E (not in skip), in picking order: by light, every 1 / by_peak-th the brightest left."""
    seen = set(skip)
    byE = [k for k in sorted(E, key=lambda k: (-E[k], k)) if k not in seen]
    byB = [k for k in sorted(B, key=lambda k: (-B[k], k)) if k not in seen]
    keep, nb, ie, ib = [], 0, 0, 0
    while len(keep) < min(cap, len(byE)):
        if (nb < by_peak * (len(keep) + 1) and ib < len(byB)) or ie >= len(byE):
            k, fromB = byB[ib], True; ib += 1
        else:
            k, fromB = byE[ie], False; ie += 1
        if k not in seen:
            seen.add(k); keep.append(k); nb += fromB
    return keep


def _lens(doc):
    lam, _ = spectral.TABLES[("ACEScg", 3)]
    return optics.Lens(doc, lam)


def rank_all(doc, progress=None):
    """[[q, p, share], ...]: every path with light on the sensor, in picking order (share: of all their light)."""
    lens = _lens(doc)
    E, B = rank_both(lens, angles_for(lens), progress=progress)
    tot = sum(E.values()) or 1.0
    return [[int(q), int(p), round(E[(q, p)] / tot, 6)] for q, p in choose(E, B)]


def extend(doc, pairs, progress=None):
    """A shared preset's list, then the rest of its paths in picking order. The stored list (the Blink node's, by light)
    comes first and as it is, so the first 96 look as they always have; the shares agree (the same light measure)."""
    lens = _lens(doc)
    E, B = rank_both(lens, [tuple(a) for a in field_angles(abs(lens.paraxial("y")[0]))], progress=progress)
    tot = sum(E.values()) or 1.0
    have = [(int(q), int(p)) for q, p, _ in pairs]
    tail = choose(E, B, skip=have)
    return [list(x) for x in pairs] + [[int(q), int(p), round(E[(q, p)] / tot, 6)] for q, p in tail]
