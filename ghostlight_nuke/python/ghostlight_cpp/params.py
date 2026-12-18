"""The parameter set every GhostLight kernel takes, built from a Lens and the
node's settings. The node writes these into the BlinkScript knobs; the tests
feed the same dict to the C++ harness, so both run the kernels identically."""
from . import kernels as K
from . import spectral


def _pad(v, n, fill=0.0):
    v = list(v)[:n]
    return v + [fill] * (n - len(v))


def lens_params(lens, pairs, n_lam, space="ACEScg"):
    """Everything that depends only on the lens, ghost list and spectral setup."""
    if lens.N > K.MS:
        raise ValueError("lens has %d surfaces; the node supports %d" % (lens.N, K.MS))
    lam, cmf = spectral.TABLES[(space, n_lam)]
    a = lens.arrays()
    sN = []
    for k in range(K.MS):
        row = lens.n[k] if k < lens.N else [1.0] * n_lam
        sN.extend(_pad(row, K.ML, 1.0))
    pairs = list(pairs)[:K.MG]
    efl, _, ep = lens.paraxial("y")
    return {
        "nS": lens.N, "stopIdx": lens.stop, "nL": n_lam, "nG": len(pairs),
        "sZ": _pad(a["z"], K.MS), "sR": _pad(a["R"], K.MS), "sK": _pad(a["K"], K.MS),
        "sT": _pad(a["terms"], K.MS * K.NT), "sForm": _pad(a["form"], K.MS, 0),
        "sRoll": _pad(a["roll"], K.MS), "sSA": _pad(a["sa"], K.MS),
        "sCoat": _pad(a["coat"], K.MS, 0), "sLayers": _pad(a["layers"], K.MS, 0),
        "sTint": _pad(a["tint"], K.MS * 3), "sStrength": _pad(a["strength"], K.MS),
        "sN": sN, "lam": _pad(lam, K.ML), "cmf": _pad([c for row in cmf for c in row], K.ML * 3),
        "gQ": _pad([q for q, p in pairs], K.MG, 0), "gP": _pad([p for q, p in pairs], K.MG, 0),
        "fnoOpen": lens.fno_open(), "efl": efl,
        # entrance-pupil magnification of the stop, for the starburst
        "mEP": ep / lens.surf[lens.stop]["semi_aperture"] if ep == ep else 1.0,
    }


def lens_with_lambdas(doc, n_lam, space="ACEScg"):
    from . import optics
    lam, _ = spectral.TABLES[(space, n_lam)]
    return optics.Lens(doc, lam)


def field_angles(efl, half_x=18.0, half_y=12.0):
    """Probe directions (degrees) spread over and just beyond the frame for this focal
    length: the light positions a ghost ranking is averaged over."""
    import math
    ax, ay = math.degrees(math.atan(half_x / efl)), math.degrees(math.atan(half_y / efl))
    return [(0.15 * ax, 0.1 * ay), (0.55 * ax, -0.45 * ay), (-0.35 * ax, 0.8 * ay),
            (0.95 * ax, 0.7 * ay), (-1.25 * ax, -0.6 * ay)]


def rank(doc, progress=None):
    """[(q, p, share)] strongest first, as the presets store them (frac 0.999, at most MG)."""
    from . import optics
    lam, _ = spectral.TABLES[("ACEScg", 3)]
    lens = optics.Lens(doc, lam)
    if lens.N > K.MS:
        raise ValueError("this lens has %d surfaces; the node supports up to %d" % (lens.N, K.MS))
    efl = lens.paraxial("y")[0]
    ranked = optics.rank_pairs(lens, 18.0, 12.0, field_angles(abs(efl)), grid=14, progress=progress)
    pairs, _ = optics.select(ranked, frac=0.999, cap=K.MG)
    tot = sum(v for _, v in ranked) or 1.0
    E = dict(ranked)
    return [[int(q), int(p), round(E[(q, p)] / tot, 6)] for q, p in pairs]
