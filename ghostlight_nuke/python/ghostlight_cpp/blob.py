"""A GhostLight .lens document -> the plain-text lens data the C++ node reads.

    GHOSTLIGHT_LENS 1
    name <text>
    lens N stop fnoOpen efl mEP
    s z R K form roll sa coat layers tint_r tint_g tint_b strength glass g0..g7 t0..t7   (N lines)
    pairs n
    p q p share                                                               (n lines)
    note <text>                                                               (any)

form: 0 sphere/plane, 1 asphere, 2 cylinder curved in x (axis y), 3 cylinder curved in y.
coat: 0 bare, 1 simple (quarter-wave MgF2 x layers), 2 artist. glass: 0 air,
1 Abbe (g0 = nd, g1 = Vd), 2 Sellmeier (g0..g3 = B, g4..g7 = C, um^2). The medium is
the one AFTER the surface. Flattening and glass are the validated Python the Blink node
uses too (optics.flatten); the ghost list is the C++ node's own (rank.rank_all: every path
with light on the sensor, not the Blink node's 96).
"""
from . import optics, rank


def lens_blob(doc, pairs=None, name=None, progress=None):
    lens = optics.Lens(doc, (550.0,))
    if pairs is None:
        pairs = rank.rank_all(doc, progress)
    efl, _, ep = lens.paraxial("y")
    mEP = ep / lens.surf[lens.stop]["semi_aperture"] if ep == ep else 1.0
    a = lens.arrays()
    cat = doc.get("glass_catalogue", {})
    out = ["GHOSTLIGHT_LENS 1", "name " + (name or lens.name).replace("\n", " "),
           "lens %d %d %r %r %r" % (lens.N, lens.stop, float(lens.fno_open()), float(efl), float(mEP))]
    for k, s in enumerate(lens.surf):
        model, g = 0, [0.0] * 8
        if s["glass"]:
            disp = cat[s["glass"]]["dispersion"]
            if disp["model"] == "sellmeier":
                B, C = list(disp["B"]), list(disp["C"])
                if len(B) > 4 or len(C) > 4:
                    raise ValueError("Sellmeier glass with more than 4 terms")
                model, g = 2, (B + [0.0] * 4)[:4] + (C + [0.0] * 4)[:4]
            elif disp["model"] == "abbe":
                model, g = 1, [disp["nd"], disp["Vd"]] + [0.0] * 6
            else:
                raise ValueError("unknown dispersion model %r" % disp["model"])
        vals = [a["z"][k], a["R"][k], a["K"][k], a["form"][k], a["roll"][k], a["sa"][k], a["coat"][k],
                a["layers"][k]] + a["tint"][3 * k:3 * k + 3] + [a["strength"][k], model] + g + \
            a["terms"][k * optics.MAX_TERMS:(k + 1) * optics.MAX_TERMS]
        out.append("s " + " ".join(repr(float(v)) for v in vals))
    out.append("pairs %d" % len(pairs))
    for pr in pairs:
        out.append("p %d %d %r" % (int(pr[0]), int(pr[1]), float(pr[2]) if len(pr) > 2 else 0.0))
    for note in lens.approximations:
        out.append("note " + note)
    return "\n".join(out) + "\n"
