"""Every candidate coat alone on a lens (all air-glass surfaces), as GhostLight renders it: hue, chroma, brightness.
    GL_WORK=<scratch> python3 dev/coatings/render_survey.py > dev/coatings/render_survey.txt"""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_palette as RP, generic_families as GF, generic_design as G
out = {}
for k in GF.C:
    make = [(1.0, k)]
    # brightness: total ghost energy against bare
    tot = 0.0
    g, h, C = RP.palette(make, "sv")
    for lens, _ in RP.LENSES:
        tot += RP.render_ghosts(lens, make, 0.8, 0.75, "svb_%d" % lens).sum()
    out[k] = {"h": h, "C": C, "E": tot, "groups": g}
    print("%-24s hue %5.1f %-12s C %5.1f  energy %.4g" % (k, h, next(n for lo, hi, n in G.BANDS if lo <= h < hi), C, tot), flush=True)
bare = out["bare"]["E"]
for k in out:
    out[k]["E"] /= bare
(Path(__file__).resolve().parent / "render_survey.json").write_text(json.dumps(out, indent=1))
