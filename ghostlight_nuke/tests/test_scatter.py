"""gl_scatter.h's grid flare against the original model, tools/microlens_diffraction.py: the same orders, positions,
strengths, discs and total light. (The starburst is tested in tests/farfield_test.cpp.)"""
import math, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "nuke")]
from ghostlight_nk import spectral as SP
WORK = Path(os.environ["GL_WORK"]); WORK.mkdir(parents=True, exist_ok=True)

def kernel(half, **kw):
    out = WORK / "k.f32"
    subprocess.run([str(HERE.parent / "build/scatter_cli"), str(out), "half=%d" % half] + ["%s=%r" % i for i in kw.items()], check=True, capture_output=True)
    return np.fromfile(out, np.float32).reshape(2 * half + 1, 2 * half + 1, 3)

if __name__ == "__main__":
    ok = True
    # dots against the earlier tool: same orders, positions and strengths
    import microlens_diffraction as MD, json
    doc = json.load(open(ROOT / "lenses/generated/Helios_44-2_58mm_f-2_A_uncoated.lens"))
    lam, cmf = SP.TABLES[("ACEScg", 16)]; H = 480; ppmm = 20.0; hx = (2 * H + 1) / ppmm / 2
    for nm, kw, ckw in [("f/22, reflector 15 mm", dict(f_number=22.0, reflector_mm=15.0), dict(fno=22.0, L=15.0)),
                        ("f/11, the lens's back focus", dict(f_number=11.0), dict(fno=11.0)),
                        ("2.4 um, f/8, IR-cut filter", dict(f_number=8.0, reflector_mm=5.0, pitch_um=2.4, reflector="dichroic"), dict(fno=8.0, L=5.0, pitch=2.4, reflector=1))]:
        ref = MD.render(doc, (0.0, 0.0), hx, hx, (2 * H + 1, 2 * H + 1), lam, np.array(cmf), max_order=6, **kw)
        bfd, _, nr = MD.rear_surface(doc)
        K = kernel(H, dots=1, nL=16, ppmm=ppmm, orders=6, nrear=nr, bfd=bfd, **ckw)
        yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
        rd = ppmm * kw.get("reflector_mm", bfd) / kw["f_number"]                       # a disc's radius, px
        m = np.hypot(xx, yy) > 2.4 * rd                                                  # the zero order is left out
        # and the border a disc wide: the original drops an order whose centre is off the image, the node keeps what reaches in
        m &= (np.abs(xx) < H - 2 * rd) & (np.abs(yy) < H - 2 * rd)
        a, b = ref.sum(2)[m], K.sum(2)[m]
        # the original's light is its cmf sum per wavelength (unit energy each); the node's kernels are fractions of the light
        c = np.corrcoef(a, b)[0, 1]; e = b.sum() / (a.sum() / np.array(cmf)[:, 1].sum()); good = c > 0.97 and abs(e - 1) < 0.03; ok &= good
        print("%-4s grid flare vs microlens_diffraction: %-28s corr %.4f  light %.4f" % ("ok" if good else "FAIL", nm, c, e))
    print("scatter OK" if ok else "scatter FAILED"); sys.exit(0 if ok else 1)
