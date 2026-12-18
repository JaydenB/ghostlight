"""The C++ core (build/cli) against the CPU raster renderer it ports (tools/raster_render.py):
same lens, ghost list, light direction, iris and spectral samples, the renderer's own pixel
convention (rr=1) and units (raw=1). Also the extended light against its per-ghost convolution."""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "nuke")]
import ghost_trace as GT, raster_render as RR, make_uncoated_sheet as U
from ghostlight_nk import presets as PS, optics as O
CLI = str(HERE.parent / "build" / "cli")
WORK = Path(os.environ.get("GL_WORK", "/tmp/gl_cpp")); WORK.mkdir(parents=True, exist_ok=True)


def preset(name):
    for i, p in enumerate(PS.PRESETS):
        if p["name"] == name:
            return i, p
    raise KeyError(name)


def cpp(i, W, H, theta, ng, fno=None, blades=0, rot_deg=0.0, nL=8, grid=160, kmax=16, light=0.0, rr=1, extra=()):
    out = WORK / "cpp.f32"
    args = [CLI, str(i), str(out), "W=%d" % W, "H=%d" % H, "aimTX=%r" % theta[0], "aimTY=%r" % theta[1],
            "ghosts=%d" % ng, "nL=%d" % nL, "grid=%d" % grid, "kmax=%d" % kmax, "raw=1", "bare=1", "rr=%d" % rr,
            "light=%r" % light, "blades=%d" % blades, "rot=%r" % rot_deg] + (["fno=%r" % fno] if fno else []) + list(extra)
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return np.fromfile(out, np.float32).reshape(H, W, 3), r.stdout.strip()


def ref(doc, pairs, W, H, theta, fno=None, blades=0, rot_deg=0.0, nL=8, grid=160, kmax=16, light=0.0):
    lam, _ = GT.build_spectral_table(nL)
    d = json.loads(json.dumps(doc))
    clear = None
    if fno or blades >= 3:
        L = O.Lens(doc, lam)
        R0 = L.surf[L.stop]["semi_aperture"]
        Rh = O.iris_radius(R0, L.fno_open(), fno or L.fno_open(), blades)
        for el in d["optical_system"]:
            for s_ in el["surfaces"]:
                if s_.get("is_stop"):
                    s_["semi_aperture"] = Rh
        clear = R0 if blades >= 3 else None
    return RR.render(d, U.bare_tables(d, lam), W, H, 18.0, theta, pairs, grid=grid, spectral_samples=nL, blades=blades,
                     iris_rot=math.radians(rot_deg), kmax=kmax, iris_clear=clear, source_radius_deg=0.5 * light)


CASES = [  # preset, light direction (deg), ghosts, kwargs
    ("Helios 44-2 58mm f/2", (8.0, -5.0), 28, {}),
    ("Helios 44-2 58mm f/2", (22.0, -14.0), 20, {"fno": 8.0, "blades": 6, "rot_deg": 20.0}),
    ("GhostLight: Canon 24mm f/1.4", (20.0, 10.0), 40, {}),
    ("Sirui 50mm f/1.8 1.33x anamorphic (US10838171)", (6.0, -4.0), 40, {}),
    ("Canon 50mm f/0.95 Dream (JP S39-10178)", (10.0, -6.0), 40, {}),
    ("Mir-1B 37mm f/2.8", (18.0, -11.0), 40, {}),
    ("Helios 44-2 58mm f/2", (8.0, -5.0), 28, {"light": 2.0}),
    ("Sirui 50mm f/1.8 1.33x anamorphic (US10838171)", (6.0, -4.0), 40, {"light": 1.0}),
]

if __name__ == "__main__":
    W, H = 360, 240
    ok = True
    for name, th, ng, kw in CASES:
        i, p = preset(name)
        pairs = [(q, pp) for q, pp, _ in p["pairs"][:ng]]
        t = time.time(); r = ref(p["doc"], pairs, W, H, th, **kw); tr = time.time() - t
        c, info = cpp(i, W, H, th, ng, **kw)
        e = c.sum() / r.sum()
        pk = np.percentile(r.sum(2)[r.sum(2) > 0], 99.6)
        d = lambda x: np.clip(x.sum(2) / pk, 0, 1) ** 0.45
        corr = float(np.corrcoef(d(r).ravel(), d(c).ravel())[0, 1])
        mx = float(np.abs(d(r) - d(c)).max())
        good = abs(e - 1) < 0.01 and corr > 0.999
        ok &= good
        print("%-4s %-46s %-12s energy %.5f  display corr %.6f  max |diff| %.4f  (CPU %.1fs, C++ %s)" % (
            "ok" if good else "FAIL", name[:46], str(kw)[:12], e, corr, mx, tr, info.split("seconds ")[1].split(" ")[0]), flush=True)
    print("core OK" if ok else "core FAILED")
    sys.exit(0 if ok else 1)
