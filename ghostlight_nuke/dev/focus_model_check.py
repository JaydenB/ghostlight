"""Which focus model is right for an anamorphic?  The Cooke zoom patent (US 9,239,449) prints its real close-focus
positions: F2 = object at 1965 mm, F3 = 943 mm (the sub-group S4..S8 slides forward; the gaps after S3 and S8 change).
A light at infinity through the lens SET TO F2 / F3 is the truth. Against it:
   A. the node today: the infinity prescription, the sensor moved back by f^2 / (s - f)
   B. the infinity prescription, the sensor where it is, the light's beam converging on a point s behind the front
      vertex (= a thin focusing lens in front)
For the direct image and each ghost: where it lands and how wide and tall it is on the sensor (rms, mm).

    ../.venv/bin/python dev/focus_model_check.py <audit_cli> [40|68|125]
"""
import json, math, subprocess, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import anamorphic_audit as AA
B = AA.B
cli = sys.argv[1]; zoom = sys.argv[2] if len(sys.argv) > 2 else "40"
key = "cooke_zoom_" + zoom
FOCUS = {"F2 (1.965 m)": (1965.0, 30.907, 19.697), "F3 (0.943 m)": (943.0, 22.175, 28.430)}
args = ["W=1291", "H=1080", "halfX=10.65", "x=0.1667", "y=0.8333", "fno=2"]
D = json.loads(subprocess.run([cli, "dump", str(AA.PRESET[key])] + args, capture_output=True, text=True).stdout)
lam = np.array([587.5618]); rows0 = B.LENSES[key]["rows"]()
def lens(g3=None, g8=None):
    rows = list(rows0)
    if g3 is not None:
        r = list(rows[3]); r[2] = g3; rows[3] = tuple(r); r = list(rows[8]); r[2] = g8; rows[8] = tuple(r)
    S, _ = AA.build(rows, lam)
    for s, c in zip(S, D["surfaces"]): s.sa = c["sa"]
    return S
zs = -D["surfaces"][0]["z"]; iris, R0, tX, tY, fy = D["irisSemi"], D["R0"], D["tX"], D["tY"], D["efl"]
S_inf = lens()

def ghost(S, q, p, conv=0.0, dz=0.0, dzx=None):
    """Alive rays of a path: a coarse grid over the launch disc, then a fine one over what survives."""
    g = np.linspace(-R0, R0, 97); u, v = [a.ravel() for a in np.meshgrid(g, g)]
    for _ in range(2):
        P, Dd = AA.launch(u, v, tX, tY, 0.0, conv)
        x, y, w, al, _ = AA.trace(S, P, Dd, 0, q, p, clip=True, iris=iris, zsensor=zs + dz)
        al &= u * u + v * v <= R0 * R0
        if al.sum() < 3: return None
        st = (g[1] - g[0])
        gu = np.linspace(u[al].min() - st, u[al].max() + st, 81); gv = np.linspace(v[al].min() - st, v[al].max() + st, 81)
        cell = (gu[1] - gu[0]) * (gv[1] - gv[0]); u, v = [a.ravel() for a in np.meshgrid(gu, gv)]
    P, Dd = AA.launch(u, v, tX, tY, 0.0, conv)
    x, y, w, al, dd = AA.trace(S, P, Dd, 0, q, p, clip=True, iris=iris, zsensor=zs + dz)
    al &= u * u + v * v <= R0 * R0
    if al.sum() < 8: return None
    if dzx is not None: x = x + (dzx - dz) * dd[:, 0] / dd[:, 2]            # x read off its own plane
    x, y, w = x[al], y[al], w[al]; W = w.sum()
    mx, my = (x * w).sum() / W, (y * w).sum() / W
    return mx, my, math.sqrt(((x - mx) ** 2 * w).sum() / W), math.sqrt(((y - my) ** 2 * w).sum() / W), W * cell

pairs = [(-1, -1)] + [(q, p) for q, p, _ in D["ghosts"][:36]] + [(10, 15), (9, 11), (15, 16), (8, 11), (8, 9), (9, 10), (10, 11), (11, 12)]
seen = set(); pairs = [x for x in pairs if not (x in seen or seen.add(x))]
for name, (s, g3, g8) in FOCUS.items():
    St = lens(g3, g8); dzA = fy * fy / (s - fy); fx = B.LENSES[key]["fx"]; dzX = fx * fx / (s - fx)
    print("\n%s: Cooke zoom @ %s mm, light at infinity 1/6 in from the top-left corner.  sensor shift of model A: %.3f mm" % (name, zoom, dzA))
    print("%-10s | %-30s | %-38s | %-38s | %s" % ("path", "TRUTH (patent focus gaps)  w x h", "A sensor shift: w x h (ratio to truth)", "B converging beam: w x h (ratio)", "C sensor shift, each meridian its own"))
    errA, errB, posA, posB, errC, posC = [], [], [], [], [], []
    for q, p in pairs:
        T = ghost(St, q, p); A = ghost(S_inf, q, p, dz=dzA); Bm = ghost(S_inf, q, p, conv=s); C = ghost(S_inf, q, p, dz=dzA, dzx=dzX)
        nm = "direct" if q < 0 else "S%d>S%d" % (p, q)
        if T is None or A is None or Bm is None: print("%-10s | %s" % (nm, "no light in one of them: truth %s A %s B %s" % (T is not None, A is not None, Bm is not None))); continue
        f = lambda M: "%6.3f x %6.3f (x%5.2f, x%5.2f) E x%.2f" % (M[2], M[3], M[2] / T[2], M[3] / T[3], M[4] / T[4])
        print("%-10s | %6.3f x %6.3f mm at (%6.2f,%6.2f) | %s | %s | %s" % (nm, T[2], T[3], T[0], T[1], f(A), f(Bm), f(C) if C else "-"))
        if C: errC.append([math.log(C[2] / T[2]), math.log(C[3] / T[3])]); posC.append(math.hypot(C[0] - T[0], C[1] - T[1]))
        errA.append([math.log(A[2] / T[2]), math.log(A[3] / T[3])]); errB.append([math.log(Bm[2] / T[2]), math.log(Bm[3] / T[3])])
        posA.append(math.hypot(A[0] - T[0], A[1] - T[1])); posB.append(math.hypot(Bm[0] - T[0], Bm[1] - T[1]))
    eA, eB, eC = np.abs(np.array(errA)), np.abs(np.array(errB)), np.abs(np.array(errC))
    for nm_, e_, p_ in (("A", eA, posA), ("B", eB, posB), ("C", eC, posC)):
        print("  %s: size error (factor) median width x%.2f height x%.2f; 90th percentile width x%.2f height x%.2f; worst width x%.2f height x%.2f; position median %.2f mm" % (
            nm_, math.exp(np.median(e_[:, 0])), math.exp(np.median(e_[:, 1])), math.exp(np.percentile(e_[:, 0], 90)), math.exp(np.percentile(e_[:, 1], 90)), math.exp(e_[:, 0].max()), math.exp(e_[:, 1].max()), np.median(p_)))
    print("median size error  A: width x%.2f height x%.2f, position %.2f mm   B: width x%.2f height x%.2f, position %.2f mm" % (
        math.exp(np.median(eA[:, 0])), math.exp(np.median(eA[:, 1])), np.median(posA), math.exp(np.median(eB[:, 0])), math.exp(np.median(eB[:, 1])), np.median(posB)))
