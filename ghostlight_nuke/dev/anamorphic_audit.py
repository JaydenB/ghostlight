"""An independent check of the patent anamorphics, end to end.

The node's chain is  patent table -> .lens file -> preset blob -> the C++ tracer (32-bit, closed-form intersections)
-> the mesh rasteriser.  This script rebuilds each lens from the patent ROWS (tools/build_patent_anamorphic_library.py)
with its own tracer -- 64-bit, every surface a height field z = f(x, y) met by Newton's method, the normal from the
gradient -- and compares:

  1. the node's surface table against the patent rows (radius, which meridian is curved, roll, spacing, index)
  2. where single rays land: the direct beam and every ghost path, node (tests/audit_cli rays) against this tracer
  3. the lens as a LENS: the on-axis and off-axis image of a point by real rays (a wrong radius, sign or meridian
     shows as a blurred or astigmatic image -- a patent design is sharp)

    ../.venv/bin/python dev/anamorphic_audit.py <audit_cli> [key ...]
"""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "tools"))
import build_patent_anamorphic_library as B

PRESET = {"cooke_zoom_40": 37, "cooke_zoom_68": 38, "cooke_zoom_125": 39, "zeiss_50": 40, "caldwell_40": 41, "caldwell_59": 42,
          "caldwell_100": 43, "caldwell_135": 44, "atlas_t3": 45}
FRAME = {"cooke": (1291, 1080, 10.65), "zeiss": (1291, 1080, 10.65), "caldwell": (1920, 1080, 12.0), "atlas": (1720, 1080, 12.0)}


def abbe_n(nd, vd, lam):
    """The node's dispersion model (glassIndex, model 1): two-term Cauchy through nd and Vd."""
    if vd <= 0: return np.full_like(np.asarray(lam, float), nd)
    dn = (nd - 1.0) / vd
    a = dn / (1.0 / 486.13 ** 2 - 1.0 / 656.27 ** 2)
    return nd - a / 587.5618 ** 2 + a / np.asarray(lam, float) ** 2


class Surf:
    def __init__(s, z, kind, R=0.0, roll=0.0, conic=0.0, terms=(), nd=1.0, vd=0.0, stop=False):
        s.z, s.kind, s.R, s.roll, s.conic, s.terms, s.nd, s.vd, s.stop = z, kind, R, roll, conic, tuple(terms), nd, vd, stop
        s.sa = 1e9

    def sag(s, x, y):
        """z - vertex and its gradient, as a height field. kind: plane, sph, asph, cylx (curved along x), cyly."""
        if s.kind == "plane":
            return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.ones_like(x, bool)
        c, sn = math.cos(math.radians(s.roll)), math.sin(math.radians(s.roll))
        u, v = c * x + sn * y, -sn * x + c * y
        cu = 1.0 / s.R
        if s.kind == "cylx": r2, du, dv = u * u, u, np.zeros_like(u)
        elif s.kind == "cyly": r2, du, dv = v * v, np.zeros_like(u), v
        else: r2, du, dv = u * u + v * v, u, v
        D = 1.0 - (1.0 + s.conic) * cu * cu * r2
        ok = D > 1e-12
        sq = np.sqrt(np.where(ok, D, 1.0))
        z = cu * r2 / (1.0 + sq)
        g = cu / sq                                    # dz/d(r2) * 2 = cu / sqrt(D)  ->  dz/du = g * u
        rp = r2 * r2
        poly = np.zeros_like(z); dpoly = np.zeros_like(z)
        for i, a in enumerate(s.terms):                # A4 r^4 + A6 r^6 + ...
            poly += a * rp; dpoly += a * (i + 2) * 2 * rp / np.where(r2 > 0, r2, 1.0); rp = rp * r2
        fu, fv = (g + dpoly) * du, (g + dpoly) * dv
        return z + poly, c * fu - sn * fv, sn * fu + c * fv, ok          # gradient back in x, y


def build(rows, lam):
    """Surfaces from the patent rows; z = 0 at the first vertex."""
    out, z = [], 0.0
    for row in rows:
        if row[0] == "A":
            out.append(Surf(z, "plane", stop=True)); z += row[1]; continue
        ry, rx, t, g, _, ex = row
        nd, vd = (B.glass(g)[:2] if g else (1.0, 0.0))
        roll = ex.get("roll", 0.0)
        if "terms" in ex: s = Surf(z, "asph", ry, roll, ex["conic"], ex["terms"], nd, vd)
        elif ry is None and rx is None: s = Surf(z, "plane", 0.0, roll, nd=nd, vd=vd)
        elif ry == rx: s = Surf(z, "sph", ry, roll, nd=nd, vd=vd)
        elif ry is None: s = Surf(z, "cylx", rx, roll, nd=nd, vd=vd)
        elif rx is None: s = Surf(z, "cyly", ry, roll, nd=nd, vd=vd)
        else: raise ValueError("toroid")
        out.append(s); z += t
    for s in out: s.n = abbe_n(s.nd, s.vd, lam)
    return out, z                                       # z: the patent's own image plane


def trace(surfs, p, d, li, q=-1, pp=-1, clip=False, iris=None, zsensor=0.0, upto=None):
    """Rays p, d (n x 3) through the lens at wavelength index li; ghost path: forward to pp, back to q, forward.
    Returns x, y on the sensor, weight (Fresnel, unpolarised, uncoated), alive."""
    n = len(p); alive = np.ones(n, bool); w = np.ones(n)
    N = len(surfs)
    seq = [(k, False) for k in range(N)] if q < 0 else (
        [(k, False) for k in range(pp)] + [(pp, True)] + [(k, False) for k in range(pp - 1, q, -1)] + [(q, True)] + [(k, False) for k in range(q + 1, N)])
    p = p.copy(); d = d.copy()
    for k, refl in seq:
        s = surfs[k]
        t = (s.z - p[:, 2]) / d[:, 2]
        for _ in range(40):                              # Newton on F(t) = z(t) - vertex - sag(x(t), y(t))
            x, y = p[:, 0] + t * d[:, 0], p[:, 1] + t * d[:, 1]
            f, fx, fy, ok = s.sag(x, y)
            F = p[:, 2] + t * d[:, 2] - s.z - f
            dF = d[:, 2] - fx * d[:, 0] - fy * d[:, 1]
            step = np.where(ok, F / np.where(np.abs(dF) > 1e-14, dF, 1.0), 0.0)
            t = t - step
            if not np.any(np.abs(step[np.isfinite(step)]) > 1e-12): break
        x, y = p[:, 0] + t * d[:, 0], p[:, 1] + t * d[:, 1]
        f, fx, fy, ok = s.sag(x, y)
        resid = np.abs(p[:, 2] + t * d[:, 2] - s.z - f)
        alive &= ok & (resid < 1e-7) & (t > 1e-9)
        h = np.stack([x, y, p[:, 2] + t * d[:, 2]], 1)
        if upto is not None and k == upto: return h, alive
        if clip:
            r = np.hypot(x, y)
            alive &= (r <= iris) if s.stop else (r <= s.sa)
        nrm = np.stack([-fx, -fy, np.ones_like(fx)], 1); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        nrm = np.where((np.einsum("ij,ij->i", nrm, d) > 0)[:, None], -nrm, nrm)
        n1 = surfs[k - 1].n[li] if k > 0 else 1.0; n2 = s.n[li]
        fwd = d[:, 2] >= 0
        na, nb = np.where(fwd, n1, n2), np.where(fwd, n2, n1)
        cosi = -np.einsum("ij,ij->i", nrm, d)
        eta = na / nb
        s2 = eta * eta * (1 - cosi * cosi)
        tir = s2 >= 1.0
        ct = np.sqrt(np.where(tir, 0.0, 1 - s2))
        rs = (na * cosi - nb * ct) / (na * cosi + nb * ct); rp = (nb * cosi - na * ct) / (nb * cosi + na * ct)
        Rf = np.where(tir, 1.0, 0.5 * (rs * rs + rp * rp))
        if refl:
            d = d + 2 * cosi[:, None] * nrm; w = w * Rf
        else:
            alive &= ~tir
            d = eta[:, None] * d + (eta * cosi - ct)[:, None] * nrm
            d /= np.linalg.norm(d, axis=1)[:, None]; w = w * (1 - Rf)
        p = h
    t = (zsensor - p[:, 2]) / d[:, 2]
    alive &= t > 0
    return p[:, 0] + t * d[:, 0], p[:, 1] + t * d[:, 1], w, alive, d


def launch(u, v, tx, ty, z0, conv=0.0):
    """Rays through (u, v) on the front-vertex plane from a light in direction (tx, ty). conv > 0: the beam converges on
    the point conv mm along that direction behind the front vertex (a thin focusing lens of that focal length in front)."""
    dz = math.sqrt(max(1 - tx * tx - ty * ty, 1e-12))
    if conv > 0:
        d = np.stack([conv * tx - u, conv * ty - v, np.full_like(u, conv * dz)], 1); d /= np.linalg.norm(d, axis=1)[:, None]
    else:
        d = np.tile([tx, ty, dz], (len(u), 1))
    p = np.stack([u - d[:, 0] / d[:, 2] * 12.0, v - d[:, 1] / d[:, 2] * 12.0, np.full_like(u, z0 - 12.0)], 1)
    return p, d


def audit(key, cli):
    L = B.LENSES[key]; rows = L["rows"]()
    W, H, halfX = FRAME[key.split("_")[0]]
    args = ["W=%d" % W, "H=%d" % H, "halfX=%g" % halfX, "x=0.1667", "y=0.8333", "fno=2"]
    D = json.loads(subprocess.run([cli, "dump", str(PRESET[key])] + args, capture_output=True, text=True).stdout)
    lam = np.array(D["lam"]); S, zimg = build(rows, lam); N = len(S)
    print("\n" + "=" * 110 + "\n%s   (%d surfaces, node preset %d: %s)" % (key, N, PRESET[key], D["name"]))
    # ---- 1. the node's table against the patent rows
    assert N == D["N"], "surface count"
    z0 = D["surfaces"][0]["z"]; bad = []
    for k, (s, c) in enumerate(zip(S, D["surfaces"])):
        kind = {0: "sph", 1: "asph", 2: "cylx", 3: "cyly"}[c["form"]] if c["R"] != 0 else "plane"
        if kind != s.kind and not (s.kind == "asph" and kind == "asph"): bad.append("S%d form %s, patent %s" % (k, kind, s.kind))
        if s.kind != "plane" and abs(c["R"] / s.R - 1) > 2e-6: bad.append("S%d R %.5f, patent %.5f" % (k, c["R"], s.R))
        if abs((c["z"] - z0) - s.z) > 2e-3: bad.append("S%d z %.4f, patent %.4f" % (k, c["z"] - z0, s.z))
        if abs(c["roll"] - s.roll) > 1e-6 and s.kind in ("cylx", "cyly"): bad.append("S%d roll %.2f, patent %.2f" % (k, c["roll"], s.roll))
        if abs(c["nd"] - s.nd) > 2e-6: bad.append("S%d nd %.5f, patent glass %.5f" % (k, c["nd"], s.nd))
        if np.abs(np.array(c["n"]) - s.n).max() > 3e-6: bad.append("S%d n(lambda) differs by %.1e" % (k, np.abs(np.array(c["n"]) - s.n).max()))
        if s.stop != (k == D["stop"]): bad.append("S%d stop flag" % k)
        s.sa = c["sa"]
    ncyl = sum(s.kind in ("cylx", "cyly") for s in S)
    print("1. table: %d surfaces, %d cylinders (%d curved across the frame, %d curved up-down, %d rolled 45 deg), %d aspheres: %s" % (
        N, ncyl, sum(s.kind == "cylx" for s in S), sum(s.kind == "cyly" for s in S), sum(abs(s.roll) > 0 and s.kind != "plane" for s in S),
        sum(s.kind == "asph" for s in S), "node = patent rows" if not bad else "MISMATCH: " + "; ".join(bad[:8])))
    zs = -z0                                            # the node's sensor, measured from the first vertex
    print("   sensor: node %.3f mm behind the last vertex; the patent prints %.3f (paraxial refocus %+.3f mm)" % (zs - S[-1].z, zimg - S[-1].z, zs - zimg))
    iris, R0, tX, tY = D["irisSemi"], D["R0"], D["tX"], D["tY"]
    # ---- 2. ray by ray
    rng = np.random.default_rng(7)
    reqs, mine = [], []

    def batch(qq, pq, li, tx, ty, n, clip):
        rr = R0 * np.sqrt(rng.random(n)) * (0.45 if qq < 0 else 0.9); th = rng.random(n) * 2 * math.pi
        u, v = rr * np.cos(th), rr * np.sin(th)
        p, d = launch(u, v, tx, ty, 0.0)
        x, y, w, al, _ = trace(S, p, d, li, qq, pq, clip=clip, iris=iris, zsensor=zs)
        for i in range(n):
            reqs.append("%d %d %d %.9g %.9g %.9g %.9g %d" % (qq, pq, li, u[i], v[i], tx, ty, 1 if clip else 0)); mine.append((x[i], y[i], w[i], al[i]))
    for li in (2, 8, 13):
        batch(-1, -1, li, 0.0, 0.0, 60, True); batch(-1, -1, li, tX, tY, 60, True)
    for q, p_, _ in D["ghosts"]:
        batch(q, p_, 8, tX, tY, 24, False); batch(q, p_, 8, tX, tY, 24, True)
    r = subprocess.run([cli, "rays", str(PRESET[key])] + args, input="\n".join(reqs) + "\n", capture_output=True, text=True).stdout.split("\n")
    dpos, dw, nboth, nflag, ntot = [], [], 0, 0, 0
    worst = (0, "")
    for line, m, rq in zip(r, mine, reqs):
        ok, x, y, w = line.split(); ok = int(ok) and float(w) > 0
        ntot += 1
        if ok != bool(m[3]): nflag += 1; continue
        if not ok: continue
        nboth += 1; e = math.hypot(float(x) - m[0], float(y) - m[1]); dpos.append(e); dw.append(abs(float(w) / m[2] - 1))
        if e > worst[0]: worst = (e, rq)
    dpos = np.array(dpos); dw = np.array(dw)
    print("2. rays: %d traced both ways (direct + %d ghost paths): landing differs by median %.2g mm, 99%% %.2g mm, worst %.2g mm; "
          "weight by at most %.1e; kept/clipped disagree on %d of %d" % (nboth, len(D["ghosts"]), np.median(dpos), np.percentile(dpos, 99), dpos.max(), dw.max(), nflag, ntot))
    if dpos.max() > 0.05: print("   worst ray:", worst[1])
    # ---- 3. the lens as a lens (d-line; the node's f-number; infinity focus = the node's sensor without the focus shift)
    lamd = np.array([587.5618]); Sd, _ = build(rows, lamd)
    for s, c in zip(Sd, D["surfaces"]): s.sa = c["sa"]
    g = np.linspace(-1, 1, 81); gu, gv = np.meshgrid(g, g); m = gu ** 2 + gv ** 2 <= 1
    ppmm = W / (2 * halfX)
    for name, tx, ty in (("on axis", 0.0, 0.0), ("at the light (1/6, 1/6 from the corner)", tX, tY)):
        p, d = launch(gu[m] * R0, gv[m] * R0, tx, ty, 0.0)
        x, y, w, al, dd = trace(Sd, p, d, 0, clip=True, iris=iris, zsensor=zs)
        if al.sum() < 20: print("3. %s: no light reaches the sensor" % name); continue
        x, y, dd = x[al], y[al], dd[al]
        sx, sy = dd[:, 0] / dd[:, 2], dd[:, 1] / dd[:, 2]
        bx = -np.cov(x, sx)[0, 1] / np.var(sx); by = -np.cov(y, sy)[0, 1] / np.var(sy)       # each meridian's own best focus
        rms = lambda dz: (np.std(x + dz * sx), np.std(y + dz * sy))
        r0 = rms(0.0); rb = rms(0.5 * (bx + by))
        print("3. %s: image at (%.3f, %.3f) mm; rms blur at the node's sensor %.0f x %.0f um (%.1f x %.1f px); best focus x %+.3f mm, y %+.3f mm "
              "(astigmatism %.3f mm); at the mean best focus %.0f x %.0f um; %d%% of the disc passes" % (
                  name, x.mean(), y.mean(), 1e3 * r0[0], 1e3 * r0[1], r0[0] * ppmm, r0[1] * ppmm, bx, by, abs(bx - by), 1e3 * rb[0], 1e3 * rb[1], 100 * al.sum() / m.sum()))
    lx, ly = (0.1667 - 0.5) * 2 * halfX, (0.8333 - 0.5) * 2 * D["halfY"]
    print("   the light's pixel is at (%.3f, %.3f) mm on the sensor (x across, y up the Nuke frame)" % (lx, ly))
    return D, S, zs


if __name__ == "__main__":
    cli = sys.argv[1]
    for k in sys.argv[2:] or list(PRESET):
        audit(k, cli)
