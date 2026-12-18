"""
GhostLight optics in pure stdlib Python (Nuke ships no numpy).

Loads a GhostLight .lens, flattens it exactly as the engine's loader does
(sensor rebased to z = 0), and traces single rays with the engine's
conventions -- the same ones the CPU port (tools/ghost_trace.py) was
validated against. The Blink kernels in kernels.py are the GPU mirror of
trace(); tests compare the two ray by ray.

Used inside Nuke for: lens loading, paraxial numbers (focal length, entrance
pupil, wide-open f-number), and ranking the ghost paths of a custom lens.
"""
import json
import math

D_LINE = 587.5618
FORM = {"sphere": 0, "asphere": 1, "cylindrical": 2}
COAT = {"bare": 0, "simple": 1, "artist": 2}
MAX_TERMS = 8


# ---------------------------------------------------------------------------
# Glass
# ---------------------------------------------------------------------------

def glass_index(entry, lam_nm=D_LINE):
    disp = entry["dispersion"]
    if disp["model"] == "sellmeier":
        um2 = (lam_nm / 1000.0) ** 2
        n2 = 1.0 + sum(b * um2 / (um2 - c) for b, c in zip(disp["B"], disp["C"]))
        return math.sqrt(max(n2, 1e-6))
    if disp["model"] == "abbe":
        nd, vd = disp["nd"], disp["Vd"]
        if lam_nm == D_LINE or vd <= 0:
            return nd
        dn = (nd - 1.0) / vd
        a = dn / (1.0 / 486.13 ** 2 - 1.0 / 656.27 ** 2)
        b = nd - a / D_LINE ** 2
        return b + a / lam_nm ** 2
    raise ValueError("unknown dispersion model %r" % disp["model"])


# ---------------------------------------------------------------------------
# Flatten (mirrors lens_tools.flatten, incl. the sensor rebase)
# ---------------------------------------------------------------------------

def _meridian_radius(form, meridian, roll_deg):
    R = float(form.get("radius", 0.0))
    if form.get("type") != "cylindrical" or R == 0.0:
        return R
    a = math.radians(roll_deg) + (0.0 if form.get("axis", "y") == "y" else math.pi / 2)
    w = math.cos(a) ** 2 if meridian == "x" else math.sin(a) ** 2
    return 0.0 if w < 1e-12 else R / w


def _coating(surface):
    for m in surface.get("modifiers", []) or []:
        if m.get("type") != "coating":
            continue
        model = m.get("model", "simple")
        if model == "simple":
            n = int(m.get("ar_layers", 0))
            return ("simple", n, (0.0, 0.0, 0.0), 0.0) if n > 0 else ("bare", 0, (0.0, 0.0, 0.0), 0.0)
        if model == "artist":
            t = m.get("tint", [1.0, 1.0, 1.0])
            return ("artist", 0, (float(t[0]), float(t[1]), float(t[2])), float(m.get("strength", 0.0)))
        if model == "layers":
            # A thin-film stack. Approximated by the engine's simple model with the
            # same layer count -- flagged to the user (Lens.approximations).
            n = len(m.get("layers", []))
            return ("simple", max(1, n), (0.0, 0.0, 0.0), 0.0) if n else ("bare", 0, (0.0, 0.0, 0.0), 0.0)
    return ("bare", 0, (0.0, 0.0, 0.0), 0.0)


def flatten(doc):
    cat = doc.get("glass_catalogue", {})
    out = []
    elems = doc["optical_system"]
    for ei, el in enumerate(elems):
        z0 = float(el["transform"]["position"]["z"])
        surfs = el["surfaces"]
        mats = el.get("materials", [])
        roll = float(el["transform"].get("rotation", {}).get("roll", 0.0))
        zc = z0
        for si, s in enumerate(surfs):
            glass = None
            if si < len(mats):
                g = mats[si].get("glass")
                if g and g.lower() != "air":
                    glass = g
            f = s["form"]
            rec = {
                "form": f.get("type", "sphere"),
                "cyl_axis": f.get("axis", "y"),
                "conic": float(f.get("conic_constant", 0.0)),
                "terms": [float(x) for x in f.get("terms", [])],
                "radius": float(f.get("radius", 0.0)),
                "radius_x": _meridian_radius(f, "x", roll),
                "radius_y": _meridian_radius(f, "y", roll),
                "roll_deg": roll,
                "semi_aperture": float(s["semi_aperture"]),
                "is_stop": bool(s.get("is_stop", False)),
                "glass": glass,
                "coating": _coating(s),
                "z": zc,
            }
            out.append(rec)
            if si < len(surfs) - 1:
                zc += float(s["thickness"])
        last_t = float(surfs[-1]["thickness"])
        if ei < len(elems) - 1:
            out[-1]["thickness"] = float(elems[ei + 1]["transform"]["position"]["z"]) - zc
        else:
            out[-1]["thickness"] = last_t
    k = 0
    for el in elems:
        for si, s in enumerate(el["surfaces"]):
            if si < len(el["surfaces"]) - 1:
                out[k]["thickness"] = float(s["thickness"])
            k += 1
    anchor = out[-1]["z"] + out[-1]["thickness"]
    if abs(anchor) > 1e-9:
        for rec in out:
            rec["z"] -= anchor
    for rec in out:
        rec["n_d"] = glass_index(cat[rec["glass"]], D_LINE) if rec["glass"] else 1.0
    return out


# ---------------------------------------------------------------------------
# Lens
# ---------------------------------------------------------------------------

class Lens(object):
    """Flattened prescription + per-wavelength indices, ready to trace."""

    def __init__(self, doc, lambdas=(550.0,)):
        self.doc = doc
        self.surf = flatten(doc)
        self.N = len(self.surf)
        self.lambdas = [float(l) for l in lambdas]
        cat = doc.get("glass_catalogue", {})
        self.n = [[glass_index(cat[s["glass"]], l) if s["glass"] else 1.0 for l in self.lambdas] for s in self.surf]
        self.stop = next((k for k, s in enumerate(self.surf) if s["is_stop"]), None)
        if self.stop is None:
            raise ValueError("lens has no aperture stop")
        self.approximations = sorted(set("thin-film 'layers' coating traced as the simple model"
                                         for el in doc["optical_system"] for s in el["surfaces"]
                                         for m in s.get("modifiers", []) or []
                                         if m.get("type") == "coating" and m.get("model") == "layers"))
        self.forms = self.arrays()["form"]
        meta = doc.get("metadata", {}) or {}
        self.name = meta.get("name") or "lens"
        self.nominal_fno = meta.get("nominal_f_number")

    # -- paraxial --------------------------------------------------------
    def paraxial(self, meridian="y"):
        """(efl, bfd, entrance-pupil radius) in one meridian, d line."""
        key = "radius_y" if meridian == "y" else "radius_x"
        A, B, C, D = 1.0, 0.0, 0.0, 1.0
        n = 1.0
        y, u = 1.0, 0.0            # marginal ray from infinity, unit height
        h_stop = None
        for k, s in enumerate(self.surf):
            n2 = s["n_d"]
            R = s[key]
            P = (n2 - n) / R if R else 0.0
            A, B, C, D = A, B, C - P * A, D - P * B
            u = (n * u - y * P) / n2
            if k == self.stop:
                h_stop = y
            if k < self.N - 1:
                t = s["thickness"] / n2
                A, B, C, D = A + t * C, B + t * D, C, D
                y += s["thickness"] * u
            n = n2
        efl = -1.0 / C
        bfd = -A / C
        ep = self.surf[self.stop]["semi_aperture"] / abs(h_stop) if h_stop else float("nan")
        return efl, bfd, ep

    def fno_open(self):
        if self.nominal_fno:
            return float(self.nominal_fno)
        efl, _, ep = self.paraxial("y")
        return efl / (2.0 * ep)

    # -- arrays for the Blink kernels --------------------------------------
    def arrays(self):
        S = self.surf
        terms = []
        for s in S:
            t = (s["terms"] + [0.0] * MAX_TERMS)[:MAX_TERMS]
            terms.extend(t)
        form = []
        for s in S:
            if s["form"] == "cylindrical" and s["radius"]:
                form.append(2 if s["cyl_axis"] == "y" else 3)    # 2: curved in x-z, 3: curved in y-z
            elif s["form"] == "asphere":
                form.append(1)
            else:
                form.append(0)
        return {
            "z": [s["z"] for s in S], "R": [s["radius"] for s in S], "K": [s["conic"] for s in S],
            "terms": terms, "form": form, "roll": [s["roll_deg"] for s in S],
            "sa": [s["semi_aperture"] for s in S],
            "coat": [COAT[s["coating"][0]] for s in S], "layers": [s["coating"][1] for s in S],
            "tint": [c for s in S for c in s["coating"][2]], "strength": [s["coating"][3] for s in S],
        }


# ---------------------------------------------------------------------------
# Ray trace -- the reference for the Blink trace() function
# ---------------------------------------------------------------------------

def sequence(N, q, p):
    if q < 0:
        return [(k, 0) for k in range(N)]
    return ([(k, 0) for k in range(p)] + [(p, 1)] + [(k, 0) for k in range(p - 1, q, -1)]
            + [(q, 1)] + [(k, 0) for k in range(q + 1, N)])


def asphere_sag(r, inv_R, K, terms):
    r2 = r * r
    D = 1.0 - (1.0 + K) * inv_R * inv_R * r2
    if D <= 0.0:
        return 1e30
    z = inv_R * r2 / (1.0 + math.sqrt(D))
    rp = r2 * r2
    for a in terms:
        z += a * rp
        rp *= r2
    return z


def intersect(s, form, p, d):
    """(hit, normal against d, ok) for flattened surface s."""
    zv, R = s["z"], s["radius"]
    px, py, pz = p
    dx, dy, dz = d
    if form in (2, 3) and R:
        roll = math.radians(s["roll_deg"])
        c, sn = math.cos(roll), math.sin(roll)
        lx, ly = c * px + sn * py, -sn * px + c * py
        ldx, ldy = c * dx + sn * dy, -sn * dx + c * dy
        pu, du = (lx, ldx) if form == 2 else (ly, ldy)
        zc = zv + R
        pv, dv = pz - zc, dz
        a = du * du + dv * dv
        b = pu * du + pv * dv
        cc = pu * pu + pv * pv - R * R
        disc = b * b - a * cc
        if disc < 0.0 or abs(a) < 1e-15:
            return None
        sq = math.sqrt(disc)
        t1, t2 = (-b - sq) / a, (-b + sq) / a
        t = _pick(t1, t2, pz, dz, zv)
        if t is None:
            return None
        hx, hy, hz = px + t * dx, py + t * dy, pz + t * dz
        lhx, lhy = c * hx + sn * hy, -sn * hx + c * hy
        nu = (lhx if form == 2 else lhy) / R
        nz = (hz - zc) / R
        lnx, lny = (nu, 0.0) if form == 2 else (0.0, nu)
        nx, ny = c * lnx - sn * lny, sn * lnx + c * lny
        return _orient((hx, hy, hz), (nx, ny, nz), d)
    if R == 0.0:
        if abs(dz) < 1e-15:
            return None
        t = (zv - pz) / dz
        if not (t > 1e-7):
            return None
        return _orient((px + t * dx, py + t * dy, pz + t * dz), (0.0, 0.0, -1.0), d)
    cz = zv + R
    ox, oy, oz = px, py, pz - cz
    b = ox * dx + oy * dy + oz * dz
    cc = ox * ox + oy * oy + oz * oz - R * R
    disc = b * b - cc
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t = _pick(-b - sq, -b + sq, pz, dz, zv)
    if t is None:
        return None
    h = (px + t * dx, py + t * dy, pz + t * dz)
    if form == 1:
        return _asphere(s, p, d, t)
    return _orient(h, (h[0] / R, h[1] / R, (h[2] - cz) / R), d)


def _pick(t1, t2, pz, dz, zv):
    v1, v2 = t1 > 1e-7, t2 > 1e-7
    closer2 = abs(pz + t2 * dz - zv) < abs(pz + t1 * dz - zv)
    if v2 and (not v1 or closer2):
        return t2
    return t1 if v1 else None


def _orient(h, n, d):
    if n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0.0:
        n = (-n[0], -n[1], -n[2])
    return h, n, True


def dsag(r, inv_R, K, terms):
    D = 1.0 - (1.0 + K) * inv_R * inv_R * r * r
    if D <= 0.0:
        return 0.0
    g = inv_R * r / math.sqrt(D)
    rp = r ** 3
    for i, a in enumerate(terms):
        g += (2 * i + 4) * a * rp
        rp *= r * r
    return g


def _asphere(s, p, d, t):
    zv, R, K, terms = s["z"], s["radius"], s["conic"], s["terms"]
    inv_R = 1.0 / R if R else 0.0
    eps = 1e-4
    for _ in range(24):
        hx, hy, hz = p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]
        r = math.sqrt(hx * hx + hy * hy)
        F = hz - zv - asphere_sag(r, inv_R, K, terms)
        drdt = (hx * d[0] + hy * d[1]) / r if r > 1e-12 else 0.0
        dzr = dsag(r, inv_R, K, terms)
        dF = d[2] - dzr * drdt
        step = F / dF if abs(dF) > 1e-12 else 0.0
        t -= max(-50.0, min(50.0, step))
    hx, hy, hz = p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]
    r = math.sqrt(hx * hx + hy * hy)
    if not (t > 1e-7) or abs(hz - zv - asphere_sag(r, inv_R, K, terms)) >= 1e-3:
        return None
    dzr = dsag(r, inv_R, K, terms)
    ux, uy = (hx / r, hy / r) if r > 1e-12 else (0.0, 0.0)
    nx, ny, nz = -dzr * ux, -dzr * uy, 1.0
    L = math.sqrt(nx * nx + ny * ny + nz * nz)
    return _orient((hx, hy, hz), (nx / L, ny / L, nz / L), d)


def fresnel(cosi, n1, n2):
    cosi = abs(cosi)
    eta = n1 / n2
    s2 = eta * eta * (1.0 - cosi * cosi)
    if s2 >= 1.0:
        return 1.0
    ct = math.sqrt(1.0 - s2)
    rs = (n1 * cosi - n2 * ct) / (n1 * cosi + n2 * ct)
    rp = (n2 * cosi - n1 * ct) / (n2 * cosi + n1 * ct)
    return 0.5 * (rs * rs + rp * rp)


def coating_reflectance(cosi, n1, n2, cn, d_nm, lam):
    s2c = (n1 / cn) ** 2 * (1.0 - cosi * cosi)
    if s2c >= 1.0:
        return fresnel(cosi, n1, n2)
    cc = math.sqrt(1.0 - s2c)
    delta = 2.0 * math.pi * cn * d_nm * cc / lam
    r01 = (n1 * cosi - cn * cc) / (n1 * cosi + cn * cc)
    s22 = (cn / n2) ** 2 * (1.0 - cc * cc)
    if s22 >= 1.0:
        return fresnel(cosi, n1, n2)
    c2 = math.sqrt(1.0 - s22)
    r12 = (cn * cc - n2 * c2) / (cn * cc + n2 * c2)
    c2d = math.cos(2.0 * delta)
    num = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * c2d
    den = 1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * c2d
    return min(max(num / den, 0.0), 1.0)


def surface_R(coat, cosi, n1, n2, lam):
    model, layers, tint, strength = coat
    if model == "artist":
        inv = 1.0 / (2.0 * 65.0 * 65.0)
        br = math.exp(-(lam - 650.0) ** 2 * inv); bg = math.exp(-(lam - 550.0) ** 2 * inv)
        bb = math.exp(-(lam - 450.0) ** 2 * inv)
        return min(max(strength * (tint[0] * br + tint[1] * bg + tint[2] * bb) / (br + bg + bb), 0.0), 1.0)
    if model == "simple" and layers > 0:
        cosi = abs(cosi)
        R = coating_reflectance(cosi, n1, n2, 1.38, 550.0 / (4.0 * 1.38), lam)
        for _ in range(1, layers):
            R *= 0.25
        return min(max(R, 0.0), 1.0)
    return fresnel(cosi, n1, n2)


def iris_ok(x, y, semi, blades, rot, clear):
    r = math.hypot(x, y)
    if blades >= 3:
        seg = 2.0 * math.pi / blades
        a = math.atan2(y, x) - rot          # engine check_aperture(): a vertex at rot
        a = a - seg * math.floor(a / seg) - 0.5 * seg
        ok = r * math.cos(a) <= semi * math.cos(0.5 * seg)
        return ok and (clear <= 0.0 or r <= clear)
    return r <= semi


def trace(lens, q, p, li, ux, uy, tx, ty, clip=True, iris=None):
    """One ray. q < 0 = the direct path. iris = (semi, blades, rot, clear) at the
    stop; None = the file's round stop. Returns (x_mm, y_mm, weight) or None."""
    dz = math.sqrt(max(1.0 - tx * tx - ty * ty, 1e-12))
    S = lens.surf
    if clip and math.hypot(ux, uy) > S[0]["semi_aperture"]:
        return None
    p0 = (ux - tx / dz * 12.0, uy - ty / dz * 12.0, S[0]["z"] - 12.0)
    d = (tx, ty, dz)
    w = 1.0
    lam = lens.lambdas[li]
    forms = lens.forms
    for k, kind in sequence(lens.N, q, p):
        r = intersect(S[k], forms[k], p0, d)
        if r is None:
            return None
        h, nrm, _ = r
        if clip:
            if k == lens.stop:
                semi, blades, rot, clear = iris if iris else (S[k]["semi_aperture"], 0, 0.0, 0.0)
                if not iris_ok(h[0], h[1], semi, blades, rot, clear):
                    return None
            elif math.hypot(h[0], h[1]) > S[k]["semi_aperture"]:
                return None
        n1 = lens.n[k - 1][li] if k > 0 else 1.0
        n2 = lens.n[k][li]
        back = d[2] < 0.0
        na, nb = (n2, n1) if back else (n1, n2)
        cosi = -(nrm[0] * d[0] + nrm[1] * d[1] + nrm[2] * d[2])
        if kind == 1:
            d = (d[0] + 2 * cosi * nrm[0], d[1] + 2 * cosi * nrm[1], d[2] + 2 * cosi * nrm[2])
            w *= surface_R(S[k]["coating"], abs(cosi), na, nb, lam)
        else:
            eta = na / nb
            kk = 1.0 - eta * eta * (1.0 - cosi * cosi)
            if kk < 0.0:
                return None
            f = eta * cosi - math.sqrt(kk)
            o = (eta * d[0] + f * nrm[0], eta * d[1] + f * nrm[1], eta * d[2] + f * nrm[2])
            L = math.sqrt(o[0] ** 2 + o[1] ** 2 + o[2] ** 2)
            d = (o[0] / L, o[1] / L, o[2] / L)
            w *= 1.0 - surface_R(S[k]["coating"], abs(cosi), na, nb, lam)
        p0 = h
    if abs(d[2]) < 1e-15:
        return None
    t = -p0[2] / d[2]
    if not (t > 0.0):
        return None
    return (p0[0] + t * d[0], p0[1] + t * d[1], w)


# ---------------------------------------------------------------------------
# Iris for an f-number (the blades close into the round wide-open stop)
# ---------------------------------------------------------------------------

def open_area(R0, Rh, blades):
    if blades < 3:
        return math.pi * min(R0, Rh) ** 2
    r_in = Rh * math.cos(math.pi / blades)
    if R0 <= r_in:
        return math.pi * R0 * R0
    if R0 >= Rh:
        return 0.5 * blades * Rh * Rh * math.sin(2 * math.pi / blades)
    seg = R0 * R0 * math.acos(r_in / R0) - r_in * math.sqrt(R0 * R0 - r_in * r_in)
    return math.pi * R0 * R0 - blades * seg


def iris_radius(R0, fno_open, fno, blades):
    """Corner radius of the iris that gives f/fno, closing into the round stop R0."""
    fno = max(fno, fno_open)
    target = math.pi * (R0 * fno_open / fno) ** 2
    if blades < 3:
        return R0 * fno_open / fno
    hi = R0 / math.cos(math.pi / blades)
    if target >= math.pi * R0 * R0 - 1e-12:
        return hi
    lo = 1e-6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if open_area(R0, mid, blades) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Ghost ranking (for a custom lens; presets carry theirs)
# ---------------------------------------------------------------------------

def effective_pupil(lens, tx, ty, li, n=24):
    R0 = lens.surf[0]["semi_aperture"]
    xs, ys = [], []
    for i in range(n):
        for j in range(n):
            u = -R0 + 2 * R0 * (i + 0.5) / n
            v = -R0 + 2 * R0 * (j + 0.5) / n
            if trace(lens, -1, -1, li, u, v, tx, ty) is not None:
                xs.append(u); ys.append(v)
    if not xs:
        return 0.0, 0.0, R0
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    rad = 0.5 * max(max(xs) - min(xs), max(ys) - min(ys)) + 2 * R0 / n
    return cx, cy, rad


def rank_pairs(lens, half_x, half_y, angles, grid=12, progress=None):
    """[((q, p), energy), ...] strongest first: the energy each ghost path puts
    on the sensor, from a grid over the effective pupil at the middle
    wavelength (tools/rank_pairs.rank)."""
    keys = [k for k in range(lens.N) if k != lens.stop]
    pairs = [(q, p) for i, q in enumerate(keys) for p in keys[i + 1:]]
    li = len(lens.lambdas) // 2
    E = {}
    total = len(angles) * len(pairs)
    done = 0
    for (txd, tyd) in angles:
        tx, ty = math.sin(math.radians(txd)), math.sin(math.radians(tyd))
        cx, cy, rad = effective_pupil(lens, tx, ty, li)
        pts = []
        for i in range(grid):
            for j in range(grid):
                u = -1.0 + 2.0 * (i + 0.5) / grid
                v = -1.0 + 2.0 * (j + 0.5) / grid
                if u * u + v * v <= 1.0:
                    pts.append((cx + 1.05 * rad * u, cy + 1.05 * rad * v))
        for qp in pairs:
            e = 0.0
            for (u, v) in pts:
                r = trace(lens, qp[0], qp[1], li, u, v, tx, ty)
                if r is not None and abs(r[0]) <= half_x and abs(r[1]) <= half_y and r[2] > 0:
                    e += r[2]
            if e > 0:
                E[qp] = E.get(qp, 0.0) + e
            done += 1
            if progress and done % 50 == 0:
                if progress(done, total):
                    raise KeyboardInterrupt("cancelled")
    return sorted(E.items(), key=lambda kv: -kv[1])


def select(ranked, frac=0.995, cap=96):
    tot = sum(v for _, v in ranked)
    keep, acc = [], 0.0
    for k, v in ranked:
        if len(keep) >= cap:
            break
        keep.append(k); acc += v
        if acc >= frac * tot:
            break
    return keep, (acc / tot if tot else 0.0)


def load(path_or_text):
    if path_or_text.lstrip().startswith("{"):
        return json.loads(path_or_text)
    with open(path_or_text) as f:
        return json.load(f)
