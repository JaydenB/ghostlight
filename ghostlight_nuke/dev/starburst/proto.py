"""Starburst prototype: the light's own image through the real lens, on axis (one PSF for the whole frame).

    PSF(lambda) = |FFT( A(x, y) exp(2 pi i W_lambda(r) / lambda) )|^2

A: the aperture as the light sees it on axis -- the round stop with the blade polygon intruding by area (GhostLight's
   solveIris, clear stop on), times the starburst's own obstacles (dust specks; an obstacle image laid over the open stop,
   so stopping down crops it as obstacles on the glass would be).
W: the lens's on-axis wavefront error at that wavelength, from real rays through the prescription (rt.py): the transverse
   error e(r) at the sensor integrates to W(r) = -(1/f) int e dr. Wide open it spreads the core into a glow; stopped down
   it fades and the blades' edges take over (the rays).
The FFT covers the near field at a modest size; past it, power-law tails per direction carry on (round wide open, along
the rays stopped down), so there is no square edge and no huge transform. The core is kept: it is the light's image.

    python3 dev/starburst/proto.py <out.png>
"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools" / "helios_suite"))
sys.path.insert(0, str(ROOT / "tools"))
import rt, lensio as IO          # noqa: E402
import coating_lab as CL         # noqa: E402

BANDS = np.array([440.0, 490.0, 540.0, 590.0, 640.0, 690.0])


def band_rgb():
    """linear Rec.709 weight of each band for an equal-energy light (bands = equal slices of 415..715 nm)"""
    lam = np.arange(415.0, 716.0, 1.0)
    xb, yb, zb = CL.cie_xyz_bar(lam)
    M = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
    out = []
    edges = np.linspace(415, 715, len(BANDS) + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lam >= a) & (lam < b)
        out.append(M @ np.array([xb[m].sum(), yb[m].sum(), zb[m].sum()]))
    out = np.array(out)
    return out / out.sum(0)                    # each RGB channel sums to 1 over the bands (white light stays white)


def wavefront(sysm, fno, lam_nm, n=96):
    """W(r) in mm over the entrance pupil radius r (0..r_ep), on axis, at the sensor as the file has it"""
    par = rt.paraxial(sysm)
    f = par["efl"]
    s = np.linspace(0.0, 1.0, n)
    img, ok, _ = rt.trace_rays(sysm, fno, np.zeros(n), np.zeros(n), s, np.zeros(n, np.int32), waves=(lam_nm,))
    eps = np.where(ok, img[:, 1], np.nan)
    eps = np.nan_to_num(eps, nan=eps[np.isfinite(eps)][-1] if np.isfinite(eps).any() else 0.0)
    rep = f / fno / 2.0
    r = s * rep
    W = -np.concatenate([[0.0], np.cumsum(0.5 * (eps[1:] + eps[:-1]) * np.diff(r))]) / f
    return r, W


def open_area(Rc, R, blades):
    """area of (circle Rc) n (regular polygon, circumradius R), numerically"""
    ang = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    a = np.pi / blades
    rp = R * np.cos(a) / np.cos(((ang % (2 * a)) - a))          # polygon radius by angle (flat side at angle 0 + a)
    return 0.5 * np.sum(np.minimum(rp, Rc) ** 2) * (2 * np.pi / len(ang))


def iris_radius(Rc, fno_open, fno, blades):
    target = np.pi * (Rc * fno_open / fno) ** 2
    hi = Rc / math.cos(math.pi / blades)
    if target >= np.pi * Rc * Rc * 0.999999:
        return hi
    lo = 1e-6
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if open_area(Rc, mid, blades) < target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


SIGMA = 1.5                     # the pupil's edges are Gaussian-soft over this many cells: band-limited, so nothing wraps


def _phi(x):
    from scipy.special import ndtr
    return ndtr(x)


def aperture(n, half, Rc, R, blades, rot_deg=0.0, dust=0.0, seed=0, obstacle=None, ob_strength=1.0):
    """amplitude raster n x n over [-half, half]^2 (EP mm), band-limited: coverage = Phi(signed distance / sigma)"""
    cell = 2 * half / n
    s = SIGMA * cell
    g = (np.arange(n) + 0.5) / n * 2 * half - half
    X, Y = np.meshgrid(g, g)
    rr = np.hypot(X, Y)
    d = Rc - rr                                                    # the round stop
    if R < Rc / math.cos(math.pi / blades) * 0.9999:               # blades inside the stop: the polygon's own edges
        th = np.arctan2(Y, X) - math.radians(rot_deg)
        a = math.pi / blades
        k = np.round((th - a) / (2 * a))                           # the nearest side's normal
        nx = np.cos(2 * a * k + a + math.radians(rot_deg)); ny = np.sin(2 * a * k + a + math.radians(rot_deg))
        dp = R * math.cos(a) - (X * nx + Y * ny)
        d = np.minimum(d, dp)
    A = _phi(d / s)
    if dust > 0:
        rng = np.random.default_rng(seed)
        kk = int(30 + 170 * dust)
        T = np.ones_like(A)
        for _ in range(kk):
            r = Rc * math.sqrt(rng.random()); t = 2 * math.pi * rng.random(); z = rng.random() ** 3
            rad = Rc * (0.0015 + 0.014 * z) * math.sqrt(min(1.0, dust + 0.15)); o = 0.45 + 0.5 * rng.random()
            dd = np.hypot(X - r * math.cos(t), Y - r * math.sin(t))
            T *= 1 - o * _phi((rad - dd) / s)
        A = A * T
    if obstacle is not None:                                     # laid over the OPEN stop (2 Rc across), prefiltered
        h, w = obstacle.shape
        sig_img = s / (2 * Rc / w)
        ob = ndi.gaussian_filter(obstacle, sig_img) if sig_img > 0.3 else obstacle
        u = (X / (2 * Rc) + 0.5) * (w - 1); v = (0.5 - Y / (2 * Rc)) * (h - 1)
        o = ndi.map_coordinates(ob, [v, u], order=1, mode="nearest")
        A = A * (1 - ob_strength * (1 - o))
    return A


FMAX = 0.22                      # read the table to this many cycles per cell; the Gaussian edge is undone there


def psf_cells(A, W_of_r, half, lam_nm):
    """|FFT|^2, shifted, summing to 1, with the soft edge's envelope undone out to FMAX"""
    n = A.shape[0]
    g = (np.arange(n) + 0.5) / n * 2 * half - half
    X, Y = np.meshgrid(g, g)
    r_ep, W = W_of_r
    phase = np.interp(np.hypot(X, Y), r_ep, W, right=W[-1]) / (lam_nm * 1e-6)
    field = A * np.exp(2j * np.pi * phase)
    P = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))) ** 2
    P /= P.sum()
    f = (np.arange(n) - n // 2) / n
    FX, FY = np.meshgrid(f, f)
    f2 = FX ** 2 + FY ** 2
    P = np.where(f2 <= FMAX ** 2, P * np.exp(4 * np.pi ** 2 * SIGMA ** 2 * f2), 0.0)
    return P


def tail_model(P, nb=2048, ray_angles=None):
    """past the table: a smooth baseline per direction (the round glow, ~1/r^3) and the rays as lines of constant width
    (~1/r^2), measured in two annuli just inside the reach. Returns (r1, r2, baseline a2, power p, rays [(angle, peak at
    r2, sigma in cells, power)]) -- all in cells"""
    n = P.shape[0]; c = n // 2
    pc = np.linspace(-np.pi, np.pi, nb, endpoint=False)
    def annulus(f0, f1):
        rs = np.linspace(f0, f1, 10) * n
        v = np.mean([ndi.map_coordinates(P, [c + 0.5 + r * np.sin(pc), c + 0.5 + r * np.cos(pc)], order=1) for r in rs], 0)
        return v, 0.5 * (f0 + f1) * n
    a1, r1 = annulus(0.62 * FMAX, 0.72 * FMAX)
    a2, r2 = annulus(0.86 * FMAX, 0.96 * FMAX)
    # baseline: a wide minimum filter then a smoothing, in angle (rays stand on it)
    w = max(3, nb // 90)
    b1 = ndi.uniform_filter1d(ndi.minimum_filter1d(a1, w, mode="wrap"), w, mode="wrap")
    b2 = ndi.uniform_filter1d(ndi.minimum_filter1d(a2, w, mode="wrap"), w, mode="wrap")
    p = np.full(nb, 3.0)                       # the round part: edge diffraction, 1 / r^3
    # rays: local maxima well above the baseline
    rays = []
    ex = a2 - b2
    cand = []
    for i in range(nb):
        if ex[i] > 2.0 * b2[i] and ex[i] >= ex[i - 1] and ex[i] >= ex[(i + 1) % nb]:
            # width: half maximum either side, in angle, then in cells at r2
            half = 0.5 * ex[i]; j0 = i; j1 = i
            while ex[j0 % nb] > half and i - j0 < nb // 8: j0 -= 1
            while ex[j1 % nb] > half and j1 - i < nb // 8: j1 += 1
            fwhm_cells = (j1 - j0) * (2 * np.pi / nb) * r2
            e1 = (a1 - b1)[i]
            pr = 2.0                              # a straight edge's ray: 1 / r^2
            cand.append((ex[i], i, (pc[i], ex[i], max(0.5, fwhm_cells / 2.355), pr), j1 - j0))
    taken = np.zeros(nb, bool)                     # strongest first; a ray owns its full width (no doubled rays)
    for ampv, i, ray, wbins in sorted(cand, key=lambda c: -c[0]):
        if taken[i]: continue
        rays.append(ray)
        for j in range(i - wbins, i + wbins + 1): taken[j % nb] = True
    if ray_angles is not None:                     # the rays as found at green: this band's level and width along them
        own = rays; rays = []
        for ang, sig_g in ray_angles:
            i = int(round((ang + np.pi) / (2 * np.pi) * nb)) % nb
            amp = max(0.0, float(ex[i])); sig = sig_g
            for a_, am_, s_, p_ in own:
                if abs(((a_ - ang + np.pi) % (2 * np.pi)) - np.pi) < 2 * np.pi / nb * 3: sig = s_
            rays.append((ang, amp, sig, 2.0))
    return r1, r2, b2, p, rays, pc


def to_pixels(P, cell_mm, px_mm, out_half, reach_px=None, ray_angles=None):
    """the cell table integrated over pixels of px_mm, (2 out_half + 1)^2, centred; past the reach the tail model"""
    n = P.shape[0]
    c = n // 2
    sat = np.zeros((n + 1, n + 1)); sat[1:, 1:] = P.cumsum(0).cumsum(1)
    k = px_mm / cell_mm                                            # cells per pixel
    m = 2 * out_half + 1
    e = (np.arange(m + 1) - out_half - 0.5) * k + c + 0.5
    E = np.clip(e, 0, n)
    S = lambda yy, xx: ndi.map_coordinates(sat, [yy, xx], order=1, mode="nearest")
    YY0, XX0 = np.meshgrid(E[:-1], E[:-1], indexing="ij"); YY1, XX1 = np.meshgrid(E[1:], E[1:], indexing="ij")
    img = S(YY1, XX1) - S(YY0, XX1) - S(YY1, XX0) + S(YY0, XX0)
    r1, r2, b2, p, rays, pc = tail_model(P, ray_angles=ray_angles)
    nb = len(pc)
    yy, xx = np.mgrid[-out_half:out_half + 1, -out_half:out_half + 1]
    X = xx * k; Y = yy * k                                         # cells
    rc = np.hypot(X, Y); phi = np.arctan2(Y, X)
    bi = ((phi + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    tail = b2[bi] * (r2 / np.maximum(rc, 1e-9)) ** p[bi]
    for ang, amp, sig, pr in rays:
        along = X * math.cos(ang) + Y * math.sin(ang)
        perp = -X * math.sin(ang) + Y * math.cos(ang)
        tail = tail + np.where(along > 0, amp * (r2 / np.maximum(along, 1e-9)) ** pr * np.exp(-0.5 * (perp / sig) ** 2), 0.0)
    tail = tail * k * k                                            # per cell -> per pixel
    R = FMAX * n if reach_px is None else reach_px * k       # where every band hands over (cells)
    w = np.clip((rc - 0.80 * R) / (0.15 * R), 0, 1)
    return (1 - w) * img + w * tail


def starburst(lens_doc, fno, blades=6, px_mm=36.0 / 2048, out_half=256, n=1024, dust=0.0, obstacle=None, ob_strength=1.0,
              light_px=0.0, aberrations=True, rot=0.0):
    sysm = IO.from_doc(lens_doc)
    for q in sysm:
        q.pop("sa", None)
    par = rt.paraxial(sysm)
    f = par["efl"]
    fno_open = lens_doc["metadata"].get("nominal_f_number", 2.0)
    fno = max(fno, fno_open)
    Rc = f / fno_open / 2.0                                      # the round stop, as the entrance pupil (mm)
    R = iris_radius(Rc, fno_open, fno, blades)
    r_iris = min(Rc, R)
    half = 1.15 * r_iris
    A = aperture(n, half, Rc, R, blades, rot, dust, 0, obstacle, ob_strength)
    rgbw = band_rgb()
    out = np.zeros((2 * out_half + 1, 2 * out_half + 1, 3))
    # focused as a photographer would: the defocus that makes green sharpest (least rms wavefront), for every wavelength
    rG, WG = wavefront(sysm, fno, 550.0)
    wts = rG                                                       # area weight r dr
    Bm = np.stack([np.ones_like(rG), rG ** 2], 1) * np.sqrt(wts)[:, None]
    coef = np.linalg.lstsq(Bm, WG * np.sqrt(wts), rcond=None)[0]
    reach = min(FMAX * n / (px_mm / (lam * 1e-6 * f / (2 * half))) for lam in BANDS)   # the shortest band's reach, px
    # the rays' directions, once, at green
    Wg = (rG, WG - coef[1] * rG ** 2) if aberrations else (np.array([0, 1e9]), np.array([0.0, 0.0]))
    _, _, _, _, rays_g, _ = tail_model(psf_cells(A, Wg, half, 550.0))
    ray_angles = [(a_, s_) for a_, am_, s_, p_ in rays_g]
    for b, lam in enumerate(BANDS):
        if aberrations:
            r_, W_ = wavefront(sysm, fno, lam); Wr = (r_, W_ - coef[1] * r_ ** 2)
        else:
            Wr = (np.array([0, 1e9]), np.array([0.0, 0.0]))
        P = psf_cells(A, Wr, half, lam)
        cell = lam * 1e-6 * f / (2 * half)
        img = to_pixels(P, cell, px_mm, out_half, reach, ray_angles)
        out += img[..., None] * rgbw[b][None, None, :]
    if light_px > 0.75:
        m = int(math.ceil(light_px)) + 1
        yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
        D = np.clip(light_px - np.hypot(xx, yy) + 0.5, 0, 1); D /= D.sum()
        from scipy.signal import fftconvolve
        out = np.stack([fftconvolve(out[..., c], D, mode="same") for c in range(3)], -1)
    return np.maximum(out, 0)


def enc(x):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.018, 4.5 * x, 1.099 * x ** 0.45 - 0.099)


if __name__ == "__main__":
    out = sys.argv[1]
    doc = json.load(open(ROOT / "lenses/generated/Helios_44-2_58mm_f-2_A_uncoated.lens"))
    E = 1e5 * 0.02          # the light's energy against display white (a sun-bright light on a ~ -6 stop exposure)
    rows = []
    for light_px in (0.0, 6.0):
        tiles = []
        for fno in (2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0):
            img = starburst(doc, fno, blades=6, light_px=light_px)
            t = (enc(img * E) * 255).astype(np.uint8)
            im = Image.fromarray(t).resize((256, 256), Image.LANCZOS)
            from PIL import ImageDraw
            d = ImageDraw.Draw(im); d.text((6, 4), "f/%g%s" % (fno, ", light 12 px" if light_px else ""), fill=(220, 220, 220))
            tiles.append(np.asarray(im))
            print("f/%g done" % fno, flush=True)
        rows.append(np.concatenate(tiles, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out)
