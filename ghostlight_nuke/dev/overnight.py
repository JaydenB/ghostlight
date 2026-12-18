"""Overnight per-pixel flare tests: every candidate setting against the exact answer.

For each shot (a plate + a lens + an f-stop) it renders the REFERENCE once -- every source pixel its own light, full rays and
resolution, no grouping (the node's "every pixel (reference)") -- then every candidate, and scores each against it:

    light       the candidate's total ghost light over the reference's (1 = nothing lost or invented)
    rel L1      sum |candidate - reference| / sum reference, on the ghost layer, linear light
    PSNR        on the displayed ghost layer (exposure-matched, sRGB-ish gamma), dB
    corr        correlation of the ghost layers
    seconds     the candidate's frame time

Results go to <out>/results.csv, plus a strip per candidate (reference | candidate | 4x the difference) to look at in the morning.

    python3 dev/overnight.py --render build-linux/ghostlight_render --plate shot.exr --out overnight/ [--lens 0] [--fno 4]
                             [--mask alpha] [--threshold 1] [--exposure 0] [--res 2k|4k|native] [--only reference,sources]

Plates: .exr (needs OpenEXR or imageio), .npy (H x W x 3 or 4) or .f32 (raw, with --size WxH). The alpha (or --mask channel)
multiplies the RGB, as the node's mask channel does. Without --plate a synthetic night street is used.

Build ghostlight_render on Linux with CUDA:   cmake -S . -B build-linux -DGHOSTLIGHT_TOOLS=ON -DGHOSTLIGHT_TOOLS_ONLY=ON && cmake --build build-linux -j
(on a Mac, ./build.sh makes build/node_cli, the same program).
Add a candidate by appending to CANDIDATES below: a name and the ghostlight_render options it changes.
"""
import argparse, csv, os, subprocess, sys, time
from pathlib import Path
import numpy as np

# name -> ghostlight_render options. The reference is "reference=1". Every candidate uses the same lens, iris, plate.
CANDIDATES = [
    ("anchors 4", "anchors=4"),
    ("anchors 8", "anchors=8"),
    ("anchors 16", "anchors=16"),
    ("anchors 32", "anchors=32"),
    ("anchors 8, no hot lights", "anchors=8 hot=0"),
    ("anchors 16, no hot lights", "anchors=16 hot=0"),
    ("anchors 8, hot 80%", "anchors=8 hot=0.8"),
    ("sources 64", "sources=64"),
    ("sources 256", "sources=256"),
    ("sources 1024", "sources=1024"),
    ("sources 4096", "sources=4096"),
    ("sources 16384", "sources=16384"),
    ("sources 256, fast preview", "sources=256 preview=1"),
    ("fastest preview", "preview=2"),
    ("sources 1024, rays 80", "sources=1024 rays=80"),
    ("sources 1024, 8 wavelengths", "sources=1024 nL=8"),
]
SIZES = {"2k": (2048, 1080), "4k": (4096, 2160), "hd": (1920, 1080), "half": (960, 540), "quarter": (480, 270)}


def load_plate(path, size=None, mask="alpha"):
    p = Path(path)
    if p.suffix == ".npy":
        a = np.load(p).astype(np.float32)
    elif p.suffix == ".f32":
        w, h = size
        a = np.fromfile(p, np.float32).reshape(h, w, -1)
    else:
        try:
            import imageio.v3 as iio
            a = iio.imread(p).astype(np.float32)
        except Exception:
            import OpenEXR, Imath
            f = OpenEXR.InputFile(str(p)); dw = f.header()["dataWindow"]; w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            chans = [c for c in "RGBA" if c in f.header()["channels"]]
            a = np.stack([np.frombuffer(f.channel(c, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(h, w) for c in chans], -1)
    rgb = a[..., :3]
    if mask == "alpha" and a.shape[-1] > 3:
        rgb = rgb * np.clip(a[..., 3:4], 0, None)
    return np.ascontiguousarray(rgb[::-1])                 # the renderer's rows run up, as Nuke's


def street(w, h, seed=4):
    rng = np.random.default_rng(seed); im = np.zeros((h, w, 3), np.float32); y, x = np.mgrid[0:h, 0:w]
    s = w / 1920.0
    def lamp(cx, cy, r, c): im[np.hypot(x - cx * s, y - cy * s) < r * s] = c
    for i in range(26): lamp(120 + 68 * i, 620 + 90 * np.sin(i * .5), 2.5 + rng.random() * 2, np.array([1, .72 + .2 * rng.random(), .35 + .4 * rng.random()]) * rng.uniform(20, 80))
    lamp(1250, 300, 9, np.array([1, .95, .9]) * 300); lamp(1330, 300, 9, np.array([1, .95, .9]) * 300)
    im[int(820 * s):int(825 * s), int(300 * s):int(760 * s)] = [60, 4, 12]; im[int(880 * s):int(884 * s), int(1100 * s):int(1500 * s)] = [3, 25, 60]
    return im[::-1].copy()


def skyline(w, h, seed=7):
    """A dusk city: a bright sky band, a low sun, and thousands of lit windows -- many bright pixels, where grouping struggles."""
    rng = np.random.default_rng(seed); im = np.zeros((h, w, 3), np.float32); y, x = np.mgrid[0:h, 0:w]; s = w / 1920.0
    sky = np.clip(1 - y / (0.45 * h), 0, 1) ** 2                                   # rows run down here; flipped at the end
    im += sky[..., None] * np.array([2.2, 1.5, 1.1], np.float32)
    im[np.hypot(x - 0.72 * w, y - 0.30 * h) < 10 * s] = [400, 330, 250]           # the sun, low
    top = (0.42 + 0.12 * np.sin(x / w * 23) * np.sin(x / w * 7)) * h
    bld = y > top
    im[bld] = 0
    for _ in range(int(2600 * s * s)):                                              # lit windows
        cx, cy = rng.integers(0, w), rng.integers(int(0.45 * h), h)
        if not bld[cy, cx]: continue
        ww, hh = max(1, int(rng.integers(2, 6) * s)), max(1, int(rng.integers(2, 5) * s))
        im[cy:cy + hh, cx:cx + ww] = np.array([1.0, 0.8 + 0.2 * rng.random(), 0.45 + 0.4 * rng.random()]) * rng.uniform(3, 14)
    return im[::-1].copy()


def render(exe, src, out, w, h, opts, base):
    args = [str(exe), str(base["lens"]), str(out), "W=%d" % w, "H=%d" % h, "src=%s" % src, "fno=%g" % base["fno"], "blades=%d" % base["blades"],
            "threshold=%g" % base["threshold"], "exposure=%g" % base["exposure"], "spikes=0", "addsrc=0"] + base["extra"].split() + opts.split()
    t = time.time()
    r = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, GL_LAYERS=str(out)[:-4]))
    dt = time.time() - t
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    g = Path(str(out)[:-4] + "_ghosts.f32")
    return np.fromfile(g, np.float32).reshape(h, w, 3), dt


def score(ref, img):
    e = img.sum() / max(ref.sum(), 1e-30)
    l1 = np.abs(img - ref).sum() / max(ref.sum(), 1e-30)
    k = 1.0 / max(np.percentile(ref, 99.9), 1e-12)                 # display both at the reference's exposure
    d = lambda a: np.clip(a * k, 0, 1) ** (1 / 2.2)
    mse = np.mean((d(img) - d(ref)) ** 2)
    psnr = 10 * np.log10(1 / max(mse, 1e-12))
    corr = np.corrcoef(ref.ravel(), img.ravel())[0, 1]
    return e, l1, psnr, corr


def strip(ref, img, path):
    from PIL import Image
    k = 1.0 / max(np.percentile(ref, 99.9), 1e-12)
    d = lambda a: (np.clip(a * k, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[::-1]
    diff = (np.clip(np.abs(img - ref) * k * 4, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[::-1]
    im = Image.fromarray(np.hstack([d(ref), d(img), diff]))
    im.thumbnail((3 * 960, 540)); im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--plate"); ap.add_argument("--size"); ap.add_argument("--mask", default="alpha")
    ap.add_argument("--lens", type=int, default=0); ap.add_argument("--fno", type=float, default=4); ap.add_argument("--blades", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=1); ap.add_argument("--exposure", type=float, default=3)
    ap.add_argument("--res", default="native"); ap.add_argument("--only", default="")
    ap.add_argument("--extra", default="", help="options for every render, reference included (e.g. \"nL=8 rays=120\")")
    ap.add_argument("--scene", default="street", help="without --plate: street or skyline")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.plate:
        src = load_plate(a.plate, tuple(int(v) for v in a.size.split("x")) if a.size else None, a.mask)
    else:
        w, h = SIZES.get(a.res, (1920, 1080)); src = street(w, h) if a.scene == "street" else skyline(w, h)
    if a.res in SIZES and src.shape[:2] != SIZES[a.res][::-1]:
        from PIL import Image
        w, h = SIZES[a.res]
        src = np.stack([np.asarray(Image.fromarray(src[..., c]).resize((w, h), Image.BOX)) for c in range(3)], -1).astype(np.float32)
    h, w = src.shape[:2]
    sp = out / "source.f32"; np.ascontiguousarray(src, np.float32).tofile(sp)
    base = dict(lens=a.lens, fno=a.fno, blades=a.blades, threshold=a.threshold, exposure=a.exposure, extra=a.extra)
    only = [s for s in a.only.split(",") if s]
    refp = out / "reference.f32"
    if refp.exists() and Path(str(refp)[:-4] + "_ghosts.f32").exists():
        ref = np.fromfile(Path(str(refp)[:-4] + "_ghosts.f32"), np.float32).reshape(h, w, 3); tref = float((out / "reference.seconds").read_text())
        print("reference: reused (%.0f s)" % tref, flush=True)
    else:
        print("reference: every source pixel its own light (this is the long one)...", flush=True)
        ref, tref = render(a.render, sp, refp, w, h, "reference=1", base)
        (out / "reference.seconds").write_text("%.1f" % tref)
        print("reference: %.0f s" % tref, flush=True)
    rows = [("reference", "reference=1", 1.0, 0.0, float("inf"), 1.0, tref)]
    for name, opts in CANDIDATES:
        if only and not any(o in name for o in only):
            continue
        tag = name.replace(" ", "_").replace(",", "")
        img, dt = render(a.render, sp, out / (tag + ".f32"), w, h, opts, base)
        e, l1, psnr, corr = score(ref, img)
        rows.append((name, opts, e, l1, psnr, corr, dt))
        strip(ref, img, out / (tag + ".png"))
        print("%-32s light %.4f  rel L1 %.4f  PSNR %5.1f dB  corr %.5f  %7.1f s  (%.0fx faster)" % (name, e, l1, psnr, corr, dt, tref / max(dt, 1e-3)), flush=True)
        with open(out / "results.csv", "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["candidate", "options", "light", "rel_L1", "PSNR_dB", "corr", "seconds"]); wr.writerows(rows)
    print("results:", out / "results.csv")


if __name__ == "__main__":
    main()
