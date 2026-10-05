"""Warp grid: where an N x N lattice of requested source positions really lands.

For every request on a regular grid over the frame (source_x, source_y in
[0, 1]) we solve the angle, then trace where that angle actually puts the
beam.  Drawn as two lattices -- the requested grid and the landed grid -- the
map's errors become visible as a distorted mesh: a smooth map leaves the red
lattice on top of the black one, a pop tears it.

The landing used is the high-resolution reference probe (independent of the
solve's 17-cell probe, so it shows the probe's own bias too), falling back to
``_source_map_landing`` when the reference is disabled.  A request whose
solved angle delivers no light (outside the image circle) has no landing and
is recorded as NaN.

Computed as its own worker stage so it can be added to an existing run
(``run_scrub_audit.py --from-raw DIR``) without redoing the sweep.
"""
import math
import pathlib
import time
from dataclasses import asdict

import numpy as np

from . import ensure_paths
from .sweep import BRANCH_CODE, STATUS, infer_branch, accept_mm

ensure_paths()

FIELDS = ["sx", "sy", "ax", "ay", "status", "branch", "screen_x", "screen_y",
          "land_x", "land_y", "ref_x", "ref_y"]


def warp_path(raw_dir, lens_id, sensor_slug):
    return pathlib.Path(raw_dir) / f"{lens_id}__{sensor_slug}__warp.npz"


def run_warp_task(task):
    """task = (lens_entry_dict, man_dict, cfg_dict, raw_dir) -> path."""
    import ghostlight
    from .config import AuditConfig

    entry, man, cfg_d, raw_dir = task
    cfg = AuditConfig(**cfg_d)
    t0 = time.perf_counter()
    lens = ghostlight.OpticalSystem.load(entry["path"])
    calib = lens.calibration()
    hw, hh = man["half_w"], man["half_h"]
    acc = accept_mm(hw, hh)
    ref = None
    if cfg.warp_ref:
        from .ref_probe import RefProbe
        ref = RefProbe(lens, cfg.ref_coarse, cfg.ref_fine)

    g = np.linspace(0.0, 1.0, cfg.warp_n)
    rows = []
    for sy in g:
        for sx in g:
            d = ghostlight._ghostlight._solve_source_map(lens, calib, float(sx), float(sy), hw, hh)
            ax, ay = d["angle_x"], d["angle_y"]
            land = ghostlight._ghostlight._source_map_landing(lens, calib, ax, ay)
            lx, ly = land if land is not None else (math.nan, math.nan)
            rx = ry = math.nan
            if ref is not None:
                r = ref.landing(ax, ay)
                if r is not None:
                    rx, ry = r[0], r[1]
            rows.append([sx, sy, ax, ay, STATUS[d["status"]], infer_branch(d, acc),
                         d["screen_x"], d["screen_y"], lx, ly, rx, ry])
    a = np.array(rows, dtype=np.float64)
    n = len(g)
    out = {f: a[:, j].reshape(n, n) for j, f in enumerate(FIELDS)}     # [row=sy, col=sx]
    p = warp_path(raw_dir, entry["id"], man["sensor_slug"])
    np.savez_compressed(p, **out)
    return dict(lens=man["lens"], sensor=man["sensor"], path=str(p),
                seconds=time.perf_counter() - t0)


def run_all(cfg, manifests, entries_meta, raw_dir, log=print, only_missing=True):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    tasks = []
    for man in manifests:
        if only_missing and warp_path(raw_dir, man["lens"], man["sensor_slug"]).exists():
            continue
        meta = entries_meta[man["lens"]]
        entry = dict(id=man["lens"], path=meta["path"])
        tasks.append((entry, man, asdict(cfg), str(raw_dir)))
    if not tasks:
        return
    log(f"   warp grids: {len(tasks)} pairs, {cfg.warp_n}x{cfg.warp_n}, "
        f"reference probe {'on' if cfg.warp_ref else 'off'}")
    t0 = time.perf_counter()
    if cfg.workers <= 1:
        for t in tasks:
            run_warp_task(t)
        return
    with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
        futs = [ex.submit(run_warp_task, t) for t in tasks]
        for k, f in enumerate(as_completed(futs)):
            try:
                f.result()
            except Exception as e:      # a failed pair is reported, not fatal
                log(f"   warp FAILED: {e!r}")
    log(f"   warp grids done in {time.perf_counter() - t0:.0f}s")


def load(raw_dir, man):
    p = warp_path(raw_dir, man["lens"], man["sensor_slug"])
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def landed(W):
    """Landed position as screen fractions: the reference landing where there
    is one, else the 17-cell probe's."""
    x = np.where(np.isfinite(W["ref_x"]), W["ref_x"], W["land_x"])
    y = np.where(np.isfinite(W["ref_y"]), W["ref_y"], W["land_y"])
    return x, y


def summarize(W, man, cfg):
    """Placement error of the landed lattice vs the requested one, in px at
    cfg.ref_width_px: over the whole frame, and over requests inside the image
    circle (suffix _in_circle)."""
    hw, hh = man["half_w"], man["half_h"]
    px = cfg.ref_width_px / (2.0 * hw)
    c = man["calib"]
    rqx, rqy = (W["sx"] - 0.5) * 2 * hw, (W["sy"] - 0.5) * 2 * hh
    inc = (rqx / max(c["image_circle_semi_w"], 1e-9)) ** 2 + \
          (rqy / max(c["image_circle_semi_h"], 1e-9)) ** 2 <= 1.0
    x, y = landed(W)
    err = np.hypot(x - rqx, y - rqy) * px
    ok = np.isfinite(err)
    e, ec = err[ok], err[inc & ok]          # whole frame (the grid spans it), circle only

    def stats(v, tag):
        return {f"warp_max_px{tag}": float(v.max()) if v.size else None,
                f"warp_p50_px{tag}": float(np.median(v)) if v.size else None,
                f"warp_p95_px{tag}": float(np.percentile(v, 95)) if v.size else None}
    return dict(warp_n=int(W["sx"].shape[0]), **stats(e, ""), **stats(ec, "_in_circle"),
                warp_no_landing=int((~ok).sum()),
                warp_no_landing_in_circle=int((inc & ~ok).sum()))
