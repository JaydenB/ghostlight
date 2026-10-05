"""Render-level probe (GPU): does a map pop show up in the pixels?

For the worst pops of selected (lens, sensor) cells, render the frames either
side of the pop and measure:

  * ghost-layer change per step -- normalised L1 between consecutive frames;
    a pop shows as one step much larger than its neighbours.  A ghost-layer
    pop where the MAP is smooth would be a render-side cause (cull /
    concentration), which the map sweep cannot see.
  * the traced DIRECT image's centroid (``_render_gate_debug``), which is where
    the lens actually puts the beam at full ray resolution -- the truth the
    red marker should sit on.

Also renders a sparse "truth line" of direct-image centroids along the main
diagonal, to measure marker error independently of the 17-cell probe.
"""
import math
import time

import numpy as np

from . import plots
from .metrics import Frame


def _cfg(sx, sy, s, cfg):
    import ghostlight
    c = ghostlight.PointFlareConfig()
    c.source_x, c.source_y = float(sx), float(sy)
    c.source_r = c.source_g = c.source_b = 10.0
    c.ray_grid = cfg.render_ray_grid
    c.spectral_samples = cfg.render_spectral
    c.pupil_jitter = 2
    c.jitter_seed = 7
    c.sensor_half_w, c.sensor_half_h = s["half_w"], s["half_h"]
    c.cull_dead_pairs = cfg.render_accelerators
    c.concentrate_samples = cfg.render_accelerators
    c.adaptive_sample_budgets = cfg.render_accelerators
    return c


def _blur(img, r):
    """Separable box blur, radius r px -- ghost renders are Monte-Carlo grainy,
    so frame-to-frame change is measured on a blurred copy or sampling noise
    swamps the motion."""
    if r < 1:
        return img
    k = 2 * r + 1
    out = img
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        if axis == 0:
            out = (c[k:] - c[:-k]) / k
        else:
            out = (c[:, k:] - c[:, :-k]) / k
    return out


def _centroid(img, spread=False):
    """Intensity-weighted centroid as frame fractions; with spread=True also
    the RMS radius in frame-width fractions (a defocused lens images a point
    as a wide blur, and then its centroid says little about placement)."""
    m = float(img.max())
    if not (m > 0):
        return (math.nan, math.nan, math.nan) if spread else (math.nan, math.nan)
    ys, xs = np.nonzero(img > 0.05 * m)
    w = img[ys, xs]
    h, wd = img.shape
    cx = float((xs + 0.5) @ w / w.sum())
    cy = float((ys + 0.5) @ w / w.sum())
    if not spread:
        return cx / wd, cy / h
    rms = math.sqrt(float((((xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2) * w).sum() / w.sum()))
    return cx / wd, cy / h, rms / wd


def _render(lens, calib, sx, sy, s, cfg, W, H):
    import ghostlight
    c = _cfg(sx, sy, s, cfg)
    d = ghostlight.render_point_flare(W, H, lens, calib, c)
    ghost = np.asarray(d["ghost_r"]) + np.asarray(d["ghost_g"]) + np.asarray(d["ghost_b"])
    c.gate.enabled = True
    gd = ghostlight._ghostlight._render_gate_debug(W, H, lens, calib, c)
    direct = np.asarray(gd["direct_r"]) + np.asarray(gd["direct_g"]) + np.asarray(gd["direct_b"])
    return ghost, direct


def _pick_windows(summary, lines, cfg):
    """Top-K in-frame pops, at least 2*halfwin apart on the same line."""
    chosen = []
    for p in summary["top_pops"]:
        if not p["in_frame"]:
            continue
        if any(c["line"] == p["line"] and abs(c["i"] - p["i"]) <= 2 * cfg.render_halfwin
               for c in chosen):
            continue
        chosen.append(p)
        if len(chosen) >= cfg.render_topk:
            break
    return chosen


def run(cfg, per_task, out, entries_meta, log=print):
    import ghostlight
    if not ghostlight._cuda_available():
        log("   render probe: no CUDA device, skipped")
        return {}
    fig_dir = out / "figures" / "render"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Which (lens, sensor) cells to render.
    by_lens = {}
    for (lens, sensor), item in per_task.items():
        by_lens.setdefault(lens, []).append(item)
    want = set()
    always = {n.lower() for n in cfg.render_sensors}
    for lens, items in by_lens.items():
        for it in items:
            if it[4]["sensor"].lower() in always:
                want.add((lens, it[4]["sensor"]))
        if cfg.render_worst_sensor:
            worst = max(items, key=lambda it: it[4]["worst_pop_in_frame_px"])
            if worst[4]["worst_pop_in_frame_px"] > 0:
                want.add((lens, worst[4]["sensor"]))

    results = {}
    t0 = time.perf_counter()
    lens_cache = {}
    for n_done, key in enumerate(sorted(want)):
        man, R, lines, grid, s = per_task[key]
        path = entries_meta[key[0]]["path"]
        if path not in lens_cache:
            L = ghostlight.OpticalSystem.load(path)
            lens_cache.clear()
            lens_cache[path] = (L, L.calibration())
        lens, calib = lens_cache[path]
        fr = Frame(man, cfg)
        W = cfg.render_width
        H = max(16, int(round(W * s["half_h"] / s["half_w"])))
        scale = cfg.ref_width_px / W              # render px -> reference px
        rec = dict(windows=[], truth=None)

        # --- pop windows -------------------------------------------------
        for wi, pop in enumerate(_pick_windows(s, lines, cfg)):
            k, i0 = pop["line"], pop["i"]
            p = f"L{k}_"
            a = max(0, i0 - cfg.render_halfwin)
            b = min(lines[k]["n"], i0 + cfg.render_halfwin + 2)
            frames, cents, reqs = [], [], []
            for i in range(a, b):
                sx, sy = float(R[p + "sx"][i]), float(R[p + "sy"][i])
                ghost, direct = _render(lens, calib, sx, sy, s, cfg, W, H)
                cx, cy = _centroid(direct)
                cents.append((cx, cy))
                reqs.append((sx, sy))
                lx = 0.5 + 0.5 * R[p + "land_x"][i] / s["half_w"]
                ly = 0.5 + 0.5 * R[p + "land_y"][i] / s["half_h"]
                frames.append(dict(
                    img=ghost + direct, ghost=_blur(ghost, max(1, W // 96)),
                    label=f"{'xy'[man['lines'][k].startswith('V')]}={sx if man['lines'][k].startswith(('H', 'D')) else sy:.3f}",
                    is_pop=(i == i0 + 1),
                    marks=[(sx, sy, "#d03b3b", "o", "marker"),
                           (R[p + "screen_x"][i], R[p + "screen_y"][i], "#1baf7a", "x", "splat"),
                           (cx, cy, "#eda100", "+", "direct")]))
            changes = [math.nan]
            for j in range(1, len(frames)):
                g0, g1 = frames[j - 1]["ghost"], frames[j]["ghost"]
                den = 0.5 * (g0.sum() + g1.sum())
                c = float(np.abs(g1 - g0).sum() / den) if den > 0 else math.nan
                changes.append(c)
                frames[j]["change"] = c
            jpop = i0 + 1 - a
            others = [c for j, c in enumerate(changes) if j not in (0, jpop) and np.isfinite(c)]
            ratio = (changes[jpop] / max(np.median(others), 1e-9)
                     if others and np.isfinite(changes[jpop]) else math.nan)
            # Direct-image step excess at the pop, in reference px.
            (c0x, c0y), (c1x, c1y) = cents[jpop - 1], cents[jpop]
            (r0x, r0y), (r1x, r1y) = reqs[jpop - 1], reqs[jpop]
            dj = math.hypot((c1x - c0x) - (r1x - r0x),
                            ((c1y - c0y) - (r1y - r0y)) * H / W) * cfg.ref_width_px
            derr = [math.hypot(cx - rx, (cy - ry) * H / W) * cfg.ref_width_px
                    for (cx, cy), (rx, ry) in zip(cents, reqs)]
            name = f"{key[0]}__{s['sensor_slug']}__pop{wi}.png"
            fig = plots.filmstrip(
                frames, fig_dir / name,
                f"{key[0]} · {s['sensor']} · {man['lines'][k]} · map pop {pop['size_px']:.1f}px "
                f"({pop['from_branch']}→{pop['to_branch']}) · ghost Δ ratio {ratio:.1f} · "
                f"direct-image jump {dj:.1f}px   [○ marker  × splat  + traced direct image]")
            rec["windows"].append(dict(
                pop=pop, ghost_change=changes, ghost_change_ratio=ratio,
                direct_jump_px=dj, direct_marker_px=derr, figure=fig))

        # --- truth line: direct centroid vs marker along the main diagonal ----
        ts = np.linspace(0.08, 0.92, 11)
        tr = []
        for t in ts:
            _, direct = _render(lens, calib, t, t, s, cfg, W, H)
            cx, cy, spread = _centroid(direct, spread=True)
            sol = ghostlight._ghostlight._solve_source_map(lens, calib, float(t), float(t),
                                                         s["half_w"], s["half_h"])
            fx, fy = sol["screen_x"], sol["screen_y"]
            tr.append(dict(
                s=float(t), direct_marker_px=math.hypot(cx - t, (cy - t) * H / W) * cfg.ref_width_px,
                direct_splat_px=math.hypot(cx - fx, (cy - fy) * H / W) * cfg.ref_width_px,
                spread_px=spread * cfg.ref_width_px,
                branch=sol["branch"] if "branch" in sol else sol["status"],
                in_circle=bool(fr.in_circle(t, t))))
        rec["truth"] = tr
        rec["render_px_to_ref"] = scale
        results[key] = rec
        log(f"   render [{n_done + 1}/{len(want)}] {key[0]} / {key[1]}  "
            f"({time.perf_counter() - t0:.0f}s)")
    return results
