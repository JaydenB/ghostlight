"""Turn raw sweep samples into pop / error metrics.  Pure numpy, no ghostlight.

Units: every distance is in PIXELS at ``cfg.ref_width_px`` across the sensor
width (square pixels), so a number means the same on every lens and sensor.

Primary pop metric -- ``jump_px`` (for a step between two SOLVED samples):

    | Jm . d(theta)  -  d(request) |   in px

where Jm is the rolling median of the solve's own Jacobian.  It asks "how far
does the source actually move on screen in this step, compared with how far the
user moved it?", and it uses the smooth local Jacobian rather than a second
probe, so it does not inherit the 17-cell probe's landing staircase.  A step
that crosses into or out of SOLVED (continuation, fallback) cannot use it --
the continuation compresses angle on purpose -- so those steps are judged by
the angle-step ratio against the local median instead.
"""
import math
import warnings

import numpy as np

from .sweep import BRANCHES, BRANCH_CODE


def _rolling(a, w, fn):
    n = len(a)
    h = w // 2
    out = np.full(n, np.nan)
    for i in range(n):
        seg = a[max(0, i - h):min(n, i + h + 1)]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = fn(seg)
    return out


def _pct(a, q):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else math.nan


def _max(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else math.nan


class Frame:
    """Geometry of one (lens, sensor): request mm, px scale, image circle."""

    def __init__(self, man, cfg):
        self.hw, self.hh = man["half_w"], man["half_h"]
        self.px = cfg.ref_width_px / (2.0 * self.hw)        # px per mm
        c = man["calib"]
        self.icw, self.ich = c["image_circle_semi_w"], c["image_circle_semi_h"]
        self.accept_mm = man["accept_mm"]

    def req_mm(self, sx, sy):
        return (np.asarray(sx) - 0.5) * 2 * self.hw, (np.asarray(sy) - 0.5) * 2 * self.hh

    def in_circle(self, sx, sy):
        x, y = self.req_mm(sx, sy)
        icw, ich = max(self.icw, 1e-9), max(self.ich, 1e-9)
        return (x / icw) ** 2 + (y / ich) ** 2 <= 1.0

    def in_frame(self, sx, sy):
        return (np.abs(np.asarray(sx) - 0.5) <= 0.5) & (np.abs(np.asarray(sy) - 0.5) <= 0.5)


def sample_errors(R, prefix, fr):
    """Per-sample marker / splat / split errors (px)."""
    sx, sy = R[prefix + "sx"], R[prefix + "sy"]
    rx, ry = fr.req_mm(sx, sy)
    lx, ly = R[prefix + "land_x"], R[prefix + "land_y"]
    fx = (R[prefix + "screen_x"] - 0.5) * 2 * fr.hw
    fy = (R[prefix + "screen_y"] - 0.5) * 2 * fr.hh
    out = dict(
        marker_px=np.hypot(lx - rx, ly - ry) * fr.px,      # traced landing vs red marker
        splat_px=np.hypot(fx - rx, fy - ry) * fr.px,       # starburst/veil vs red marker
        split_px=np.hypot(fx - lx, fy - ly) * fr.px,       # starburst vs ghosts
    )
    if prefix + "ref_x" in R:
        qx, qy = R[prefix + "ref_x"], R[prefix + "ref_y"]
        out["ref_marker_px"] = np.hypot(qx - rx, qy - ry) * fr.px
        out["ref_split_px"] = np.hypot(fx - qx, fy - qy) * fr.px
        out["probe_vs_ref_px"] = np.hypot(lx - qx, ly - qy) * fr.px
    return out


def line_metrics(R, k, fr, cfg):
    """Per-step and per-sample metrics for scrub line k."""
    p = f"L{k}_"
    sx, sy = R[p + "sx"], R[p + "sy"]
    ax, ay = R[p + "ax"], R[p + "ay"]
    st, br = R[p + "status"].astype(int), R[p + "branch"].astype(int)
    solved = st == 0
    n = len(sx)

    # Rolling-median Jacobian over SOLVED samples only.
    J = np.stack([R[p + f"J{i}"] for i in range(4)], axis=1)
    Js = np.where(solved[:, None], J, np.nan)
    Jm = np.stack([_rolling(Js[:, i], cfg.median_window, np.median) for i in range(4)], axis=1)

    dax, day = np.diff(ax), np.diff(ay)
    dth = np.hypot(dax, day)
    med = _rolling(dth, cfg.median_window, np.median)
    ratio = dth / np.maximum(med, 1e-12)

    rx, ry = fr.req_mm(sx, sy)
    drx, dry = np.diff(rx), np.diff(ry)

    # Step i uses the Jacobian at its midpoint (mean of both ends' medians).
    Jstep = 0.5 * (Jm[:-1] + Jm[1:])
    Jstep = np.where(np.isfinite(Jstep), Jstep, Jm[:-1])
    mvx = Jstep[:, 0] * dax + Jstep[:, 1] * day
    mvy = Jstep[:, 2] * dax + Jstep[:, 3] * day
    both = solved[:-1] & solved[1:]
    jump_px = np.where(both, np.hypot(mvx - drx, mvy - dry) * fr.px, np.nan)

    # Angle-only excess, as px, for steps the Jacobian test cannot judge.
    move_px = np.hypot(mvx, mvy) * fr.px
    angle_excess_px = np.where(ratio > 1.0, move_px * (1.0 - 1.0 / np.maximum(ratio, 1e-12)), 0.0)

    # Landing-based excess (inherits the probe staircase; secondary evidence).
    lx, ly = R[p + "land_x"], R[p + "land_y"]
    land_jump_px = np.hypot(np.diff(lx) - drx, np.diff(ly) - dry) * fr.px

    big_angle = (ratio > cfg.pop_ratio) & (np.degrees(dth) > cfg.pop_min_deg)
    pop = np.where(both, jump_px > cfg.pop_px, big_angle & (angle_excess_px > cfg.pop_px))
    # A jump bigger than the frame lands "anywhere"; cap it so a linearised
    # extrapolation of a 70-degree jump does not dominate rankings.
    cap = 2.0 * cfg.ref_width_px
    size_px = np.minimum(np.where(both, jump_px, angle_excess_px), cap)

    stall = (ratio < cfg.stall_ratio) & (np.degrees(med) > cfg.pop_min_deg)

    # Reversal: the angle step points against the local direction of travel.
    mdx = _rolling(dax, cfg.median_window, np.median)
    mdy = _rolling(day, cfg.median_window, np.median)
    reversal = (dax * mdx + day * mdy < 0) & (np.degrees(dth) > cfg.pop_min_deg)

    inc = fr.in_circle(sx, sy)
    inf = fr.in_frame(sx, sy)
    step_in_circle = inc[:-1] & inc[1:]
    step_in_frame = inf[:-1] & inf[1:]

    hyst = None
    if p + "ax_back" in R:
        hyst = np.hypot(R[p + "ax_back"] - ax, R[p + "ay_back"] - ay)

    return dict(
        n=n, jump_px=jump_px, land_jump_px=land_jump_px, angle_excess_px=angle_excess_px,
        size_px=size_px, ratio=ratio, dth=dth, med=med, pop=pop, stall=stall,
        reversal=reversal, both_solved=both, branch=br, status=st,
        branch_change=br[:-1] != br[1:], in_circle=inc, in_frame=inf,
        step_in_circle=step_in_circle, step_in_frame=step_in_frame, hyst=hyst,
        residual=R[p + "residual"], evals=R[p + "evals"], t_ms=R[p + "t_ms"],
        **sample_errors(R, p, fr))


def grid_metrics(R, fr, cfg):
    """Per-cell worst jump to a 4-neighbour, plus the same per-sample errors."""
    if "G_axis" not in R:
        return None
    g = R["G_axis"]
    n = len(g)
    SX, SY = np.meshgrid(g, g)
    G = {k[2:]: v for k, v in R.items() if k.startswith("G_")}
    G["sx"], G["sy"] = SX, SY
    st = G["status"].astype(int)
    solved = st == 0
    ax, ay = G["ax"], G["ay"]
    J = np.stack([np.where(solved, G[f"J{i}"], np.nan) for i in range(4)], axis=-1)
    rx, ry = fr.req_mm(SX, SY)

    worst = np.zeros((n, n))
    worst_rel = np.zeros((n, n))
    angle_ratio = np.zeros((n, n))
    for (di, dj) in ((0, 1), (1, 0)):
        a = (slice(0, n - di), slice(0, n - dj))
        b = (slice(di, n), slice(dj, n))
        dax, day = ax[b] - ax[a], ay[b] - ay[a]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            Jm = np.nanmean(np.stack([J[a], J[b]]), axis=0)
        mvx = Jm[..., 0] * dax + Jm[..., 1] * day
        mvy = Jm[..., 2] * dax + Jm[..., 3] * day
        e = np.hypot(mvx - (rx[b] - rx[a]), mvy - (ry[b] - ry[a])) * fr.px
        e = np.where(solved[a] & solved[b], e, np.nan)
        e0 = np.nan_to_num(e, nan=0.0)
        worst[a] = np.maximum(worst[a], e0)
        worst[b] = np.maximum(worst[b], e0)
        # Grid steps are large (tens of px), so map curvature alone makes the
        # linearised step miss by a few px; judge the grid RELATIVE to the step.
        rel = e0 / max(float(np.hypot(rx[b] - rx[a], ry[b] - ry[a]).max()) * fr.px, 1e-9)
        worst_rel[a] = np.maximum(worst_rel[a], rel)
        worst_rel[b] = np.maximum(worst_rel[b], rel)
        # Angle step across the edge relative to the grid's typical step.
        d = np.hypot(dax, day)
        typ = np.nanmedian(d)
        r = d / max(typ, 1e-12)
        angle_ratio[a] = np.maximum(angle_ratio[a], r)
        angle_ratio[b] = np.maximum(angle_ratio[b], r)

    rec = {"sx": SX, "sy": SY}
    rec.update({k: G[k] for k in ("land_x", "land_y", "screen_x", "screen_y")})
    errs = sample_errors(rec, "", fr)
    return dict(axis=g, worst_jump_px=worst, worst_rel=worst_rel, angle_ratio=angle_ratio, status=st,
                branch=G["branch"].astype(int), residual=G["residual"],
                in_circle=fr.in_circle(SX, SY), in_frame=fr.in_frame(SX, SY), **errs)


def summarize(R, man, cfg):
    """One (lens, sensor) -> summary dict + the per-line metric objects."""
    fr = Frame(man, cfg)
    lines = [line_metrics(R, k, fr, cfg) for k in range(len(man["lines"]))]
    grid = grid_metrics(R, fr, cfg)

    pops = []
    for k, m in enumerate(lines):
        p = f"L{k}_"
        for i in np.nonzero(m["pop"])[0]:
            pops.append(dict(
                line=k, line_name=man["lines"][k], i=int(i),
                sx=float(R[p + "sx"][i]), sy=float(R[p + "sy"][i]),
                sx1=float(R[p + "sx"][i + 1]), sy1=float(R[p + "sy"][i + 1]),
                size_px=float(m["size_px"][i]),
                jump_px=float(m["jump_px"][i]) if np.isfinite(m["jump_px"][i]) else None,
                ratio=float(m["ratio"][i]), dth_deg=float(np.degrees(m["dth"][i])),
                from_branch=BRANCHES[m["branch"][i]] if m["branch"][i] >= 0 else "?",
                to_branch=BRANCHES[m["branch"][i + 1]] if m["branch"][i + 1] >= 0 else "?",
                in_circle=bool(m["step_in_circle"][i]), in_frame=bool(m["step_in_frame"][i]),
                res0=float(m["residual"][i]), res1=float(m["residual"][i + 1])))
    pops.sort(key=lambda d: -d["size_px"])

    def cat(key, mask_key=None, steps=False):
        vals = []
        for m in lines:
            v = m[key]
            if mask_key is not None:
                v = v[m[mask_key]]
            vals.append(np.asarray(v, dtype=float))
        return np.concatenate(vals) if vals else np.array([])

    n_steps = sum(len(m["pop"]) for m in lines)
    n_steps_ic = int(sum(m["step_in_circle"].sum() for m in lines))
    n_steps_if = int(sum(m["step_in_frame"].sum() for m in lines))
    pops_ic = [d for d in pops if d["in_circle"]]
    pops_if = [d for d in pops if d["in_frame"]]
    pops_if_ic = [d for d in pops if d["in_frame"] and d["in_circle"]]

    trans = {}
    for d in pops:
        key = f"{d['from_branch']}->{d['to_branch']}"
        trans[key] = trans.get(key, 0) + 1

    br_all = np.concatenate([m["branch"] for m in lines])
    inf_all = np.concatenate([m["in_frame"] for m in lines])
    mix = {BRANCHES[b]: int((br_all == b).sum()) for b in np.unique(br_all) if b >= 0}
    mix_frame = {BRANCHES[b]: int(((br_all == b) & inf_all).sum())
                 for b in np.unique(br_all) if b >= 0 and ((br_all == b) & inf_all).any()}

    hyst = [m["hyst"] for m in lines if m["hyst"] is not None]
    hyst_all = np.concatenate(hyst) if hyst else np.array([])

    jump_ic = cat("jump_px", "step_in_circle")
    summary = dict(
        lens=man["lens"], sensor=man["sensor"], sensor_slug=man["sensor_slug"],
        half_w=fr.hw, half_h=fr.hh, accept_mm=fr.accept_mm, px_per_mm=fr.px,
        accept_px=fr.accept_mm * fr.px,
        image_circle_w=fr.icw, image_circle_h=fr.ich,
        frame_inside_circle=bool((fr.hw / max(fr.icw, 1e-9)) ** 2
                                 + (fr.hh / max(fr.ich, 1e-9)) ** 2 <= 1.0),
        n_steps=n_steps, n_steps_in_circle=n_steps_ic, n_steps_in_frame=n_steps_if,
        n_pops=len(pops), n_pops_in_circle=len(pops_ic), n_pops_in_frame=len(pops_if),
        n_pops_frame_and_circle=len(pops_if_ic),
        pop_rate_in_frame=len(pops_if) / max(n_steps_if, 1),
        worst_pop_px=pops[0]["size_px"] if pops else 0.0,
        worst_pop_in_frame_px=max((d["size_px"] for d in pops_if), default=0.0),
        worst_pop_in_circle_px=max((d["size_px"] for d in pops_ic), default=0.0),
        # Severity bands over in-frame steps: small jitter vs visible jumps.
        n_steps_gt_2px_in_frame=int(sum(((m["size_px"] > 2) & m["step_in_frame"]).sum() for m in lines)),
        n_steps_gt_8px_in_frame=int(sum(((m["size_px"] > 8) & m["step_in_frame"]).sum() for m in lines)),
        n_steps_gt_32px_in_frame=int(sum(((m["size_px"] > 32) & m["step_in_frame"]).sum() for m in lines)),
        jitter_rms_px_in_frame=float(np.sqrt(np.nanmean(np.concatenate(
            [np.where(m["step_in_frame"] & m["both_solved"], m["jump_px"], np.nan) for m in lines]) ** 2)))
        if any((m["step_in_frame"] & m["both_solved"]).any() for m in lines) else None,
        jump_in_circle_p50=_pct(jump_ic, 50), jump_in_circle_p99=_pct(jump_ic, 99),
        jump_in_circle_max=_max(jump_ic),
        n_stalls_in_frame=int(sum((m["stall"] & m["step_in_frame"]).sum() for m in lines)),
        n_reversals_in_frame=int(sum((m["reversal"] & m["step_in_frame"]).sum() for m in lines)),
        n_branch_changes_in_frame=int(sum((m["branch_change"] & m["step_in_frame"]).sum()
                                          for m in lines)),
        pop_transitions=dict(sorted(trans.items(), key=lambda kv: -kv[1])),
        branch_mix=mix, branch_mix_in_frame=mix_frame,
        hysteresis_max_deg=float(np.degrees(_max(hyst_all))) if hyst_all.size else None,
        hysteresis_n_diff=int((hyst_all > 0).sum()) if hyst_all.size else None,
        solve_ms_p50=_pct(cat("t_ms"), 50), solve_ms_max=_max(cat("t_ms")),
        top_pops=pops[:12],
    )
    # Placement errors are only defined where the lens delivers the beam:
    # in frame AND inside the image circle.  Continued samples (outside the
    # circle) are summarised separately -- there the starburst follows the
    # request while the traced ghosts follow the lens, by design.
    for m in lines:
        m["in_frame_circle"] = m["in_frame"] & m["in_circle"]
        m["in_frame_continued"] = m["in_frame"] & (m["status"] == 1)
    for key in ("marker_px", "splat_px", "split_px", "ref_marker_px", "ref_split_px",
                "probe_vs_ref_px"):
        if key not in lines[0]:
            continue
        v = cat(key, "in_frame_circle")
        summary[f"{key}_frame_p50"] = _pct(v, 50)
        summary[f"{key}_frame_p95"] = _pct(v, 95)
        summary[f"{key}_frame_max"] = _max(v)
    summary["split_px_continued_p95"] = _pct(cat("split_px", "in_frame_continued"), 95)
    if grid is not None:
        wj = grid["worst_jump_px"][grid["in_frame"]]
        wr = grid["worst_rel"][grid["in_frame"]]
        summary["grid_frac_cells_rel_gt_25pct"] = float((wr > 0.25).mean())
        summary["grid_worst_rel_in_frame"] = _max(wr)
        summary["grid_worst_jump_in_frame_px"] = _max(wj)
        gb = grid["branch"][grid["in_frame"]]
        summary["grid_branch_mix_in_frame"] = {BRANCHES[b]: int((gb == b).sum())
                                               for b in np.unique(gb) if b >= 0}
    return summary, lines, grid


def severity(summary):
    """Single number to rank (lens, sensor) cells: worst in-frame pop, px."""
    return summary["worst_pop_in_frame_px"]


__all__ = ["Frame", "line_metrics", "grid_metrics", "summarize", "severity",
           "BRANCHES", "BRANCH_CODE"]
