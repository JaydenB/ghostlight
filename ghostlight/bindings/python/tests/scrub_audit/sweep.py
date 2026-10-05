"""Map-level sweep: solve the source map along scrub lines and over a grid.

One task per (lens, sensor), run in worker processes.  A task writes its raw
samples to ``raw/<lens>__<sensor>.npz`` and returns a small manifest; nothing
here interprets the numbers (that is metrics.py).

Per sample we keep everything ``_solve_source_map`` reports, the independent
``_source_map_landing`` of the solved angle (where the traced ghosts/gate are
centred), optionally a high-resolution reference landing, and the solve time.
"""
import math
import time
from dataclasses import asdict

import numpy as np

from . import ensure_paths

ensure_paths()

STATUS = {"solved": 0, "continued": 1, "fallback": 2}

# Which branch of solve_source_angle produced the answer.  Codes 0-6 come from
# the instrumented binding ("branch" key); 7 is used when the binding predates
# the instrumentation and a SOLVED answer cannot be attributed to an attempt.
BRANCHES = ["ATTEMPT1", "ATTEMPT2", "ATTEMPT3", "BEST_ITERATE",
            "CONTINUED_ANCHOR", "CONTINUED_AXIS", "FALLBACK", "SOLVED(?)"]
BRANCH_CODE = {b: i for i, b in enumerate(BRANCHES)}

FIELDS = ["ax", "ay", "status", "branch", "residual", "anchor_ax", "anchor_ay",
          "anchor_x", "anchor_y", "J0", "J1", "J2", "J3", "evals", "screen_x",
          "screen_y", "land_x", "land_y", "t_ms", "attempt_res0", "attempt_res1",
          "attempt_res2", "have_anchor", "anchor_radius"]


def accept_mm(hw, hh):
    """solve_source_angle's acceptance bar (source_map.cpp, kAcceptFrac)."""
    return max(1e-3, 0.01 * min(abs(hw), abs(hh)))


def infer_branch(d, acc):
    if "branch" in d:
        return BRANCH_CODE.get(d["branch"], -1)
    st = d["status"]
    if st == "fallback":
        return BRANCH_CODE["FALLBACK"]
    if st == "continued":
        if d["anchor_ax"] == 0.0 and d["anchor_ay"] == 0.0:
            return BRANCH_CODE["CONTINUED_AXIS"]
        return BRANCH_CODE["CONTINUED_ANCHOR"]
    if d["residual_mm"] > acc:
        return BRANCH_CODE["BEST_ITERATE"]
    return BRANCH_CODE["SOLVED(?)"]


class Solver:
    def __init__(self, lens, calib, hw, hh, landing=True):
        import ghostlight
        self._solve = ghostlight._ghostlight._solve_source_map
        self._land = ghostlight._ghostlight._source_map_landing
        self.lens, self.calib, self.hw, self.hh = lens, calib, hw, hh
        self.landing = landing
        self.acc = accept_mm(hw, hh)

    def solve(self, sx, sy):
        t = time.perf_counter()
        d = self._solve(self.lens, self.calib, float(sx), float(sy), self.hw, self.hh)
        t_ms = (time.perf_counter() - t) * 1e3
        return d, t_ms

    def record(self, sx, sy):
        d, t_ms = self.solve(sx, sy)
        J = d["jacobian"]
        lx = ly = math.nan
        if self.landing:
            land = self._land(self.lens, self.calib, d["angle_x"], d["angle_y"])
            if land is not None:
                lx, ly = land
        ar = d.get("attempt_res", (math.nan, math.nan, math.nan))
        return [d["angle_x"], d["angle_y"], STATUS[d["status"]], infer_branch(d, self.acc),
                d["residual_mm"], d["anchor_ax"], d["anchor_ay"], d["anchor_x_mm"],
                d["anchor_y_mm"], J[0], J[1], J[2], J[3], d["probe_evals"],
                d["screen_x"], d["screen_y"], lx, ly, t_ms, ar[0], ar[1], ar[2],
                float(d.get("have_anchor", math.nan)), d.get("anchor_radius_mm", math.nan)]


def scrub_lines(cfg):
    """[(name, sx[], sy[])] -- every line runs low->high in its parameter."""
    n = cfg.n_line_samples
    t = np.linspace(cfg.range_lo, cfg.range_hi, n)
    lines = []
    for sy in cfg.h_lines:
        lines.append((f"H y={sy:g}", t.copy(), np.full(n, sy)))
    for sx in cfg.v_lines:
        lines.append((f"V x={sx:g}", np.full(n, sx), t.copy()))
    if cfg.diagonals:
        lines.append(("D \\", t.copy(), t.copy()))
        lines.append(("D /", t.copy(), t[::-1].copy()))
    return lines


def grid_axes(cfg):
    return np.linspace(cfg.range_lo, cfg.range_hi, cfg.grid) if cfg.grid > 0 else None


def run_task(task):
    """Worker entry: task = (lens_entry_dict, sensor_dict, cfg_dict, raw_dir)."""
    from .config import AuditConfig
    from .sensors import Sensor
    import ghostlight

    entry, sensor, cfg_d, raw_dir = task
    cfg = AuditConfig(**cfg_d)
    sensor = Sensor(**sensor)
    t0 = time.perf_counter()

    lens = ghostlight.OpticalSystem.load(entry["path"])
    calib = lens.calibration()
    hw, hh = sensor.half_w, sensor.half_h
    S = Solver(lens, calib, hw, hh, landing=cfg.landing)

    ref = None
    if cfg.ref_every > 0:
        from .ref_probe import RefProbe
        ref = RefProbe(lens, cfg.ref_coarse, cfg.ref_fine)

    out = {}
    line_names = []
    for k, (name, sxs, sys_) in enumerate(scrub_lines(cfg)):
        line_names.append(name)
        rows = np.array([S.record(sx, sy) for sx, sy in zip(sxs, sys_)], dtype=np.float64)
        out[f"L{k}_sx"] = sxs
        out[f"L{k}_sy"] = sys_
        for j, f in enumerate(FIELDS):
            out[f"L{k}_{f}"] = rows[:, j]
        if cfg.hysteresis:
            back = [S.solve(sx, sy)[0] for sx, sy in zip(sxs[::-1], sys_[::-1])][::-1]
            out[f"L{k}_ax_back"] = np.array([b["angle_x"] for b in back])
            out[f"L{k}_ay_back"] = np.array([b["angle_y"] for b in back])
        if ref is not None:
            rx = np.full(len(sxs), np.nan)
            ry = np.full(len(sxs), np.nan)
            for i in range(0, len(sxs), cfg.ref_every):
                r = ref.landing(rows[i, 0], rows[i, 1])
                if r is not None:
                    rx[i], ry[i] = r[0], r[1]
            out[f"L{k}_ref_x"] = rx
            out[f"L{k}_ref_y"] = ry

    g = grid_axes(cfg)
    if g is not None:
        rows = np.array([S.record(sx, sy) for sy in g for sx in g], dtype=np.float64)
        n = len(g)
        out["G_axis"] = g
        for j, f in enumerate(FIELDS):
            out[f"G_{f}"] = rows[:, j].reshape(n, n)       # [row=sy, col=sx]

    path = f"{raw_dir}/{entry['id']}__{sensor.slug}.npz"
    np.savez_compressed(path, **out)

    return dict(
        lens=entry["id"], sensor=sensor.name, sensor_slug=sensor.slug, raw=path,
        lines=line_names, half_w=hw, half_h=hh, accept_mm=S.acc,
        calib=dict(
            sensor_half_w=calib.sensor_half_w, sensor_half_h=calib.sensor_half_h,
            max_half_angle_h=calib.max_half_angle_h, max_half_angle_v=calib.max_half_angle_v,
            image_circle_semi_w=calib.image_circle_semi_w,
            image_circle_semi_h=calib.image_circle_semi_h,
            focal_length_x=calib.focal_length_x, focal_length_y=calib.focal_length_y,
            entrance_pupil_semi_x=calib.entrance_pupil_semi_x,
            entrance_pupil_semi_y=calib.entrance_pupil_semi_y,
            front_R=lens.surfaces[0].semi_aperture),
        seconds=time.perf_counter() - t0)


def load_raw(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_all(cfg, entries, sensors, raw_dir, log=print):
    """Run every (lens, sensor) task across worker processes."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    tasks = [(asdict(e) if hasattr(e, "__dataclass_fields__") else e,
              asdict(s), asdict(cfg), str(raw_dir))
             for e in entries for s in sensors]
    results, failures = [], []
    t0 = time.perf_counter()
    if cfg.workers <= 1:
        for t in tasks:
            try:
                results.append(run_task(t))
                log(f"  [{len(results)}/{len(tasks)}] {results[-1]['lens']} / {results[-1]['sensor']}"
                    f"  {results[-1]['seconds']:.1f}s")
            except Exception as e:
                failures.append((t[0]["id"], t[1]["name"], repr(e)))
        return results, failures
    with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for f in as_completed(futs):
            t = futs[f]
            try:
                r = f.result()
                results.append(r)
                log(f"  [{len(results) + len(failures)}/{len(tasks)}] {r['lens']} / {r['sensor']}"
                    f"  {r['seconds']:.1f}s  (elapsed {time.perf_counter() - t0:.0f}s)")
            except Exception as e:
                failures.append((t[0]["id"], t[1]["name"], repr(e)))
                log(f"  FAILED {t[0]['id']} / {t[1]['name']}: {e!r}")
    order = {(e.id if hasattr(e, 'id') else e['id']): i for i, e in enumerate(entries)}
    sorder = {s.name: i for i, s in enumerate(sensors)}
    results.sort(key=lambda r: (order.get(r["lens"], 0), sorder.get(r["sensor"], 0)))
    return results, failures
