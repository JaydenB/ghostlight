"""Source-position scrub audit -- CLI.

Sweeps every lens x sensor x source position through the source map
(``_solve_source_map``), measures where the solved angle pops between
neighbouring positions, and writes results.json, summary.md, figures and a
self-contained report.html.  See scrub_audit/__init__.py for the layout.

    python tests/run_scrub_audit.py --profile quick
    python tests/run_scrub_audit.py --profile standard --render --out D:/runs/run1
    python tests/run_scrub_audit.py --profile quick --save-baseline D:/runs/base
    python tests/run_scrub_audit.py --profile quick --compare-baseline D:/runs/base
    python tests/run_scrub_audit.py --lenses "zodiac1.lens" --sensors "Super 35" --step 0.001

Exit status: 0 on success; 3 if --compare-baseline found any difference.
"""
import argparse
import datetime
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from scrub_audit import config as _config  # noqa: E402


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s is not None else None


def _floats(s):
    return [float(x) for x in _csv(s)] if s is not None else None


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="standard", choices=sorted(_config.PROFILES))
    ap.add_argument("--config", help="JSON file of AuditConfig overrides")
    ap.add_argument("--out", help="output directory (default: ./scrub_audit_out/<timestamp>)")
    ap.add_argument("--lenses", help="comma-separated fnmatch globs on file name or relative path")
    ap.add_argument("--no-fixtures", action="store_true", help="library lenses only")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="sweep coating-only variants separately")
    ap.add_argument("--sensors", help="comma-separated sensor names, or 'all'")
    ap.add_argument("--range", help="lo,hi screen-fraction range, or 'designer' for -2,2")
    ap.add_argument("--step", type=float)
    ap.add_argument("--h-lines", help="comma-separated sy values of horizontal lines")
    ap.add_argument("--v-lines", help="comma-separated sx values of vertical lines")
    ap.add_argument("--no-diagonals", action="store_true")
    ap.add_argument("--grid", type=int, help="N for the N x N heatmap raster (0 = off)")
    ap.add_argument("--no-hysteresis", action="store_true")
    ap.add_argument("--ref-every", type=int, help="reference landing every k-th line sample")
    ap.add_argument("--ref-width", type=int, dest="ref_width_px")
    ap.add_argument("--pop-px", type=float)
    ap.add_argument("--pop-ratio", type=float)
    ap.add_argument("--render", action="store_true", help="run the GPU render probe")
    ap.add_argument("--render-width", type=int)
    ap.add_argument("--render-ray-grid", type=int)
    ap.add_argument("--render-topk", type=int)
    ap.add_argument("--render-sensors", help="comma-separated sensors always rendered")
    ap.add_argument("--warp-n", type=int, help="N for the N x N warp grid (0 = off)")
    ap.add_argument("--no-warp-ref", action="store_true",
                    help="land the warp grid with the 17-cell probe instead of the reference")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--figures", choices=["worst", "all", "none"])
    ap.add_argument("--save-baseline", metavar="DIR", help="copy raw samples to DIR")
    ap.add_argument("--compare-baseline", metavar="DIR",
                    help="assert raw samples are bit-identical to DIR")
    ap.add_argument("--from-raw", metavar="DIR",
                    help="skip the sweep; re-analyse an earlier run's output directory")
    return ap.parse_args(argv)


def build_config(a):
    o = dict(
        lenses=_csv(a.lenses), sensors=_csv(a.sensors), step=a.step,
        h_lines=_floats(a.h_lines), v_lines=_floats(a.v_lines), grid=a.grid,
        ref_every=a.ref_every, ref_width_px=a.ref_width_px, pop_px=a.pop_px,
        pop_ratio=a.pop_ratio, render_width=a.render_width,
        render_ray_grid=a.render_ray_grid, render_topk=a.render_topk,
        render_sensors=_csv(a.render_sensors), workers=a.workers, figures=a.figures,
        warp_n=a.warp_n)
    if a.no_fixtures:
        o["include_fixtures"] = False
    if a.no_dedupe:
        o["dedupe_geometry"] = False
    if a.no_warp_ref:
        o["warp_ref"] = False
    if a.no_diagonals:
        o["diagonals"] = False
    if a.no_hysteresis:
        o["hysteresis"] = False
    if a.render:
        o["render"] = True
    if a.range:
        lo, hi = (-2.0, 2.0) if a.range == "designer" else map(float, a.range.split(","))
        o["range_lo"], o["range_hi"] = lo, hi
    return _config.build(a.profile, o, a.config)


def main(argv=None):
    a = parse(argv)
    from scrub_audit import baseline, corpus, metrics, sensors, sweep, warp

    if a.from_raw:
        out = pathlib.Path(a.from_raw)
        cfg = _config.AuditConfig(**json.loads((out / "config.json").read_text()))
        if a.render:
            cfg.render = True
        if a.warp_n is not None:
            cfg.warp_n = a.warp_n
        if a.workers:
            cfg.workers = a.workers
        manifests = json.loads((out / "manifest.json").read_text())
        failures = manifests.pop("failures", [])
        entries_meta = manifests.pop("lenses", {})
        manifests = manifests["tasks"]
    else:
        cfg = build_config(a)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = pathlib.Path(a.out or cfg.out or f"scrub_audit_out/{stamp}").resolve()
        cfg.out = str(out)
        (out / "raw").mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(cfg.to_json())

        print(f"== scrub audit [{cfg.profile}] -> {out}")
        entries = corpus.discover(cfg.lenses or None, cfg.include_fixtures, cfg.dedupe_geometry)
        bad_load = [e for e in entries if ":LOAD_FAILED:" in e.group]
        entries = [e for e in entries if ":LOAD_FAILED:" not in e.group]
        sens = sensors.resolve(cfg.sensors)
        print(f"   {len(entries)} lenses x {len(sens)} sensors, "
              f"{cfg.n_line_samples} samples/line, grid {cfg.grid}, workers {cfg.workers}")
        t0 = time.perf_counter()
        manifests, failures = sweep.run_all(cfg, entries, sens, out / "raw")
        failures += [(e.id, "-", e.group) for e in bad_load]
        print(f"   sweep done in {time.perf_counter() - t0:.0f}s, {len(failures)} failures")
        entries_meta = {e.id: dict(path=e.path, group=e.group, aliases=e.aliases)
                        for e in entries}
        (out / "manifest.json").write_text(json.dumps(
            dict(tasks=manifests, failures=failures, lenses=entries_meta), indent=1))

    status = 0
    if a.save_baseline:
        n = baseline.save(out / "raw", a.save_baseline)
        print(f"   baseline: saved {n} raw files to {a.save_baseline}")
    if a.compare_baseline:
        n, bad = baseline.compare(out / "raw", a.compare_baseline)
        if bad:
            print(f"   baseline: {len(bad)} DIFFERENCES over {n} compared values")
            for b in bad[:40]:
                print("     ", b)
            status = 3
        else:
            print(f"   baseline: bit-identical ({n} values compared)")

    # Warp grids: a separate stage, so it can be added to an earlier run.
    if cfg.warp_n > 0:
        warp.run_all(cfg, manifests, entries_meta, out / "raw")

    # Analyse.
    summaries, per_task, warps = [], {}, {}
    for man in manifests:
        R = sweep.load_raw(man["raw"])
        s, lines, grid = metrics.summarize(R, man, cfg)
        W = warp.load(out / "raw", man) if cfg.warp_n > 0 else None
        if W is not None:
            s["warp"] = warp.summarize(W, man, cfg)
            warps[(man["lens"], man["sensor"])] = W
        summaries.append(s)
        per_task[(man["lens"], man["sensor"])] = (man, R, lines, grid, s)

    renders = {}
    if cfg.render:
        from scrub_audit import render_probe
        renders = render_probe.run(cfg, per_task, out, entries_meta)

    from scrub_audit import report
    report.write(cfg, out, summaries, per_task, renders, failures, entries_meta, warps=warps)
    print(f"== done: {out / 'report.html'}")
    return status


if __name__ == "__main__":
    sys.exit(main())
