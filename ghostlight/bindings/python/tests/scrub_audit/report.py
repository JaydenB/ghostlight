"""Write the audit outputs: results.json, summary.md, figures/, report.html.

report.html references figures/ by relative path, so the output directory is
a self-contained bundle (and publishes as a multi-file page).  If the output
directory holds a ``findings.html`` fragment (written by a person after reading
the run), it is placed at the top of the report.
"""
import html
import json
import math
import pathlib

import numpy as np

from . import plots
from .metrics import severity


def _fmt(v, nd=1):
    if v is None:
        return "–"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "–"
        if v == 0:
            return "0"
        if abs(v) >= 100:
            return f"{v:.0f}"
        if abs(v) < 0.1:
            return f"{v:.3f}"
        return f"{v:.{nd}f}"
    return str(v)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def _rel(path, out):
    return pathlib.Path(path).resolve().relative_to(out.resolve()).as_posix() if path else None


def _warp_score(s):
    w = s.get("warp") or {}
    return max(s["worst_pop_in_frame_px"], w.get("warp_max_px") or 0.0)


def pick_warp_examples(summaries, warps, k):
    """The k worst (lens, sensor) pairs, one per lens, plus a clean control."""
    ranked = sorted((s for s in summaries if (s["lens"], s["sensor"]) in warps),
                    key=lambda s: -_warp_score(s))
    bad, seen = [], set()
    for s in ranked:
        if s["lens"] in seen or _warp_score(s) <= 2.0:
            continue
        bad.append(s)
        seen.add(s["lens"])
        if len(bad) >= k:
            break
    control = next((s for s in summaries if s["lens"] == "DoubleGauss"
                    and s["sensor"] == "Super 35" and (s["lens"], s["sensor"]) in warps), None)
    if control is None:
        clean = [s for s in summaries if (s["lens"], s["sensor"]) in warps
                 and s["n_pops_in_frame"] == 0]
        control = min(clean, key=_warp_score) if clean else None
    return bad, control


def make_figures(cfg, out, summaries, per_task, renders, warps=None):
    warps = warps or {}
    figs = {"overview": {}, "lens": {}, "warp_examples": []}
    if cfg.figures == "none":
        return figs
    fd = out / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    figs["overview"]["pops"] = _rel(plots.overview_matrix(
        summaries, "worst_pop_in_frame_px",
        f"Worst in-frame pop, px at {cfg.ref_width_px} wide  (count of in-frame pops)",
        fd / "overview_pops.png", count_key="n_pops_in_frame"), out)
    figs["overview"]["split"] = _rel(plots.overview_matrix(
        summaries, "split_px_frame_p95",
        "Starburst vs ghost centre (split), p95 over in-frame samples, px",
        fd / "overview_split.png", vmin=0.01), out)
    figs["overview"]["marker"] = _rel(plots.overview_matrix(
        summaries, "marker_px_frame_max",
        "Traced landing vs red marker, worst in-frame sample, px",
        fd / "overview_marker.png", vmin=0.01), out)

    if warps:
        wd = fd / "warp"
        wd.mkdir(exist_ok=True)
        bad, control = pick_warp_examples(summaries, warps, cfg.warp_examples)
        for s, is_control in [(b, False) for b in bad] + ([(control, True)] if control else []):
            W = warps[(s["lens"], s["sensor"])]
            p = plots.warp_grid(W, s, cfg, wd / f"{s['lens']}__{s['sensor_slug']}.png")
            figs["warp_examples"].append(dict(src=_rel(p, out), lens=s["lens"], sensor=s["sensor"],
                                              control=is_control, warp=s.get("warp")))

    by_lens = {}
    for key, item in per_task.items():
        by_lens.setdefault(key[0], []).append(item)
    for lens, items in by_lens.items():
        ld = fd / lens
        ld.mkdir(exist_ok=True)
        rec = {"multiples": _rel(plots.sensor_small_multiples(
            lens, [(it[4], it[3]) for it in items], cfg, ld / "sensors.png"), out), "detail": {}}
        if cfg.figures == "all":
            detail = items
        else:
            worst = max(items, key=lambda it: severity(it[4]))
            detail = [worst]
        for man, R, lines, grid, s in detail:
            d = {"strips": _rel(plots.scrub_strips(man, R, lines, s, cfg,
                                                   ld / f"{s['sensor_slug']}_strips.png"), out)}
            if grid is not None:
                d["maps"] = _rel(plots.maps(grid, s, cfg, ld / f"{s['sensor_slug']}_maps.png"), out)
            if s["top_pops"]:
                frame_pops = [p for p in s["top_pops"] if p["in_frame"]] or s["top_pops"]
                d["anatomy"] = _rel(plots.anatomy(man, R, lines, s, cfg, frame_pops[0],
                                                  ld / f"{s['sensor_slug']}_anatomy.png"), out)
            W = warps.get((s["lens"], s["sensor"]))
            if W is not None:
                d["warp"] = _rel(plots.warp_grid(W, s, cfg, ld / f"{s['sensor_slug']}_warp.png"), out)
            rec["detail"][s["sensor"]] = d
        figs["lens"][lens] = rec
    return figs


# ---------------------------------------------------------------------------
_CSS = """
/* Layout: one reading column for prose, full-width bands for figures and tables. */
:root{
  --paper:#f7f8f9; --panel:#ffffff; --ink:#15191e; --ink-2:#4a525c; --rule:#dde1e6;
  --accent:#c4862a; --accent-2:#2c8cc0; --crit:#c23a3a; --warn:#b07a12; --good:#2e8540;
  --fig-ground:#fcfcfb;
  --f-display:"Barlow Condensed","Arial Narrow",sans-serif;
  --f-body:"Source Sans 3","Segoe UI",system-ui,sans-serif;
  --f-data:"JetBrains Mono",Consolas,"Courier New",monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  color-scheme:dark; --paper:#111418; --panel:#181c21; --ink:#e8ebef; --ink-2:#a3acb7;
  --rule:#2a3038; --accent:#d9a050; --accent-2:#5aa9d6; --crit:#e46a6a; --warn:#d6a542;
  --good:#5cb86c; --fig-ground:#fcfcfb;}}
:root[data-theme="dark"]{
  color-scheme:dark; --paper:#111418; --panel:#181c21; --ink:#e8ebef; --ink-2:#a3acb7;
  --rule:#2a3038; --accent:#d9a050; --accent-2:#5aa9d6; --crit:#e46a6a; --warn:#d6a542;
  --good:#5cb86c; --fig-ground:#fcfcfb;}
body{background:var(--paper);color:var(--ink);font:16px/1.55 var(--f-body);margin:0;
  padding-inline:clamp(16px,4vw,48px);padding-block:32px 80px}
.wrap{max-width:1280px;margin:0 auto;display:flex;flex-direction:column;gap:40px}
h1,h2,h3{font-family:var(--f-display);font-weight:600;letter-spacing:.01em;text-wrap:balance;margin:0}
h1{font-size:clamp(2.2rem,5vw,3.4rem);line-height:1.02}
h2{font-size:1.9rem;padding-top:8px;border-top:2px solid var(--ink)}
h3{font-size:1.35rem}
p,li{max-width:72ch}
.eyebrow{font:600 .78rem/1 var(--f-data);letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
.meta{font:.82rem/1.5 var(--f-data);color:var(--ink-2)}
section{display:flex;flex-direction:column;gap:16px}
figure{margin:0;background:var(--fig-ground);border:1px solid var(--rule);border-radius:4px;
  padding:8px;overflow-x:auto}
figure img{display:block;max-width:100%;height:auto;margin:0 auto}
figcaption{font-size:.88rem;color:#4a525c;padding:6px 4px 0;max-width:none}
.tablebox{overflow-x:auto;border:1px solid var(--rule);border-radius:4px;background:var(--panel)}
table{border-collapse:collapse;width:100%;font:.82rem/1.35 var(--f-data);font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:var(--panel);color:var(--ink-2);font-weight:600;cursor:pointer;
  user-select:none}
th:focus-visible{outline:2px solid var(--accent-2);outline-offset:-2px}
td:first-child,th:first-child,td.l,th.l{text-align:left}
tr.bad td:first-child{box-shadow:inset 3px 0 var(--crit)}
.chip{display:inline-block;padding:1px 7px;border-radius:9px;font:600 .72rem/1.5 var(--f-data);
  border:1px solid currentColor}
.chip.crit{color:var(--crit)} .chip.warn{color:var(--warn)} .chip.good{color:var(--good)}
.lens{display:flex;flex-direction:column;gap:14px;padding-top:6px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:14px}
details{border:1px solid var(--rule);border-radius:4px;background:var(--panel);padding:10px 14px}
summary{cursor:pointer;font-family:var(--f-display);font-size:1.2rem}
pre{font:.78rem/1.45 var(--f-data);overflow-x:auto;background:var(--panel);border:1px solid var(--rule);
  padding:12px;border-radius:4px}
.findings{display:flex;flex-direction:column;gap:14px}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 14px;font:.8rem/1.4 var(--f-data)}
nav.toc a{color:var(--accent-2)}
a{color:var(--accent-2)}
"""

_JS = """
document.querySelectorAll('table.sortable').forEach(t=>{
  t.querySelectorAll('th').forEach((th,i)=>{
    th.tabIndex=0;
    const go=()=>{const tb=t.tBodies[0];const rows=[...tb.rows];
      const dir=th.dataset.dir==='asc'?'desc':'asc';th.dataset.dir=dir;
      rows.sort((a,b)=>{const x=a.cells[i].dataset.v??a.cells[i].textContent,
        y=b.cells[i].dataset.v??b.cells[i].textContent;const nx=parseFloat(x),ny=parseFloat(y);
        const c=(isNaN(nx)||isNaN(ny))?x.localeCompare(y):nx-ny;return dir==='asc'?c:-c});
      rows.forEach(r=>tb.appendChild(r));};
    th.addEventListener('click',go);th.addEventListener('keydown',e=>{if(e.key==='Enter')go()});
  });
});
"""


DEFOCUS_PX = 50.0     # rms blur of the direct image above which a centroid is not placement


def _truth_stats(tr):
    inc = [t for t in tr if t["in_circle"] and t["direct_marker_px"] is not None
           and math.isfinite(t["direct_marker_px"])]
    vals = [t["direct_marker_px"] for t in inc]
    spr = [t.get("spread_px") for t in inc if t.get("spread_px") is not None
           and math.isfinite(t.get("spread_px"))]
    spread = float(np.median(spr)) if spr else None
    return dict(max=max(vals) if vals else None,
                med=float(np.median(vals)) if vals else None,
                spread=spread, defocused=bool(spread is not None and spread > DEFOCUS_PX))


def truth_table(renders):
    rows = []
    for (lens, sensor), r in renders.items():
        if not r.get("truth"):
            continue
        t = _truth_stats(r["truth"])
        w = r["windows"]
        wj = [x["direct_jump_px"] for x in w if x["direct_jump_px"] is not None
              and math.isfinite(x["direct_jump_px"])]
        wm = [x["pop"]["size_px"] for x in w if x["direct_jump_px"] is not None
              and math.isfinite(x["direct_jump_px"])]
        rows.append((t, lens, sensor, wj, wm))
    rows.sort(key=lambda x: -(0 if x[0]["defocused"] else (x[0]["max"] or 0)))
    body = "".join(
        f'<tr class="{"bad" if (t["max"] or 0) > 8 and not t["defocused"] else ""}">'
        f'<td class="l">{html.escape(lens)}</td><td class="l">{html.escape(sensor)}</td>'
        f'<td data-v="{t["max"] or 0}">{_fmt(t["max"])}</td><td data-v="{t["med"] or 0}">{_fmt(t["med"])}</td>'
        f'<td data-v="{t["spread"] or 0}">{_fmt(t["spread"])}</td>'
        f'<td class="l">{"defocused" if t["defocused"] else ""}</td>'
        f'<td class="l">{", ".join(f"{a:.0f}/{b:.0f}" for a, b in zip(wj, wm))}</td></tr>'
        for t, lens, sensor, wj, wm in rows)
    return ('<div class="tablebox"><table class="sortable"><thead><tr><th class="l">Lens</th>'
            '<th class="l">Sensor</th><th>Direct vs marker max px</th><th>median px</th>'
            '<th>Direct-image blur rms px</th><th class="l">Note</th>'
            '<th class="l">At pops: traced jump / map-predicted jump px</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def _examples_html(ex, cfg):
    if not ex:
        return ""
    bad = [e for e in ex if not e["control"]]
    ctl = [e for e in ex if e["control"]]
    def fig(e):
        w = e["warp"] or {}
        cap = (f"<b>{html.escape(e['lens'])}</b> · {html.escape(e['sensor'])}. "
               f"Worst landing error {_fmt(w.get('warp_max_px'))} px "
               f"({_fmt(w.get('warp_max_px_in_circle'))} px inside the image circle), "
               f"median {_fmt(w.get('warp_p50_px'))} px")
        if w.get("warp_no_landing"):
            cap += f"; {w['warp_no_landing']} requests deliver no light (red ×)"
        return _img(e["src"], f"warp grid {e['lens']}", cap + ".")
    return (f'<section><h2>Bad examples</h2><p>Each figure is a {cfg.warp_n}×{cfg.warp_n} grid of '
            'requested source positions across the whole frame (source_x and source_y from 0 to 1). '
            'The black lattice, at half transparency, is where you asked for the source. The red '
            'lattice is where the solved angle actually puts the beam, measured with the '
            'high-resolution reference probe. A correct map leaves the red lattice on top of the '
            'black one. Each pop tears it. The right-hand panel multiplies every displacement by '
            '10, so jitter of a few pixels shows too. The frame is the solid box; the dashed '
            'ellipse is the image circle.</p>'
            + "".join(fig(e) for e in bad)
            + ("<h3>For contrast: a clean lens</h3>" + "".join(fig(e) for e in ctl) if ctl else "")
            + "</section>")


def _chip(v, warn, crit):
    if v is None or not math.isfinite(v):
        return '<span class="chip">n/a</span>'
    cls = "crit" if v >= crit else "warn" if v >= warn else "good"
    return f'<span class="chip {cls}">{_fmt(v)}</span>'


def _img(src, alt, cap=None):
    if not src:
        return ""
    c = f"<figcaption>{cap}</figcaption>" if cap else ""
    return (f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}" loading="lazy">'
            f"{c}</figure>")


def write_html(cfg, out, summaries, figs, renders, failures, entries_meta, title):
    S = sorted(summaries, key=lambda s: -severity(s))
    rows = []
    for s in S:
        mix = ", ".join(f"{k} {v}" for k, v in s["branch_mix_in_frame"].items())
        bad = s["worst_pop_in_frame_px"] > cfg.pop_px
        rows.append(
            f'<tr class="{"bad" if bad else ""}"><td class="l">{html.escape(s["lens"])}</td>'
            f'<td class="l">{html.escape(s["sensor"])}</td>'
            f'<td data-v="{s["n_pops_in_frame"]}">{s["n_pops_in_frame"]}</td>'
            f'<td data-v="{s["worst_pop_in_frame_px"]}">{_chip(s["worst_pop_in_frame_px"], cfg.pop_px, 10 * cfg.pop_px)}</td>'
            f'<td data-v="{(s.get("warp") or {}).get("warp_max_px") or 0}">{_fmt((s.get("warp") or {}).get("warp_max_px"))}</td>'
            f'<td data-v="{s["n_steps_gt_8px_in_frame"]}">{s["n_steps_gt_8px_in_frame"]}</td>'
            f'<td data-v="{s["n_steps_gt_32px_in_frame"]}">{s["n_steps_gt_32px_in_frame"]}</td>'
            f'<td data-v="{s["jitter_rms_px_in_frame"] or 0}">{_fmt(s["jitter_rms_px_in_frame"], 2)}</td>'
            f'<td data-v="{s["worst_pop_in_circle_px"]}">{_fmt(s["worst_pop_in_circle_px"])}</td>'
            f'<td data-v="{s.get("split_px_frame_p95", 0)}">{_fmt(s.get("split_px_frame_p95"), 2)}</td>'
            f'<td data-v="{s.get("marker_px_frame_max", 0)}">{_fmt(s.get("marker_px_frame_max"), 2)}</td>'
            f'<td data-v="{s["n_reversals_in_frame"]}">{s["n_reversals_in_frame"]}</td>'
            f'<td data-v="{s["hysteresis_max_deg"] or 0}">{_fmt(s["hysteresis_max_deg"], 4)}</td>'
            f'<td data-v="{s["solve_ms_p50"]}">{_fmt(s["solve_ms_p50"], 1)}</td>'
            f'<td class="l">{html.escape(mix)}</td></tr>')
    table = (
        '<div class="tablebox"><table class="sortable"><thead><tr>'
        '<th class="l">Lens</th><th class="l">Sensor</th><th>Pops in frame</th>'
        '<th>Worst pop px</th><th>Warp grid worst px</th><th>Steps &gt;8 px</th><th>Steps &gt;32 px</th><th>Jitter rms px</th><th>Worst pop in circle px</th><th>Split p95 px</th>'
        '<th>Marker err max px</th><th>Reversals</th><th>Hysteresis °</th><th>Solve ms p50</th>'
        '<th class="l">Branch mix (in frame)</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table></div>")

    findings = ""
    fpath = out / "findings.html"
    if fpath.exists():
        findings = f'<section class="findings">{fpath.read_text(encoding="utf-8")}</section>'

    n_lens = len({s["lens"] for s in S})
    n_sens = len({s["sensor"] for s in S})
    n_bad = sum(1 for s in S if s["worst_pop_in_frame_px"] > cfg.pop_px)
    lens_bad = sorted({s["lens"] for s in S if s["worst_pop_in_frame_px"] > cfg.pop_px})

    # Per-lens sections, worst first.
    lens_order = []
    for s in S:
        if s["lens"] not in lens_order:
            lens_order.append(s["lens"])
    secs, toc = [], []
    for lens in lens_order:
        ls = [s for s in S if s["lens"] == lens]
        worst = ls[0]
        anchor = "lens-" + "".join(c if c.isalnum() else "-" for c in lens)
        toc.append(f'<a href="#{anchor}">{html.escape(lens[:40])}</a>')
        f = figs["lens"].get(lens, {})
        meta = entries_meta.get(lens, {})
        alias = (f' · aliases: {html.escape(", ".join(meta.get("aliases", [])))}'
                 if meta.get("aliases") else "")
        parts = [f'<div class="lens" id="{anchor}"><h3>{html.escape(lens)}</h3>'
                 f'<div class="meta">{html.escape(meta.get("group", ""))}{alias} · '
                 f'worst: {html.escape(worst["sensor"])} {_fmt(worst["worst_pop_in_frame_px"])} px · '
                 f'image circle {worst["image_circle_w"]:.1f}×{worst["image_circle_h"]:.1f} mm</div>']
        parts.append(_img(f.get("multiples"), f"{lens} per-sensor maps",
                          "Top: which solve branch produced the angle. Bottom: worst step error "
                          "to a neighbouring grid cell, % of the step (blank where the answer is a "
                          "continuation or fallback, which this map does not judge). Solid box = "
                          "frame, dashed = image circle."))
        for sensor, d in f.get("detail", {}).items():
            parts.append(f'<details{" open" if worst["worst_pop_in_frame_px"] > cfg.pop_px else ""}>'
                         f'<summary>{html.escape(sensor)} — scrub lines, maps, worst pop</summary>')
            parts.append(_img(d.get("warp"), "warp grid",
                              "Black: the 20×20 grid of requested source positions. Red: where each "
                              "request's solved angle actually lands the beam. Right panel magnifies "
                              "every displacement ×10."))
            parts.append(_img(d.get("strips"), "scrub strips"))
            parts.append(_img(d.get("maps"), "maps"))
            parts.append(_img(d.get("anatomy"), "pop anatomy"))
            parts.append("</details>")
        for s in ls:
            r = renders.get((lens, s["sensor"]))
            if not r:
                continue
            for w in r["windows"]:
                parts.append(_img(_rel(w["figure"], out) if w["figure"] else None, "render filmstrip",
                                  f"{html.escape(s['sensor'])}: ghost-change ratio at the pop "
                                  f"{_fmt(w['ghost_change_ratio'])}×, traced direct-image jump "
                                  f"{_fmt(w['direct_jump_px'])} px."))
            tr = r.get("truth") or []
            if tr:
                t = _truth_stats(tr)
                parts.append(f'<p class="meta">{html.escape(s["sensor"])} truth line (main diagonal, '
                             f'11 renders): traced direct image vs marker, in circle — max '
                             f'{_fmt(t["max"])} px, median {_fmt(t["med"])} px; direct-image blur '
                             f'{_fmt(t["spread"])} px rms'
                             f'{" — DEFOCUSED at the sensor plane, so its centroid is not a placement measure" if t["defocused"] else ""}.</p>')
        if ls[0]["top_pops"]:
            prow = "".join(
                f'<tr><td class="l">{html.escape(s["sensor"])}</td><td class="l">{html.escape(p["line_name"])}</td>'
                f'<td>{p["sx"]:.3f}, {p["sy"]:.3f}</td><td>{_fmt(p["size_px"])}</td>'
                f'<td>{_fmt(p["dth_deg"], 3)}</td><td class="l">{p["from_branch"]} → {p["to_branch"]}</td>'
                f'<td>{"yes" if p["in_circle"] else "no"}</td><td>{"yes" if p["in_frame"] else "no"}</td></tr>'
                for s in ls for p in s["top_pops"][:4])
            parts.append('<div class="tablebox"><table><thead><tr><th class="l">Sensor</th>'
                         '<th class="l">Line</th><th>At (sx, sy)</th><th>Size px</th><th>Δθ °</th>'
                         '<th class="l">Branch</th><th>In circle</th><th>In frame</th></tr></thead>'
                         f'<tbody>{prow}</tbody></table></div>')
        parts.append("</div>")
        secs.append("".join(parts))

    fail = ""
    if failures:
        fail = ("<section><h2>Failures</h2><ul>" + "".join(
            f"<li><code>{html.escape(str(a))}</code> / {html.escape(str(b))}: {html.escape(str(c))}</li>"
            for a, b, c in failures) + "</ul></section>")

    ov = figs["overview"]
    doc = f"""<title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600&family=JetBrains+Mono:wght@400;600&family=Source+Sans+3:wght@400;600&display=swap">
<style>{_CSS}</style>
<div class="wrap">
<header style="display:flex;flex-direction:column;gap:10px">
  <div class="eyebrow">Ghostlight · source map · {html.escape(cfg.profile)} profile</div>
  <h1>{html.escape(title)}</h1>
  <p>{n_lens} lenses × {n_sens} sensors. Each (lens, sensor) pair is scrubbed along
  {len(cfg.h_lines) + len(cfg.v_lines) + (2 if cfg.diagonals else 0)} lines at a step of {cfg.step}
  (screen fraction) and over a {cfg.grid}×{cfg.grid} grid, from {cfg.range_lo} to {cfg.range_hi}.
  A <b>pop</b> is a step where the source moves on screen by more than {cfg.pop_px} px
  (at {cfg.ref_width_px} px wide) beyond what the user asked for, judged with the solve's own
  Jacobian. <b>{n_bad}</b> of {len(S)} pairs pop inside the frame, across
  <b>{len(lens_bad)}</b> lenses.</p>
</header>
{findings}
{_examples_html(figs.get("warp_examples", []), cfg)}
<section><h2>Overview</h2>
{_img(ov.get("pops"), "worst pop matrix", "Lens × sensor. Number = worst in-frame pop in px; brackets = how many in-frame steps popped.")}
{_img(ov.get("split"), "split matrix", "How far the starburst/veil splat sits from the traced ghost/gate centre.")}
{_img(ov.get("marker"), "marker matrix", "How far the traced landing sits from where the user put the red marker (17-cell probe).")}
<p class="meta">Click a column heading to sort.</p>
{table}
</section>
{"<section><h2>Traced truth (GPU)</h2><p>Where the lens actually puts the beam, from the film-gate pass's fully traced direct image, rendered at 11 points along the main diagonal and on both sides of the worst pops. The last column checks the map metric: the jump the pixels show against the jump the map predicts.</p>" + truth_table(renders) + "</section>" if renders else ""}
<section><h2>Per lens</h2><nav class="toc">{"".join(toc)}</nav>{"".join(secs)}</section>
{fail}
<section><h2>Run configuration</h2><pre>{html.escape(cfg.to_json())}</pre></section>
</div>
<script>{_JS}</script>
"""
    (out / "report.html").write_text(doc, encoding="utf-8")


def write(cfg, out, summaries, per_task, renders, failures, entries_meta, warps=None,
          title="Source Scrub Audit"):
    out = pathlib.Path(out)
    figs = make_figures(cfg, out, summaries, per_task, renders, warps)
    rjson = {f"{k[0]} / {k[1]}": {
        "windows": [{kk: vv for kk, vv in w.items() if kk != "figure"} | {"figure": _rel(w["figure"], out)}
                    for w in v["windows"]],
        "truth": v["truth"]} for k, v in renders.items()}
    (out / "results.json").write_text(json.dumps(_jsonable(dict(
        config=json.loads(cfg.to_json()), summaries=summaries, renders=rjson,
        failures=failures, figures=figs)), indent=1), encoding="utf-8")

    S = sorted(summaries, key=lambda s: -severity(s))
    md = ["# Source scrub audit", "",
          f"profile `{cfg.profile}`, pop threshold {cfg.pop_px} px at {cfg.ref_width_px} wide", "",
          "| lens | sensor | pops in frame | worst px | worst in circle px | split p95 px | branches |",
          "|---|---|---:|---:|---:|---:|---|"]
    for s in S:
        md.append(f"| {s['lens']} | {s['sensor']} | {s['n_pops_in_frame']} | "
                  f"{_fmt(s['worst_pop_in_frame_px'])} | {_fmt(s['worst_pop_in_circle_px'])} | "
                  f"{_fmt(s.get('split_px_frame_p95'), 2)} | "
                  f"{', '.join(f'{k} {v}' for k, v in s['branch_mix_in_frame'].items())} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_html(cfg, out, summaries, figs, renders, failures, entries_meta, title)
