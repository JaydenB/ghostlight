"""Figures for the scrub audit (matplotlib, Agg).

Light chart surface; figures are embedded as PNGs in report.html.  Colour jobs:
  * branch identity -> fixed categorical slot per branch (never re-ordered)
  * magnitude (px)  -> one-hue sequential ramp on a log scale
Screen maps use raster orientation (sy grows DOWNWARD), matching the designer.
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, LogNorm  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

from .sweep import BRANCHES  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CRITICAL = "#d03b3b"

# Categorical slots, fixed per branch (entity -> colour, never by rank).
BRANCH_COLORS = {
    "ATTEMPT1": "#2a78d6",          # slot 1 blue
    "BEST_ITERATE": "#eb6834",      # slot 2 orange
    "ATTEMPT2": "#1baf7a",          # slot 3 aqua
    "CONTINUED_ANCHOR": "#eda100",  # slot 4 yellow
    "FALLBACK": "#e87ba4",          # slot 5 magenta
    "SOLVED(?)": "#008300",         # slot 6 green
    "ATTEMPT3": "#4a3aa7",          # slot 7 violet
    "CONTINUED_AXIS": "#e34948",    # slot 8 red
}
BRANCH_CMAP = ListedColormap([BRANCH_COLORS[b] for b in BRANCHES])
BRANCH_NORM = BoundaryNorm(np.arange(-0.5, len(BRANCHES) + 0.5), len(BRANCHES))

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
SEQ.set_bad(SURFACE)
SEQ.set_under("#f0efec")

COL_X = "#2a78d6"
COL_Y = "#eb6834"


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.titlesize": 10, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "legend.frameon": False, "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    })


_style()


def _save(fig, path, dpi=110):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _branch_legend(ax, present, loc="upper left", ncol=4):
    from matplotlib.patches import Patch
    h = [Patch(color=BRANCH_COLORS[BRANCHES[b]], label=BRANCHES[b]) for b in sorted(present)
         if 0 <= b < len(BRANCHES)]
    if h:
        ax.legend(handles=h, loc=loc, ncol=ncol, fontsize=7, handlelength=1.0,
                  columnspacing=0.8, borderaxespad=0.2)


def _frame_overlay(ax, s, extent_lo, extent_hi):
    """Frame rectangle and image-circle ellipse in screen-fraction coordinates."""
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=1.0, ls="-"))
    ew = s["image_circle_w"] / s["half_w"]       # full width in screen fractions
    eh = s["image_circle_h"] / s["half_h"]
    ax.add_patch(Ellipse((0.5, 0.5), ew, eh, fill=False, ec=INK2, lw=1.0, ls="--"))
    ax.set_xlim(extent_lo, extent_hi)
    ax.set_ylim(extent_hi, extent_lo)
    ax.set_aspect(s["half_h"] / s["half_w"])
    ax.grid(False)


# ---------------------------------------------------------------------------
def overview_matrix(summaries, key, title, path, count_key=None, unit="px", vmin=0.1):
    lenses = list(dict.fromkeys(s["lens"] for s in summaries))
    sensors = list(dict.fromkeys(s["sensor"] for s in summaries))
    M = np.full((len(lenses), len(sensors)), np.nan)
    C = np.zeros_like(M)
    for s in summaries:
        i, j = lenses.index(s["lens"]), sensors.index(s["sensor"])
        v = s.get(key)
        M[i, j] = v if v is not None and np.isfinite(v) else np.nan
        if count_key:
            C[i, j] = s.get(count_key) or 0
    fig, ax = plt.subplots(figsize=(1.15 * len(sensors) + 4.2, 0.27 * len(lenses) + 1.6))
    vmax = max(np.nanmax(M) if np.isfinite(M).any() else 1.0, vmin * 10)
    shown = np.where(M > vmin, M, vmin * 0.5)
    im = ax.imshow(shown, cmap=SEQ, norm=LogNorm(vmin=vmin, vmax=vmax), aspect="auto")
    for i in range(len(lenses)):
        for j in range(len(sensors)):
            v = M[i, j]
            if not np.isfinite(v):
                txt = "-"
            elif v < vmin:
                txt = "0" if v == 0 else f"{v:.2f}"
            else:
                txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
            if count_key and C[i, j]:
                txt += f" ({int(C[i, j])})"
            dark = np.isfinite(v) and v > math.sqrt(vmin * vmax) * 3
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.8,
                    color="#ffffff" if dark else INK)
    ax.set_xticks(range(len(sensors)), sensors, rotation=30, ha="right")
    ax.set_yticks(range(len(lenses)), [l[:48] for l in lenses])
    ax.grid(False)
    ax.set_title(title, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(unit)
    cb.outline.set_visible(False)
    return _save(fig, path)


# ---------------------------------------------------------------------------
def scrub_strips(man, R, lines, s, cfg, path):
    """One row per scrub line: solved angle, then step excess with pops."""
    n = len(lines)
    fig, axes = plt.subplots(n, 2, figsize=(13, 1.55 * n + 0.6), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1.35], hspace=0.55, wspace=0.12))
    for k, m in enumerate(lines):
        p = f"L{k}_"
        name = man["lines"][k]
        t = R[p + "sx"] if name.startswith(("H", "D")) else R[p + "sy"]
        ax0, ax1 = axes[k]
        ax0.plot(t, np.degrees(R[p + "ax"]), color=COL_X, label="angle x")
        ax0.plot(t, np.degrees(R[p + "ay"]), color=COL_Y, label="angle y")
        ax0.axvspan(0, 1, color=GRID, alpha=0.35, lw=0, zorder=0)
        ax0.set_ylabel("deg")
        ax0.set_title(name, loc="left", fontsize=9)
        if k == 0:
            ax0.legend(loc="upper left", ncol=2)

        ts = 0.5 * (t[:-1] + t[1:])
        size = np.maximum(m["size_px"], 1e-3)
        ax1.semilogy(ts, size, color=INK2, lw=0.9)
        ax1.axhline(cfg.pop_px, color=CRITICAL, lw=0.8, ls="--")
        ax1.axvspan(0, 1, color=GRID, alpha=0.35, lw=0, zorder=0)
        pop = m["pop"]
        if pop.any():
            ax1.scatter(ts[pop], size[pop], s=22, color=CRITICAL, zorder=4,
                        edgecolor=SURFACE, linewidth=0.8, label="pop")
        # branch ribbon along the bottom
        y0 = 2e-3
        ax1.scatter(t, np.full_like(t, y0), c=m["branch"], cmap=BRANCH_CMAP, norm=BRANCH_NORM,
                    marker="s", s=6, linewidths=0, zorder=3)
        ax1.set_ylim(1e-3, max(10 * cfg.pop_px, float(np.nanmax(size)) * 2))
        ax1.set_ylabel("step excess px")
        circ = m["in_circle"]
        if (~circ).any():
            ax1.fill_between(t, 1e-3, 1e9, where=~circ, color=MUTED, alpha=0.08, lw=0,
                             step="mid")
        npop = int((pop & m["step_in_frame"]).sum())
        ax1.set_title(f"{npop} pops in frame, worst {np.nanmax(np.where(m['step_in_frame'], m['size_px'], 0)):.1f} px",
                      loc="right", fontsize=8, color=INK2)
    present = set(np.unique(np.concatenate([m["branch"] for m in lines])).tolist())
    from matplotlib.patches import Patch
    h = [Patch(color=BRANCH_COLORS[BRANCHES[b]], label=BRANCHES[b]) for b in sorted(present)
         if 0 <= b < len(BRANCHES)]
    fig.legend(handles=h, loc="upper right", ncol=len(h), fontsize=7.5,
               bbox_to_anchor=(0.99, 0.995), title="branch ribbon", title_fontsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel("source position along line (screen fraction; shaded = in frame)")
    fig.suptitle(f"{s['lens']}  ·  {s['sensor']}  ({2*s['half_w']:.2f}×{2*s['half_h']:.2f} mm)  "
                 f"·  px at {cfg.ref_width_px} wide  ·  grey = outside image circle",
                 x=0.01, ha="left", fontsize=10.5)
    return _save(fig, path)


def maps(grid, s, cfg, path):
    lo, hi = float(grid["axis"][0]), float(grid["axis"][-1])
    ext = [lo, hi, hi, lo]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    ax = axes[0]
    ax.imshow(grid["branch"], cmap=BRANCH_CMAP, norm=BRANCH_NORM, extent=ext,
              interpolation="nearest")
    _frame_overlay(ax, s, lo, hi)
    ax.set_title("branch that produced the angle", loc="left")
    _branch_legend(ax, set(np.unique(grid["branch"]).tolist()), loc="lower left", ncol=2)

    ax = axes[1]
    v = np.where(grid["worst_rel"] > 0, grid["worst_rel"] * 100, np.nan)
    im = ax.imshow(v, cmap=SEQ, norm=LogNorm(vmin=0.5, vmax=max(200, np.nanmax(v) if np.isfinite(v).any() else 1)),
                   extent=ext, interpolation="nearest")
    _frame_overlay(ax, s, lo, hi)
    ax.set_title("worst neighbour step error, % of step", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)

    ax = axes[2]
    v = np.where(grid["marker_px"] > 0, grid["marker_px"], np.nan)
    im = ax.imshow(v, cmap=SEQ, norm=LogNorm(vmin=0.05, vmax=max(50, np.nanmax(v) if np.isfinite(v).any() else 1)),
                   extent=ext, interpolation="nearest")
    _frame_overlay(ax, s, lo, hi)
    ax.set_title("traced landing vs marker, px", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)

    ax = axes[3]
    r = np.where(grid["status"] == 0, grid["residual"] / s["accept_mm"], np.nan)
    im = ax.imshow(np.maximum(r, 1e-3), cmap=SEQ, norm=LogNorm(vmin=1e-3, vmax=max(10, np.nanmax(r) if np.isfinite(r).any() else 1)),
                   extent=ext, interpolation="nearest")
    _frame_overlay(ax, s, lo, hi)
    ax.set_title("solve residual / accept bar (solved only)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    for a in axes:
        a.set_xlabel("source_x")
    axes[0].set_ylabel("source_y")
    fig.suptitle(f"{s['lens']}  ·  {s['sensor']}   —  solid = frame, dashed = image circle",
                 x=0.01, ha="left", fontsize=10.5)
    return _save(fig, path)


def anatomy(man, R, lines, s, cfg, pop, path, half=18):
    """Close-up of one pop: angle, residual vs accept bar, probe evals, branch."""
    k, i0 = pop["line"], pop["i"]
    p = f"L{k}_"
    m = lines[k]
    a, b = max(0, i0 - half), min(m["n"], i0 + half + 2)
    name = man["lines"][k]
    t = (R[p + "sx"] if name.startswith(("H", "D")) else R[p + "sy"])[a:b]
    br = m["branch"][a:b]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.3, 1.2, 0.7], hspace=0.12))
    ax = axes[0]
    ax.plot(t, np.degrees(R[p + "ax"][a:b]), "-o", ms=3, color=COL_X, label="angle x")
    ax2 = ax.twinx()
    ax2.plot(t, np.degrees(R[p + "ay"][a:b]), "-o", ms=3, color=COL_Y, label="angle y")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.set_ylabel("angle x, deg", color=COL_X)
    ax2.set_ylabel("angle y, deg", color=COL_Y)
    tp = 0.5 * (t[i0 - a] + t[i0 - a + 1])
    for x in axes:
        x.axvline(tp, color=CRITICAL, lw=0.9, ls=":")
    ax.set_title(f"{s['lens']} · {s['sensor']} · {name} · pop {pop['size_px']:.1f} px "
                 f"({pop['from_branch']} → {pop['to_branch']})", loc="left", fontsize=9.5)

    ax = axes[1]
    acc = s["accept_mm"]
    res = R[p + "residual"][a:b]
    st = m["status"][a:b]
    ax.semilogy(t[st == 0], np.maximum(res[st == 0], 1e-6), "o", ms=4, color=INK2,
                label="committed residual (solved)")
    for j, col in zip(range(3), ("#2a78d6", "#1baf7a", "#4a3aa7")):
        key = p + f"attempt_res{j}"
        if key in R and np.isfinite(R[key][a:b]).any():
            v = R[key][a:b]
            v = np.where(v < 1e29, v, np.nan)
            ax.semilogy(t, np.maximum(v, 1e-6), "-", lw=1.0, color=col,
                        label=f"attempt {j + 1} best residual")
    ax.axhline(acc, color=CRITICAL, ls="--", lw=0.9, label=f"accept bar {acc:.3f} mm")
    ax.set_ylabel("mm")
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1.0), fontsize=7)

    ax = axes[2]
    ax.bar(t, R[p + "evals"][a:b], width=(t[1] - t[0]) * 0.8 if len(t) > 1 else 0.001,
           color=[BRANCH_COLORS[BRANCHES[x]] if 0 <= x < len(BRANCHES) else MUTED for x in br])
    ax.set_ylabel("probe evals")
    ax.set_xlabel("source position along line")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BRANCH_COLORS[BRANCHES[b]], label=BRANCHES[b])
                       for b in sorted(set(br.tolist())) if 0 <= b < len(BRANCHES)],
              loc="upper left", bbox_to_anchor=(1.08, 1.0), fontsize=7)
    return _save(fig, path)


def sensor_small_multiples(lens, items, cfg, path):
    """items: [(summary, grid)] for one lens, one column per sensor."""
    items = [it for it in items if it[1] is not None]
    if not items:
        return None
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n + 0.6, 5.4), squeeze=False)
    for j, (s, g) in enumerate(items):
        lo, hi = float(g["axis"][0]), float(g["axis"][-1])
        ext = [lo, hi, hi, lo]
        ax = axes[0][j]
        ax.imshow(g["branch"], cmap=BRANCH_CMAP, norm=BRANCH_NORM, extent=ext,
                  interpolation="nearest")
        _frame_overlay(ax, s, lo, hi)
        ax.set_title(f"{s['sensor']}\n{s['n_pops_in_frame']} pops, worst {s['worst_pop_in_frame_px']:.1f}px",
                     fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax = axes[1][j]
        v = np.where(g["worst_rel"] > 0, g["worst_rel"] * 100, np.nan)
        ax.imshow(v, cmap=SEQ, norm=LogNorm(vmin=0.5, vmax=200), extent=ext,
                  interpolation="nearest")
        _frame_overlay(ax, s, lo, hi)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0][0].set_ylabel("branch")
    axes[1][0].set_ylabel("step error %")
    present = set()
    for _, g in items:
        present |= set(np.unique(g["branch"]).tolist())
    fig.suptitle(lens, x=0.01, ha="left", fontsize=10.5)
    from matplotlib.patches import Patch
    h = [Patch(color=BRANCH_COLORS[BRANCHES[b]], label=BRANCHES[b]) for b in sorted(present)
         if 0 <= b < len(BRANCHES)]
    fig.legend(handles=h, loc="lower left", ncol=len(h), fontsize=7.5,
               bbox_to_anchor=(0.01, -0.02), title="branch", title_fontsize=7.5)
    return _save(fig, path)


def filmstrip(frames, path, title):
    """frames: [dict(img, label, marks=[(x,y,color,marker,label)], change)]"""
    n = len(frames)
    if n == 0:
        return None
    fig, axes = plt.subplots(2, n, figsize=(2.15 * n, 3.9), squeeze=False,
                             gridspec_kw=dict(hspace=0.25, wspace=0.04))
    peak = max(float(f["img"].max()) for f in frames) or 1.0
    for j, f in enumerate(frames):
        ax = axes[0][j]
        img = np.log1p(f["img"] / peak * 1e3) / math.log1p(1e3)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        h, w = f["img"].shape
        for (x, y, col, mk, _lab) in f.get("marks", []):
            if np.isfinite(x) and np.isfinite(y):
                if mk == "o":
                    ax.scatter([x * w], [y * h], s=40, marker=mk, facecolor="none",
                               edgecolor=col, linewidth=1.2)
                else:
                    ax.scatter([x * w], [y * h], s=70 if mk == "+" else 40, marker=mk,
                               color=col, linewidth=1.2)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f["label"], fontsize=7.5, color=CRITICAL if f.get("is_pop") else INK2)
        ax = axes[1][j]
        if j > 0:
            d = np.abs(f["img"] - frames[j - 1]["img"])
            ax.imshow(np.log1p(d / peak * 1e3) / math.log1p(1e3), cmap="magma", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_title(f"Δ {f.get('change', float('nan')):.2f}", fontsize=7.5,
                         color=CRITICAL if f.get("is_pop") else INK2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[1][0].axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9.5)
    return _save(fig, path, dpi=100)


# ---------------------------------------------------------------------------
def _lattice(ax, X, Y, color, alpha, lw, ms, zorder, label):
    """Draw an N x N lattice: dots plus the row and column lines joining them.
    NaN points break their lines, so a request with no landing leaves a gap."""
    for r in range(X.shape[0]):
        ax.plot(X[r, :], Y[r, :], "-", color=color, alpha=alpha, lw=lw, zorder=zorder)
    for c in range(X.shape[1]):
        ax.plot(X[:, c], Y[:, c], "-", color=color, alpha=alpha, lw=lw, zorder=zorder)
    ax.scatter(X.ravel(), Y.ravel(), s=ms, color=color, alpha=alpha, zorder=zorder + 1,
               linewidths=0, label=label)


def warp_grid(W, s, cfg, path, magnify=10.0):
    """Requested lattice (black, half transparent) vs where each request's
    solved angle actually lands (red).  Left: true scale.  Right: every
    displacement multiplied by `magnify`, so few-pixel jitter is visible."""
    from .warp import landed
    hw, hh = s["half_w"], s["half_h"]
    SX, SY = W["sx"], W["sy"]
    lx, ly = landed(W)
    LX, LY = 0.5 + 0.5 * lx / hw, 0.5 + 0.5 * ly / hh          # screen fractions
    missing = ~(np.isfinite(LX) & np.isfinite(LY))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4 * hh / hw + 1.3))
    # Grid spacing, in screen fractions: a magnified displacement bigger than
    # this would draw a line across the whole lattice, so those are left at
    # true scale and ringed instead.
    spacing = 1.0 / max(SX.shape[0] - 1, 1)
    true_d = np.hypot(LX - SX, (LY - SY) * hh / hw)
    too_big = np.isfinite(true_d) & (magnify * true_d > 1.5 * spacing)
    for k, ax in enumerate(axes):
        m = 1.0 if k == 0 else magnify
        mm = np.where(too_big, 1.0, m) if k == 1 else m
        PX, PY = SX + mm * (LX - SX), SY + mm * (LY - SY)
        ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=MUTED, lw=0.8))
        ew, eh = s["image_circle_w"] / hw, s["image_circle_h"] / hh
        ax.add_patch(Ellipse((0.5, 0.5), ew, eh, fill=False, ec=MUTED, lw=0.9, ls="--"))
        _lattice(ax, SX, SY, INK, 0.5, 0.8, 9, 2, "requested position")
        _lattice(ax, PX, PY, CRITICAL, 1.0, 1.1, 13, 4, "where the beam lands")
        if missing.any():
            ax.scatter(SX[missing], SY[missing], s=26, marker="x", color=CRITICAL,
                       linewidths=1.0, zorder=5, label="no light at the solved angle")
        if k == 1 and too_big.any():
            ax.scatter(PX[too_big], PY[too_big], s=70, facecolor="none", edgecolor=CRITICAL,
                       linewidths=1.0, zorder=5, label="too large to magnify (true scale)")
        pad = 0.06
        ax.set_xlim(-pad, 1 + pad)
        ax.set_ylim(1 + pad, -pad)           # raster orientation: source_y grows down
        ax.set_aspect(hh / hw)
        ax.grid(False)
        ax.set_xlabel("source_x")
        ax.set_title("true scale" if k == 0 else f"displacement ×{magnify:g}", loc="left")
    axes[0].set_ylabel("source_y")
    ws = s.get("warp") or {}
    sub = (f"landing error worst {_fmtpx(ws.get('warp_max_px'))}, median "
           f"{_fmtpx(ws.get('warp_p50_px'))} (at {cfg.ref_width_px} px wide)")
    if ws.get("warp_no_landing"):
        sub += f"; {ws['warp_no_landing']} requests deliver no light"
    fig.suptitle(f"{s['lens']}  ·  {s['sensor']}  ·  {SX.shape[0]}×{SX.shape[0]} requests  ·  {sub}",
                 x=0.01, ha="left", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    for hh_, ll_ in zip(h2, l2):
        if ll_ not in l:
            h.append(hh_)
            l.append(ll_)
    fig.legend(h, l, loc="upper left", ncol=4, bbox_to_anchor=(0.01, 0.955), fontsize=8)
    return _save(fig, path)


def _fmtpx(v):
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:.0f} px" if v >= 10 else f"{v:.1f} px"
