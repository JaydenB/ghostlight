"""Scrub gates for the source-position map.

Scrubbing source_x / source_y in the designer must move the flare smoothly:
neighbouring source positions must solve to neighbouring angles.  These gates
run a small slice of the scrub audit (tests/scrub_audit) in-process.

Gates the current solve is KNOWN to fail are marked ``xfail(strict=True)``
with the measured failure in the reason.  That records the bug without
turning the suite red, and the strict flag makes a fix visible: the moment a
gate starts passing, pytest reports XPASS-as-failure so the marker gets
removed.  Full-library runs are opt-in: ``pytest -m scrub`` (slow).

Measured 2026-10-02 against the pre-fix solve (see run_scrub_audit.py).
"""
import math

import numpy as np
import pytest

from scrub_audit import metrics, sweep
from scrub_audit.config import AuditConfig, build
from scrub_audit.sensors import BY_NAME
from _corpus import lens_path

SUPER35 = BY_NAME["super 35"]

# One horizontal line through the axis and the anti-diagonal (which runs
# through the bottom-left frame corner, where deep-stop lenses hand over
# between continuation and solve).  0.01 is the designer slider's step.
_CFG = AuditConfig(profile="pytest", lenses=[], sensors=["Super 35"], step=0.01,
                   h_lines=[0.5], v_lines=[], diagonals=True, grid=0,
                   hysteresis=True, landing=False, workers=1, figures="none")

CLEAN = ["DoubleGauss.lens", "00081_zeiss_100mm.lens",
         "AtlasLensCo_40mm_F3.0_1.5x_US12379576B2_Table1.lens"]
# Fixed by keeping solves inside the image circle and starting the
# continuation's anchor search from its seed (source_map.cpp, 3 Oct 2026):
# before that, the frame corner jumped ~300 px on the hand-over.
FIXED = ["zodiac1.lens"]
BROKEN = {
    "sirui_75mm_133xANA_f1_8_Modified2x_v01.lens":
        "angle jitters within the 1%-of-frame accept bar on most steps; best-iterate commits",
    "Cooke_50mm_F3_2x_US9341827B2.lens": "accept-bar jitter, ~10 px steps across the frame",
}

_cache = {}


def _scrub(name):
    """Summary + per-line metrics for one lens on the Super 35 frame."""
    if name in _cache:
        return _cache[name]
    import ghostlight
    import tempfile
    from dataclasses import asdict
    entry = dict(id=pathlib_stem(name), path=str(lens_path(name)), group="test", aliases=[])
    with tempfile.TemporaryDirectory() as d:
        man = sweep.run_task((entry, asdict(SUPER35), asdict(_CFG), d))
        R = sweep.load_raw(man["raw"])
    s, lines, _ = metrics.summarize(R, man, _CFG)
    _cache[name] = (s, lines, man)
    return _cache[name]


def pathlib_stem(name):
    return name.rsplit(".", 1)[0]


def _pop_gate(name):
    s, _, _ = _scrub(name)
    assert s["n_pops_in_frame"] == 0, (
        f"{name}: {s['n_pops_in_frame']} in-frame pops, worst {s['worst_pop_in_frame_px']:.1f} px "
        f"at 1920 wide; transitions {s['pop_transitions']}; first {s['top_pops'][:1]}")


# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", CLEAN + FIXED)
def test_scrub_is_smooth_on_clean_lenses(name):
    """Lenses whose map is well conditioned must not pop anywhere in frame."""
    _pop_gate(name)


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=why))
    for n, why in BROKEN.items()])
def test_scrub_is_smooth_on_difficult_lenses(name):
    """The reported bug: on these lenses the flare jumps between neighbouring
    source positions.  Flips to XPASS when the solve is fixed."""
    _pop_gate(name)


@pytest.mark.parametrize("name", CLEAN + FIXED + list(BROKEN))
def test_scrub_is_history_free(name):
    """Scrubbing back over the same positions must give bit-identical angles:
    the user drags both ways, and a history-dependent answer would make the
    flare land somewhere different on the way back."""
    s, lines, _ = _scrub(name)
    assert s["hysteresis_n_diff"] == 0, (
        f"{name}: {s['hysteresis_n_diff']} samples differ between forward and backward "
        f"scrubs (max {s['hysteresis_max_deg']:.5f} deg)")


@pytest.mark.parametrize("name", CLEAN + FIXED + list(BROKEN))
def test_no_axis_continuation_inside_image_circle(name):
    """Continuing from the optical axis (no anchor found) inside the image
    circle produces a wildly wrong angle; it must never happen there."""
    _, lines, _ = _scrub(name)
    code = sweep.BRANCH_CODE["CONTINUED_AXIS"]
    bad = sum(int(((m["branch"] == code) & m["in_circle"]).sum()) for m in lines)
    assert bad == 0, f"{name}: {bad} samples continued from the axis inside the image circle"


@pytest.mark.parametrize("name", CLEAN + FIXED + [
    pytest.param(n, marks=pytest.mark.xfail(
        strict=True, reason="best-iterate commits above the accept bar in frame"))
    if n.startswith("sirui") else n for n in BROKEN])
def test_no_best_iterate_commits_in_frame(name):
    """A best-iterate commit is an answer that did NOT meet the solve's own
    accept bar.  In frame it is a visible placement error."""
    _, lines, _ = _scrub(name)
    code = sweep.BRANCH_CODE["BEST_ITERATE"]
    bad = sum(int(((m["branch"] == code) & m["in_frame"]).sum()) for m in lines)
    assert bad == 0, f"{name}: {bad} in-frame samples committed a best iterate"


def test_branch_attribution_is_exposed():
    """The audit attributes each answer to a solve branch; the binding must
    expose it (otherwise every SOLVED answer reads as unattributed)."""
    import ghostlight
    lens = ghostlight.OpticalSystem.load(str(lens_path("DoubleGauss.lens")))
    d = ghostlight._ghostlight._solve_source_map(lens, lens.calibration(), 0.7, 0.4, 12.445, 9.33)
    assert d["branch"] in sweep.BRANCHES
    assert len(d["attempt_res"]) == 3
    assert isinstance(d["have_anchor"], bool)


# ---------------------------------------------------------------------------
@pytest.mark.scrub
def test_quick_profile_library_scrub(tmp_path, request):
    """Opt-in (``pytest -m scrub``): the audit's quick profile, every lens it
    names on two sensors, no in-frame pop above the threshold.  Expected to
    fail until the solve is fixed; run it to measure, not to gate."""
    if "scrub" not in (request.config.getoption("-m") or ""):
        pytest.skip("slow library scrub; select it with -m scrub")
    from scrub_audit import corpus, sensors
    cfg = build("quick", dict(workers=8, figures="none"))
    (tmp_path / "raw").mkdir()
    entries = corpus.discover(cfg.lenses, cfg.include_fixtures, cfg.dedupe_geometry)
    mans, failures = sweep.run_all(cfg, entries, sensors.resolve(cfg.sensors),
                                   tmp_path / "raw", log=lambda *_: None)
    assert not failures
    bad = []
    for man in mans:
        s, _, _ = metrics.summarize(sweep.load_raw(man["raw"]), man, cfg)
        if s["n_pops_in_frame"]:
            bad.append((s["lens"], s["sensor"], s["n_pops_in_frame"],
                        round(s["worst_pop_in_frame_px"], 1)))
    assert not bad, f"in-frame pops: {bad}"


# ---------------------------------------------------------------------------
# Warp grid: a lattice of requests across the whole frame, landed by the
# high-resolution reference probe (independent of the solve's 17-cell probe).
# ---------------------------------------------------------------------------
_WARP_N = 10
_WARP_TOL_PX = 2.0          # at 1920 px across the sensor; clean lenses measure <= 0.2
_warp_cache = {}


def _warp(name):
    if name in _warp_cache:
        return _warp_cache[name]
    import tempfile
    from dataclasses import asdict
    import ghostlight
    from scrub_audit import warp
    lens = ghostlight.OpticalSystem.load(str(lens_path(name)))
    c = lens.calibration()
    man = dict(lens=pathlib_stem(name), sensor=SUPER35.name, sensor_slug=SUPER35.slug,
               half_w=SUPER35.half_w, half_h=SUPER35.half_h,
               calib=dict(image_circle_semi_w=c.image_circle_semi_w,
                          image_circle_semi_h=c.image_circle_semi_h))
    cfg = AuditConfig(profile="pytest", warp_n=_WARP_N, workers=1)
    with tempfile.TemporaryDirectory() as d:
        warp.run_warp_task((dict(id=man["lens"], path=str(lens_path(name))), man, asdict(cfg), d))
        W = warp.load(d, man)
    _warp_cache[name] = (W, man, warp.summarize(W, man, cfg), cfg)
    return _warp_cache[name]


def _warp_gate(name):
    _, _, s, _ = _warp(name)
    assert s["warp_no_landing"] == 0, f"{name}: {s['warp_no_landing']} in-frame requests land no light"
    assert s["warp_max_px"] < _WARP_TOL_PX, (
        f"{name}: a {_WARP_N}x{_WARP_N} grid of requests lands up to {s['warp_max_px']:.1f} px "
        f"from where it was asked for (median {s['warp_p50_px']:.2f} px, limit {_WARP_TOL_PX} px)")


@pytest.mark.parametrize("name", CLEAN)
def test_warp_grid_lands_on_request_on_clean_lenses(name):
    """Every request on a lattice spanning the frame must land where it was
    asked for -- the whole-frame version of the marker check."""
    _warp_gate(name)


@pytest.mark.parametrize("name", [
    pytest.param("zodiac1.lens", marks=pytest.mark.xfail(
        strict=True, reason="frame corners are outside the image circle: they are extended, not "
                            "solved, so by design they do not land on the request")),
    pytest.param("sirui_75mm_133xANA_f1_8_Modified2x_v01.lens", marks=pytest.mark.xfail(
        strict=True, reason="probe bias: landings up to ~19 px off, median ~5 px")),
    pytest.param("Cooke_50mm_F3_2x_US9341827B2.lens", marks=pytest.mark.xfail(
        strict=True, reason="edge requests land ~41 px off; 3 deliver no light")),
])
def test_warp_grid_lands_on_request_on_difficult_lenses(name):
    _warp_gate(name)


def test_warp_grid_figure_renders(tmp_path):
    """The requested-vs-landed lattice figure the report uses draws and saves."""
    from scrub_audit import plots
    W, man, ws, cfg = _warp("DoubleGauss.lens")
    s = dict(lens=man["lens"], sensor=man["sensor"], half_w=man["half_w"], half_h=man["half_h"],
             image_circle_w=man["calib"]["image_circle_semi_w"],
             image_circle_h=man["calib"]["image_circle_semi_h"], warp=ws)
    out = plots.warp_grid(W, s, cfg, tmp_path / "warp.png")
    assert (tmp_path / "warp.png").stat().st_size > 10_000, out
