"""Windowed render_source_flare tests — all require GPU.

A windowed render must match the full-frame render cropped to the window.
Which ghost rays can reach the window is decided by a probe, so a single
stray ray can be missed; tolerances allow that but not a missing ghost.
"""

import numpy as np
import pytest

import ghostlight
from ghostlight import source_sampling

from _corpus import lens_path

pytestmark = pytest.mark.gpu

W, H = 480, 270

PIXEL_TOL = 1e-3    # max per-pixel deviation, fraction of the window's peak
ENERGY_TOL = 1e-4   # deviation of the window's total energy
FLOOR_TOL = 1e-5    # GPU atomic-order floor

# (x, y, w, h): centre, corner, thin strip, box away from a centred source.
WINDOWS = [(120, 68, 240, 135), (20, 20, 80, 60), (0, 125, 480, 20), (350, 190, 100, 60)]


def _cfg(sx=0.5, sy=0.5, **kwargs):
    c = ghostlight.PointFlareConfig()
    c.source_x, c.source_y = sx, sy
    c.source_r = c.source_g = c.source_b = 10.0
    c.flare_gain = 5000.0
    c.ray_grid = 128
    c.spectral_samples = 6
    c.pupil_jitter = 2
    c.sensor_half_w = 12.0
    c.sensor_half_h = 12.0 * H / W
    for k, v in kwargs.items():
        setattr(c, k, v)
    return c


def _layers(out, prefix):
    return np.stack([out[prefix + "_r"], out[prefix + "_g"], out[prefix + "_b"]])


def _crop(img, win):
    x, y, w, h = win
    return img[:, y:y + h, x:x + w]


def _max_dev(a, b):
    peak = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-30)
    return float(np.abs(a - b).max()) / peak


def _assert_window_matches(got, ref, what):
    assert got.shape == ref.shape, what
    dev = _max_dev(got, ref)
    assert dev <= PIXEL_TOL, f"{what}: max pixel deviation {dev:.3g} of peak"
    energy = abs(float(got.sum()) - float(ref.sum())) / max(float(ref.sum()), 1e-30)
    assert energy <= ENERGY_TOL, f"{what}: energy deviation {energy:.3g}"


@pytest.fixture(scope="module")
def sirui():
    return ghostlight.OpticalSystem.load(
        str(lens_path("Sirui_75mm_F1.8_1.33x_EP3936919NWA1.lens")))


@pytest.fixture(scope="module")
def cooke():
    return ghostlight.OpticalSystem.load(
        str(lens_path("Cooke_SpeedPancro_50mm_F2_US2959102A.lens")))


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def test_window_buffers_cover_only_the_window(cooke):
    out = cooke.render_source_flare(source_sampling.sample_point(), W, H, _cfg(),
                                    window=(20, 30, 100, 50))
    assert (out["width"], out["height"]) == (100, 50)
    assert (out["x0"], out["y0"]) == (20, 30)
    assert out["ghost_r"].shape == (50, 100)


def test_no_window_reports_origin_zero(cooke):
    out = cooke.render_source_flare(source_sampling.sample_point(), 64, 48, _cfg())
    assert (out["x0"], out["y0"], out["width"], out["height"]) == (0, 0, 64, 48)


@pytest.mark.parametrize("win", [(-1, 0, 10, 10), (0, 0, 0, 10), (0, 0, 10, -1),
                                 (W - 5, 0, 10, 10), (0, H - 5, 10, 10)])
def test_window_outside_format_is_rejected(cooke, win):
    with pytest.raises(ValueError):
        cooke.render_source_flare(source_sampling.sample_point(), W, H, _cfg(), window=win)


# ---------------------------------------------------------------------------
# The window is the full-frame render, cropped
# ---------------------------------------------------------------------------

def test_window_equal_to_format_is_the_full_render(cooke):
    pt = source_sampling.sample_point()
    full = _layers(cooke.render_source_flare(pt, W, H, _cfg()), "ghost")
    same = _layers(cooke.render_source_flare(pt, W, H, _cfg(), window=(0, 0, W, H)), "ghost")
    assert _max_dev(full, same) <= FLOOR_TOL


@pytest.mark.parametrize("lens_name", ["sirui", "cooke"])
@pytest.mark.parametrize("src", [(0.5, 0.5), (0.3, 0.7), (0.85, 0.2)])
def test_window_matches_cropped_full_render(request, lens_name, src):
    lens = request.getfixturevalue(lens_name)
    pt = source_sampling.sample_point()
    cfg = _cfg(*src)
    full = _layers(lens.render_source_flare(pt, W, H, cfg), "ghost")
    for win in WINDOWS:
        got = _layers(lens.render_source_flare(pt, W, H, cfg, window=win), "ghost")
        _assert_window_matches(got, _crop(full, win), f"window {win}")


@pytest.mark.parametrize("overrides", [
    dict(pupil_jitter=0),                  # regular lattice
    dict(pupil_jitter=1),                  # jittered lattice
    dict(adaptive_sample_budgets=False),   # uniform concentrated budgets
    dict(concentrate_samples=False),       # no concentration
    dict(cull_dead_pairs=False),
    dict(spectral_samples=3),              # RGB path (no probe)
    dict(ray_grid=32),                     # budget floor above the sample count
])
def test_window_matches_across_sampling_modes(sirui, overrides):
    pt = source_sampling.sample_point()
    cfg = _cfg(0.3, 0.7, **overrides)
    full = _layers(sirui.render_source_flare(pt, W, H, cfg), "ghost")
    for win in WINDOWS[:2]:
        got = _layers(sirui.render_source_flare(pt, W, H, cfg, window=win), "ghost")
        _assert_window_matches(got, _crop(full, win), f"{overrides} window {win}")


def test_window_matches_for_an_extended_source(cooke):
    offs = source_sampling.sample_disk(np.radians(1.5) * 0.5, 16)
    cfg = _cfg(0.4, 0.6)
    full = _layers(cooke.render_source_flare(offs, W, H, cfg), "ghost")
    for win in WINDOWS:
        got = _layers(cooke.render_source_flare(offs, W, H, cfg, window=win), "ghost")
        _assert_window_matches(got, _crop(full, win), f"window {win}")


def test_window_crops_starburst_and_gate(cooke):
    pt = source_sampling.sample_point()
    cfg = _cfg(0.3, 0.3)
    d = cfg.diffraction
    d.starburst = True
    cfg.diffraction = d
    g = cfg.gate
    g.enabled = True
    cfg.gate = g
    full = cooke.render_source_flare(pt, W, H, cfg)
    win = (40, 20, 200, 120)
    got = cooke.render_source_flare(pt, W, H, cfg, window=win)
    for layer in ("starburst", "gate"):
        assert layer + "_r" in got
        _assert_window_matches(_layers(got, layer), _crop(_layers(full, layer), win), layer)
