"""Textures are not geometry: measuring a lens ignores image masks.

An image on a surface (front-glass dirt, a picture-drawn iris) is a hard
mask in the trace, so a single dark pixel on the axis used to kill every
calibration probe: focal length, entrance pupil and f-number all came back 0,
and the render lost its starburst scale and light placement. Calibration now
measures the surfaces alone (surfaces_only), with each image surface as its
plain clear circle; renders still block rays at the image.
"""
import numpy as np
import pytest

import ghostlight
from _corpus import lens_path

FIELDS = ("focal_length_x", "focal_length_y",
          "entrance_pupil_semi_x", "entrance_pupil_semi_y",
          "f_number_x", "f_number_y")


def _dirt(n=33):
    """White, with a black pixel at the exact centre and specks along the
    vertical diameter: the worst case for probes that start on the axis."""
    img = np.ones((n, n), dtype=np.float32)
    c = n // 2
    img[c, c] = 0.0
    for dy in (3, 7, 12):
        img[c + dy, c] = 0.0
        img[c - dy, c] = 0.0
    return img


def _with_image(lens, index, pixels):
    s = lens.surfaces[index]
    s.aperture_shape = ghostlight.ApertureShape.IMAGE
    s.aperture_semi_diameter = s.semi_aperture
    img = ghostlight.ApertureImage()
    img.pixels = pixels
    img.semi_diameter = s.semi_aperture
    lens.aperture_images[index] = img
    return lens


@pytest.fixture
def helios():
    return ghostlight.OpticalSystem.load(str(lens_path("Helios44.lens")))


def test_front_dirt_does_not_change_the_calibration(helios):
    clean = ghostlight.calibrate_lens(helios)
    dirty = ghostlight.calibrate_lens(_with_image(helios, 0, _dirt()))
    assert clean.f_number_y > 1.0
    for name in FIELDS:
        assert getattr(dirty, name) == getattr(clean, name), name


def test_an_image_iris_calibrates_as_its_clear_circle(helios):
    stop = next(i for i, s in enumerate(helios.surfaces) if s.is_stop)
    clean = ghostlight.calibrate_lens(helios)
    drawn = ghostlight.calibrate_lens(_with_image(helios, stop, _dirt()))
    for name in FIELDS:
        assert getattr(drawn, name) == getattr(clean, name), name


def _centroid(out):
    img = out["ghost_r"] + out["ghost_g"] + out["ghost_b"]
    total = float(img.sum())
    ys, xs = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return total, float((xs * img).sum() / total), float((ys * img).sum() / total)


def test_a_dirty_front_still_renders_where_the_clean_lens_does(helios):
    cfg = ghostlight.PointFlareConfig()
    cfg.source_x = 0.7
    cfg.source_y = 0.35
    cfg.spectral_samples = 4
    cfg.ray_grid = 64
    w, h = 96, 64
    clean_total, cx, cy = _centroid(helios.render_point_flare(w, h, cfg))
    dirty = _with_image(ghostlight.OpticalSystem.load(str(lens_path("Helios44.lens"))), 0, _dirt())
    dirty_total, dx, dy = _centroid(dirty.render_point_flare(w, h, cfg))
    assert clean_total > 0.0
    # The dirt blocks a few rays, so slightly less light, in the same place.
    assert 0.5 * clean_total < dirty_total <= clean_total * 1.001
    assert abs(dx - cx) < 1.0 and abs(dy - cy) < 1.0
