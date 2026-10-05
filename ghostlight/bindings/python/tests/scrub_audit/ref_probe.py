"""High-resolution reference landing, independent of the C++ solve.

The solve and ``_source_map_landing`` both measure the area-weighted survivor
mean of the renderers' spawn disc on a 17-cell grid, so on probe-limited and
deep-stop lenses they share the same ~100 um quantisation staircase.  This
module measures the same quantity at much higher resolution, so that "the
landing moved" can be separated from "the 17-cell probe's estimate moved".

Method: a coarse pass over the whole spawn disc finds where light survives; a
fine pass resamples just that window (dilated by a coarse cell).  Both passes
use uniform cells, so the mean is area-weighted.  Mirrors spawn_probe.cpp's
launch rule (disc of surfaces[0].semi_aperture, SPAWN_OFFSET ahead of the front
vertex, shifted by -SPAWN_OFFSET * tan(angle), masked by the stop's pupil
mask).  The pupil mask is the Python mirror in validation/probe_covered_field.py
(round / polygon / anamorphic aspect); it does not model blade curvature or
notches, which only matter for lenses whose stop uses them.
"""
import math
import sys

from . import _PACKAGE_ROOT

LAMBDA_D = 587.56
SPAWN_OFFSET = 20.0      # keep in sync with src/spawn_plane.h

_VALIDATION = _PACKAGE_ROOT.parents[2] / "validation"


def _pupil_mask_cls():
    if str(_VALIDATION) not in sys.path:
        sys.path.append(str(_VALIDATION))
    from probe_covered_field import PupilMask   # noqa: E402
    return PupilMask


class RefProbe:
    def __init__(self, lens, coarse=65, fine=49):
        import ghostlight
        self.g = ghostlight
        self.lens = lens
        self.mask = _pupil_mask_cls()(lens)
        self.front_R = lens.surfaces[0].semi_aperture
        self.z = lens.surfaces[0].z - SPAWN_OFFSET
        self.coarse = coarse
        self.fine = fine

    def _grid(self, u0, u1, v0, v1, n, dirn, sdx, sdy):
        g, R, z, mask = self.g, self.front_R, self.z, self.mask
        du, dv = (u1 - u0) / n, (v1 - v0) / n
        pts = []
        for j in range(n):
            v = v0 + (j + 0.5) * dv
            for i in range(n):
                u = u0 + (i + 0.5) * du
                if not mask.contains(u, v):
                    continue
                r = g.trace_primary_ray(
                    g.Ray(g.Vec3f(u * R + sdx, v * R + sdy, z), dirn, LAMBDA_D), self.lens)
                if r.status != g.TraceStatus.OK:
                    continue
                p = r.position
                if math.isfinite(p.x) and math.isfinite(p.y):
                    pts.append((u, v, p.x, p.y))
        return pts, du * dv

    def landing(self, ax, ay):
        """(x_mm, y_mm, surviving_area_in_disc_units) or None."""
        g = self.g
        bx, by = math.tan(ax), math.tan(ay)
        sdx, sdy = -SPAWN_OFFSET * bx, -SPAWN_OFFSET * by
        dirn = g.Vec3f(bx, by, 1.0).normalized()

        pts, _ = self._grid(-1.0, 1.0, -1.0, 1.0, self.coarse, dirn, sdx, sdy)
        if not pts:
            return None
        c = 2.0 / self.coarse * 1.5
        u0 = max(-1.0, min(p[0] for p in pts) - c)
        u1 = min(1.0, max(p[0] for p in pts) + c)
        v0 = max(-1.0, min(p[1] for p in pts) - c)
        v1 = min(1.0, max(p[1] for p in pts) + c)
        fine, cell = self._grid(u0, u1, v0, v1, self.fine, dirn, sdx, sdy)
        if not fine:
            return None
        n = len(fine)
        return (sum(p[2] for p in fine) / n, sum(p[3] for p in fine) / n, n * cell)
