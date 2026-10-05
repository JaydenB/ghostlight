"""Sensor sizes the audit sweeps.

Copied, not imported, from the designer's preset table
(ghostlight_designer/ghostlight_designer/system_setup_data.py, SENSOR_PRESETS)
-- the bindings must not depend on the designer package.  Keep in sync by hand.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Sensor:
    name: str
    width_mm: float
    height_mm: float

    @property
    def half_w(self):
        return 0.5 * self.width_mm

    @property
    def half_h(self):
        return 0.5 * self.height_mm

    @property
    def slug(self):
        return "".join(c if c.isalnum() else "_" for c in self.name).strip("_").lower()


SENSORS = [
    Sensor("Super 35", 24.89, 18.66),
    Sensor("Alexa LF", 36.70, 25.54),
    Sensor("Alexa 65", 54.12, 25.58),
    Sensor("IMAX 15/70", 70.00, 48.50),
    Sensor("Full Frame", 35.60, 23.80),
    Sensor("VistaVision", 37.72, 24.92),
    Sensor("APS-C", 23.60, 15.60),
    Sensor("Micro 4/3", 17.30, 13.00),
    Sensor("Canon 5D Mark IV", 36.00, 24.00),
    # What the source-flare panel renders with when no project sensor is set
    # (sourceflare_panel/body.py, _resolve_render_dims).
    Sensor("Panel fallback 24x16", 24.00, 16.00),
]

BY_NAME = {s.name.lower(): s for s in SENSORS}
BY_SLUG = {s.slug: s for s in SENSORS}


def resolve(names):
    """Sensors by name or slug (case-insensitive); 'all' selects every one."""
    if names in (None, "all") or names == ["all"]:
        return list(SENSORS)
    out = []
    for n in names:
        key = n.strip().lower()
        s = BY_NAME.get(key) or BY_SLUG.get(key)
        if s is None:
            raise SystemExit(f"unknown sensor {n!r}; known: {[x.name for x in SENSORS]}")
        out.append(s)
    return out
