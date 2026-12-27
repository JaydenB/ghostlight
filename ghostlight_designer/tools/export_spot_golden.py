"""Export golden spot-diagram numbers from the old Python Designer's maths.

Reproduces ghostlight_designer/evaluation_panels/spot_diagram/compute.py
(on branch main) through the `ghostlight` Python bindings, with its default
spec: F/d/C wavelengths, fields 0, 7 and 14 degrees in y, 4 rings x 8 fans,
pupil = front clear radius, launch 20 mm in front of the first vertex. RMS
is over all wavelengths together at defocus 0, as that panel's canvas does.

Run from outside the repo root (a Python started in the root imports the
core folder `ghostlight/` as an empty namespace package):

    set PYTHONPATH=C:\\coding\\ghostlight\\ghostlight\\bindings\\python
    python tools\\export_spot_golden.py <out.json> <lens.lens> [...]
"""
import json
import math
import sys

import ghostlight

WAVELENGTHS_NM = (486.13, 587.56, 656.27)
FIELDS_DEG = ((0.0, 0.0), (0.0, 7.0), (0.0, 14.0))
RINGS, FANS = 4, 8
LAUNCH_MARGIN_MM = 20.0


def samples():
    yield (0.0, 0.0)
    for i in range(1, RINGS + 1):
        r = i / RINGS
        for j in range(FANS):
            t = 2.0 * math.pi * j / FANS
            yield (r * math.cos(t), r * math.sin(t))


def spot(system):
    pupil = max(0.5, float(system.surfaces[0].semi_aperture))
    launch_z = float(system.surfaces[0].z) - LAUNCH_MARGIN_MM
    out = []
    for tx, ty in FIELDS_DEG:
        bx, by = math.tan(math.radians(tx)), math.tan(math.radians(ty))
        mag = math.sqrt(bx * bx + by * by + 1.0)
        d = ghostlight.Vec3f(bx / mag, by / mag, 1.0 / mag)
        xs, ys, total = [], [], 0
        for lam in WAVELENGTHS_NM:
            for u, v in samples():
                total += 1
                o = ghostlight.Vec3f(u * pupil, v * pupil, launch_z)
                path = ghostlight.trace_primary_ray_diagnostic(ghostlight.Ray(o, d, lam), system)
                if path is None or path.result.status.name != "OK":
                    continue
                xs.append(float(path.result.position.x))
                ys.append(float(path.result.position.y))
        n = len(xs)
        entry = {"field_deg": [tx, ty], "rays_total": total, "rays_passed": n}
        if n:
            cx, cy = sum(xs) / n, sum(ys) / n
            rms = math.sqrt(sum((x - cx) ** 2 + (y - cy) ** 2 for x, y in zip(xs, ys)) / n)
            entry.update({"centroid_mm": [cx, cy], "rms_mm": rms})
        out.append(entry)
    return out


def main():
    out_path, lenses = sys.argv[1], sys.argv[2:]
    result = {"source": "main:ghostlight_designer/evaluation_panels/spot_diagram/compute.py",
              "wavelengths_nm": WAVELENGTHS_NM, "rings": RINGS, "fans": FANS, "lenses": {}}
    for path in lenses:
        system = ghostlight.OpticalSystem.load(path)
        result["lenses"][path.replace("\\", "/").split("/lenses/")[-1]] = spot(system)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
