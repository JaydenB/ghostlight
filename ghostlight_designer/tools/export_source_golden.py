"""Export golden extended-source samples from the Python `ghostlight.source_sampling`.

design/source_sampling.cpp is a port of that module and of the old Designer's
`build_shape_offsets`; tests/design/test_source_sampling.cpp checks it against
the rows written here.

Run from outside the repo root (a Python started in the root imports the
core folder `ghostlight/` as an empty namespace package):

    set PYTHONPATH=C:\\coding\\ghostlight\\ghostlight\\bindings\\python
    python tools\\export_source_golden.py <out.json>
"""
import json
import math
import sys

from ghostlight import source_sampling as ss

# (name, shape, width_deg, height_deg, rotation_deg, sides, samples): the
# old panel's build_shape_offsets inputs.
CASES = [
    ("point", "point", 1.0, 1.0, 0.0, 6, 64),
    ("circle_64", "circle", 1.0, 1.0, 30.0, 6, 64),
    ("circle_7", "circle", 3.0, 3.0, 0.0, 6, 7),
    ("circle_1", "circle", 3.0, 3.0, 0.0, 6, 1),
    ("rect_64", "rect", 2.0, 0.5, 0.0, 6, 64),
    ("rect_rot", "rect", 2.0, 0.5, 33.0, 6, 50),
    ("square_rot", "square", 1.5, 1.5, 45.0, 6, 64),
    ("polygon_6", "polygon", 2.0, 2.0, 0.0, 6, 64),
    ("polygon_5_rot", "polygon", 4.0, 4.0, 17.0, 5, 200),
    ("big_circle", "circle", 45.0, 45.0, 0.0, 6, 1024),
]


def build(shape, w, h, rot, sides, n):
    # The old panel's build_shape_offsets, with its clamps (sizes 0.01..45,
    # samples 1..1024).
    if shape == "point":
        return ss.sample_point()
    n = max(1, min(1024, int(n)))
    half_w = math.radians(max(0.01, min(45.0, float(w)))) * 0.5
    half_h = math.radians(max(0.01, min(45.0, float(h)))) * 0.5
    if shape == "circle":
        return ss.sample_disk(half_w, n=n)
    if shape == "square":
        off = ss.sample_square(half_w, n=n)
    elif shape == "polygon":
        off = ss.sample_polygon(half_w, int(sides), n=n)
    else:
        off = ss.sample_rect(half_w, half_h, n=n)
    return ss.rotate_offsets(off, math.radians(float(rot)))


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = []
    for name, shape, w, h, rot, sides, n in CASES:
        rows = build(shape, w, h, rot, sides, n)
        out.append({
            "name": name, "shape": shape, "width_deg": w, "height_deg": h,
            "rotation_deg": rot, "sides": sides, "samples": n,
            "rows": [[float(v) for v in r] for r in rows],
        })
    with open(argv[1], "w", encoding="utf-8") as f:
        json.dump({"source": "ghostlight.source_sampling", "cases": out}, f, indent=1)
        f.write("\n")
    print(f"wrote {len(out)} cases to {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
