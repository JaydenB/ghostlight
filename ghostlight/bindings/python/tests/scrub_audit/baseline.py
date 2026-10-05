"""Bit-exact snapshot of the solve, for proving a C++ change is inert.

``save`` copies a run's raw samples; ``compare`` checks every field the
pre-instrumentation binding reported is BIT-identical (float bit patterns, NaN
payloads included) in a later run.  Fields that exist only to diagnose
(timings, branch attribution) are ignored.
"""
import json
import pathlib
import shutil

import numpy as np

# Present in both the old and the instrumented binding, and must not move.
COMPARED = {"ax", "ay", "status", "residual", "anchor_ax", "anchor_ay", "anchor_x",
            "anchor_y", "J0", "J1", "J2", "J3", "evals", "screen_x", "screen_y",
            "land_x", "land_y", "ax_back", "ay_back", "ref_x", "ref_y", "sx", "sy"}


def save(raw_dir, dest):
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(pathlib.Path(raw_dir).glob("*.npz"))
    for f in files:
        shutil.copy2(f, dest / f.name)
    (dest / "baseline.json").write_text(json.dumps({"files": [f.name for f in files]}, indent=1))
    return len(files)


def _field(key):
    # "L3_land_x" -> "land_x", "G_ax" -> "ax"
    return key.split("_", 1)[1] if "_" in key else key


def compare(raw_dir, baseline_dir):
    """Return (n_compared_values, [mismatch descriptions])."""
    baseline_dir = pathlib.Path(baseline_dir)
    names = json.loads((baseline_dir / "baseline.json").read_text())["files"]
    n, bad = 0, []
    for name in names:
        new = pathlib.Path(raw_dir) / name
        if not new.exists():
            bad.append(f"{name}: missing from the new run")
            continue
        with np.load(baseline_dir / name) as a, np.load(new) as b:
            for key in a.files:
                if _field(key) not in COMPARED:
                    continue
                if key not in b.files:
                    bad.append(f"{name}:{key} missing")
                    continue
                x, y = a[key], b[key]
                if x.shape != y.shape:
                    bad.append(f"{name}:{key} shape {x.shape} vs {y.shape}")
                    continue
                xb = np.ascontiguousarray(x).view(np.uint8)
                yb = np.ascontiguousarray(y).view(np.uint8)
                n += x.size
                if not np.array_equal(xb, yb):
                    diff = np.nonzero(~((x == y) | (np.isnan(x) & np.isnan(y))))
                    bad.append(f"{name}:{key} differs at {len(diff[0])} of {x.size} "
                               f"(first {tuple(int(d[0]) for d in diff) if len(diff[0]) else '?'})")
    return n, bad
