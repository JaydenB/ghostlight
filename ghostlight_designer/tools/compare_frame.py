"""Checks the app's settled frames against the Python binding's render.

The app's `frame.dump` command writes a frame's layers (.npy), its exact
render config and source samples (settings.json) and the lens (lens.lens).
This re-renders the same settings with `ghostlight.OpticalSystem.
render_source_flare`, calling it with the same chunks of source samples the
app used (settings.json "chunk_size"), and compares each layer.

GPU renders differ run to run by atomic-add order (about 1e-6), so the
tolerance comes from a measured floor: the binding renders twice, and the
app's frame must be within 4x that floor of the first render, or within
1e-5 of the layer's peak, whichever is larger. Total energy must agree to 1e-5.

    python tools/compare_frame.py <dump-dir> [...]
    python tools/compare_frame.py --run <app.exe> <script.json> <dump-root>

`--run` first runs the app on the script (which should frame.dump into
<dump-root>/<case>), then compares every case folder in <dump-root>.

Run from outside the repo root with the binding on PYTHONPATH (a Python
started in the root imports the core folder `ghostlight/` as an empty
namespace package):

    set PYTHONPATH=C:\\coding\\ghostlight\\ghostlight\\bindings\\python

Exit 0 when every layer matches, 1 when any doesn't, and 77 (ctest's
"skipped") when numpy or the ghostlight binding can't be imported.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

SKIPPED = 77
FLOOR_FACTOR = 4.0
PEAK_TOLERANCE = 1e-5
ENERGY_TOLERANCE = 1e-5

# Config fields that are enums in the binding, by field name.
ENUM_FIELDS = {
    "sensor_model": "SensorModel",
    "input_cs": "InputColorSpace",
    "output_cs": "OutputColorSpace",
    "aov_mode": "GhostAovMode",
    "starburst_engine": "StarburstEngine",
    "hurb_kick": "HurbKickDistribution",
    "lobe": "GateLobe",
}


def set_fields(gl, obj, values: dict):
    """Sets every field on a binding object. Nested structs are bound by
    value, so each is read, filled and assigned back."""
    for key, value in values.items():
        if not hasattr(obj, key):
            raise AttributeError(f"{type(obj).__name__} has no field {key!r}")
        if isinstance(value, dict):
            child = getattr(obj, key)
            if key == "ghost_filter":
                child.mode = getattr(gl.GhostFilter.Mode, value["mode"])
                child.pairs = [tuple(p) for p in value["pairs"]]  # assign whole
            else:
                set_fields(gl, child, value)
            setattr(obj, key, child)
        elif key in ENUM_FIELDS:
            setattr(obj, key, getattr(getattr(gl, ENUM_FIELDS[key]), value))
        else:
            setattr(obj, key, value)


def render(gl, np, lens, settings: dict, chunk_size: int | None):
    """The frame as the app renders it: source samples in chunks of
    `chunk_size` per core call, summed in order in float32 (the old Designer's
    progressive render did the same). None = one call with every sample."""
    cfg = gl.PointFlareConfig()
    set_fields(gl, cfg, settings["config"])
    offsets = np.asarray(settings["offsets"], dtype=np.float32).reshape(-1, 3)
    w, h = settings["width"], settings["height"]
    if not chunk_size or chunk_size >= len(offsets):
        return lens.render_source_flare(offsets, w, h, cfg)
    total = {}
    for i in range(0, len(offsets), chunk_size):
        out = lens.render_source_flare(np.ascontiguousarray(offsets[i:i + chunk_size]), w, h, cfg)
        for key, value in out.items():
            if not key.endswith(("_r", "_g", "_b")):
                continue
            plane = np.asarray(value, dtype=np.float32)
            total[key] = plane.copy() if key not in total else total[key] + plane
    return total


# Surface fields a lens override can change, set in this order (shape before
# blades, as the core's profile rebuild expects a polygon to have blades).
OVERRIDE_FIELDS = ("aperture_shape", "aperture_blades", "aperture_rotation_rad",
                   "aperture_curvature", "semi_aperture", "aperture_semi_diameter")


def apply_overrides(gl, np, lens, folder: Path, overrides: list) -> None:
    """System Properties' lens overrides: the stop (and any texture) as the
    app's frame used them. lens.lens is the lens file's own."""
    for o in overrides:
        surface = lens.surfaces[o["index"]]
        for key in OVERRIDE_FIELDS:
            setattr(surface, key, o[key])
        if "image" in o:
            img = gl.ApertureImage()
            img.pixels = np.load(folder / o["image"]).astype(np.float32)
            img.semi_diameter = o["image_semi_diameter"]
            lens.aperture_images[o["index"]] = img


def compare_case(gl, np, folder: Path) -> bool:
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    lens = gl.OpticalSystem.load(str(folder / settings["lens_file"]))
    apply_overrides(gl, np, lens, folder, settings.get("surface_overrides", []))
    chunk = settings.get("chunk_size")
    first = render(gl, np, lens, settings, chunk)
    second = render(gl, np, lens, settings, chunk)
    chunked = chunk and chunk < len(settings["offsets"])
    single = render(gl, np, lens, settings, None) if chunked else None
    ok = True
    print(f"{folder.name}: {settings['width']}x{settings['height']}, "
          f"{len(settings['offsets'])} source samples"
          f"{f' in chunks of {chunk}' if chunked else ''}, layers {settings['layers']}")

    # The binding must produce the same set of layers: a pass that is off is
    # never rendered by either.
    py_layers = [n for n in ("ghost", "starburst", "veil", "gate") if f"{n}_r" in first]
    if py_layers != settings["layers"]:
        print(f"  FAIL layers differ: app {settings['layers']}, binding {py_layers}")
        ok = False

    for name in settings["layers"]:
        for ch in "rgb":
            key = f"{name}_{ch}"
            app = np.load(folder / f"{key}.npy").astype(np.float64)
            a = np.asarray(first[key], dtype=np.float64).reshape(app.shape)
            b = np.asarray(second[key], dtype=np.float64).reshape(app.shape)
            peak = float(np.abs(a).max())
            floor = float(np.abs(a - b).max())
            diff = float(np.abs(app - a).max())
            allowed = max(FLOOR_FACTOR * floor, PEAK_TOLERANCE * peak)
            ea, eb = float(app.sum()), float(a.sum())
            energy = abs(ea - eb) / max(abs(eb), 1e-30)
            good = diff <= allowed and energy <= ENERGY_TOLERANCE
            print(f"  {'ok  ' if good else 'FAIL'} {key:12s} peak {peak:.4g}  "
                  f"app-py {diff:.3g}  py-py {floor:.3g}  allowed {allowed:.3g}  "
                  f"energy {energy:.2g}")
            ok = ok and good
            if single is not None:
                # For information: how far chunking moves the frame from one
                # call with every sample (different jitter and grid per call).
                c = np.asarray(single[key], dtype=np.float64).reshape(app.shape)
                print(f"       {'':12s} chunked vs one call: {float(np.abs(a - c).max()) / max(peak, 1e-30):.2g} of peak")
    return ok


def run_app(exe: str, script: str, root: Path) -> bool:
    if root.exists():
        shutil.rmtree(root)
    print(f"running {exe} --script {script}")
    result = subprocess.run([exe, "--script", script], timeout=1800)
    if result.returncode != 0:
        print(f"FAIL the app exited with {result.returncode}")
        return False
    return True


def main(argv: list[str]) -> int:
    try:
        import numpy as np
        import ghostlight as gl
        gl.PointFlareConfig  # noqa: B018 -- the compiled module, not an empty package
    except (ImportError, AttributeError) as e:
        print(f"SKIPPED: numpy or the ghostlight binding is not importable ({e})")
        return SKIPPED

    args = argv[1:]
    if args[:1] == ["--run"]:
        if len(args) != 4:
            print(__doc__)
            return 2
        exe, script, root = args[1], args[2], Path(args[3])
        if not run_app(exe, script, root):
            return 1
        folders = sorted(p for p in root.iterdir() if (p / "settings.json").exists())
    else:
        folders = [Path(a) for a in args]
    if not folders:
        print("FAIL no frames to compare")
        return 1
    results = [compare_case(gl, np, f) for f in folders]
    print(f"{sum(results)} of {len(results)} frames match the Python binding")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
