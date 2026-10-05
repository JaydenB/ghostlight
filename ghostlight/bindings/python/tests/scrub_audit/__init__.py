"""Source-position scrub audit.

Sweeps every lens across several sensor sizes and many source positions, and
measures where the screen -> field-angle map (``solve_source_angle``) jumps
between neighbouring positions -- the "pop" a user sees when scrubbing
source_x / source_y in the designer.

Not a pytest module (nothing here is named ``test_*``).  Entry points:

  * ``tests/run_scrub_audit.py``   -- CLI; writes results, figures, report.html
  * ``tests/test_source_scrub.py`` -- pytest gates on the ``quick`` profile

Layout:

  config.py        AuditConfig + named profiles
  corpus.py        lens discovery
  sensors.py       sensor presets (copied from the designer)
  sweep.py         map-level sweep (CPU, one process per lens)
  ref_probe.py     high-resolution reference landing (independent of the solve)
  metrics.py       pure functions: raw samples -> pop / error metrics
  render_probe.py  render-level checks (GPU)
  plots.py         matplotlib figures
  report.py        results.json, summary.md, report.html
  baseline.py      bit-exact before/after snapshot of the solve
"""
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[1]
_PACKAGE_ROOT = _TESTS_DIR.parent


def ensure_paths():
    """Make ``ghostlight`` and ``_corpus`` importable the way conftest does.

    The in-tree package is only inserted when the compiled extension is present,
    so an installed wheel is not shadowed by the source stub.
    """
    pkg = _PACKAGE_ROOT / "ghostlight"
    built = any(pkg.glob("_ghostlight*.pyd")) or any(pkg.glob("_ghostlight*.so"))
    if built and str(_PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(_PACKAGE_ROOT))
    if str(_TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TESTS_DIR))


ensure_paths()
