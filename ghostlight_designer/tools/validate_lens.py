"""Checks .lens files against lenses/schema/lens.schema.json.

The schema is JSON Schema draft 2020-12, which no C++ validator handles, so
this check runs in Python. ctest runs it on the lenses the tests write (see
tests/CMakeLists.txt):

    python tools/validate_lens.py <schema> <file-or-folder> ...

Exit 0 when every file is valid, 1 when any is not, and 77 (ctest's "skipped")
when the jsonschema package is missing. Install it with: pip install jsonschema
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SKIPPED = 77


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    try:
        import jsonschema
    except ImportError:
        print("SKIPPED: the jsonschema package is not installed (pip install jsonschema)")
        return SKIPPED

    schema = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    files: list[Path] = []
    for arg in argv[2:]:
        p = Path(arg)
        files.extend(sorted(p.rglob("*.lens")) if p.is_dir() else [p])
    if not files:
        print("No .lens files to check")
        return 1

    bad = 0
    for f in files:
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"FAIL {f}: {e}")
            bad += 1
            continue
        errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
        if errors:
            bad += 1
            print(f"FAIL {f}")
            for e in errors[:5]:
                where = "/".join(str(x) for x in e.absolute_path) or "(top)"
                print(f"  {where}: {e.message[:200]}")
    print(f"{len(files) - bad} of {len(files)} lens files match the schema")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
