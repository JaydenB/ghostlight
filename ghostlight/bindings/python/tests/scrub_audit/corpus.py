"""Which lenses the audit sweeps.

Everything under ``lenses/`` (including untracked study prescriptions -- they
are lenses a user can open) plus the test fixtures that are real optical
designs.  Parser fixtures that are not meaningful optics are excluded, as is
the deliberately malformed ``bad_pivot_dangling.lens``.

Lenses whose optical geometry is identical (e.g. the THALIA "Character" and
"Neutral" variants, which differ only in coatings) produce identical source
maps, because the map traces geometry only.  They are swept once and the other
file names are recorded as aliases.
"""
import fnmatch
import hashlib
from dataclasses import dataclass, field

from . import ensure_paths

ensure_paths()

from _corpus import FIXTURES_DIR, LENSES_DIR  # noqa: E402

# Fixtures that are parser/pivot test cases rather than optical designs.
EXCLUDED_FIXTURES = {
    "bad_pivot_dangling.lens",     # deliberately malformed
    "doublet_with_pivot.lens",     # == example_doublet.lens plus a pivot
    "relative_chain.lens",         # synthetic relative-position chain
}


@dataclass
class LensEntry:
    id: str                 # short unique id used in file names
    path: str               # absolute path
    group: str              # library sub-folder, or "fixture"
    aliases: list = field(default_factory=list)


def _group_of(p):
    if p.is_relative_to(FIXTURES_DIR):
        return "fixture"
    rel = p.relative_to(LENSES_DIR)
    return rel.parts[0] if len(rel.parts) > 1 else "library"


def _discover(include_fixtures=True):
    paths = sorted(LENSES_DIR.rglob("*.lens"))
    if include_fixtures:
        paths += sorted(p for p in FIXTURES_DIR.glob("*.lens")
                        if p.name not in EXCLUDED_FIXTURES)
    return paths


def geometry_fingerprint(lens):
    """Hash of everything the source map can see: surface geometry, media and
    stop shape.  Coatings are deliberately left out -- the map does not trace
    them -- so coating-only variants collapse onto one entry."""
    h = hashlib.sha1()
    for s in lens.surfaces:
        for name in sorted(dir(s)):
            if name.startswith("_") or name in _NOT_GEOMETRY:
                continue
            v = getattr(s, name)
            if callable(v):
                continue
            h.update(name.encode())
            h.update(repr(_canon(v)).encode())
    return h.hexdigest()


def _canon(v, depth=0):
    """A stable, comparable form of a bound value (pybind objects have
    address-bearing reprs, so recurse into their public fields)."""
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_canon(x, depth + 1) for x in v]
    if depth > 3:
        return type(v).__name__
    try:
        return int(v)               # pybind enums
    except Exception:
        pass
    out = {}
    for n in sorted(dir(v)):
        if n.startswith("_"):
            continue
        try:
            x = getattr(v, n)
        except Exception:
            continue
        if callable(x):
            continue
        out[n] = _canon(x, depth + 1)
    return (type(v).__name__, out)


# Surface attributes that cannot change where a ray lands.
_NOT_GEOMETRY = {"coating"}


def discover(patterns=None, include_fixtures=True, dedupe=True, load=None):
    """Return [LensEntry].  ``patterns`` are fnmatch globs against the file
    name or the path relative to its root; ``load`` is the loader used for
    de-duplication (ghostlight.OpticalSystem.load)."""
    if load is None:
        import ghostlight
        load = ghostlight.OpticalSystem.load

    entries, seen_ids, by_fp = [], set(), {}
    for p in _discover(include_fixtures):
        rel = (p.relative_to(FIXTURES_DIR) if p.is_relative_to(FIXTURES_DIR)
               else p.relative_to(LENSES_DIR)).as_posix()
        if patterns and not any(fnmatch.fnmatchcase(p.name, pat) or fnmatch.fnmatchcase(rel, pat)
                                for pat in patterns):
            continue
        group = _group_of(p)
        stem = p.stem
        # Ids become file names, and Windows file names are case-insensitive
        # (helios44.lens fixture vs Helios44.lens library).
        lid = stem if stem.lower() not in seen_ids else f"{group}_{stem}"
        try:
            lens = load(str(p))
        except Exception as e:      # recorded as a finding, not a crash
            entries.append(LensEntry(lid, str(p), group + ":LOAD_FAILED:" + str(e)[:120]))
            seen_ids.add(lid.lower())
            continue
        if dedupe:
            fp = geometry_fingerprint(lens)
            if fp in by_fp:
                by_fp[fp].aliases.append(rel)
                continue
        e = LensEntry(lid, str(p), group)
        seen_ids.add(lid.lower())
        entries.append(e)
        if dedupe:
            by_fp[fp] = e
    return entries
