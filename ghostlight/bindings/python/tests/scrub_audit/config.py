"""Audit configuration: every tunable in one dataclass, plus named profiles.

Precedence: profile defaults < --config JSON file < explicit CLI flags.
The resolved config is written into every run's output so a result can always
be reproduced.
"""
import json
from dataclasses import asdict, dataclass, field, fields, replace


@dataclass
class AuditConfig:
    profile: str = "standard"

    # --- what to sweep -----------------------------------------------------
    lenses: list = field(default_factory=list)        # fnmatch globs; [] = all
    include_fixtures: bool = True
    dedupe_geometry: bool = True
    sensors: list = field(default_factory=lambda: [
        "Super 35", "Full Frame", "Alexa LF", "Alexa 65", "IMAX 15/70",
        "Micro 4/3", "Panel fallback 24x16"])

    # --- scrub geometry (screen fractions, 0.5 = optical axis) --------------
    range_lo: float = -0.25
    range_hi: float = 1.25
    step: float = 0.002                 # designer slider is 0.01; drag is continuous
    h_lines: list = field(default_factory=lambda: [0.5, 0.25, 0.1])   # sy of horizontal lines
    v_lines: list = field(default_factory=lambda: [0.5, 0.75, 0.9])   # sx of vertical lines
    diagonals: bool = True
    grid: int = 41                      # N x N raster for heatmaps (0 = off)
    hysteresis: bool = True             # re-solve every line backwards
    landing: bool = True                # independent _source_map_landing per sample

    # --- high-resolution reference landing (Python, independent of the solve)
    ref_every: int = 0                  # every k-th line sample (0 = off)
    ref_coarse: int = 65                # coarse disc grid that finds the pupil
    ref_fine: int = 49                  # fine grid over the found pupil window

    # --- warp grid (requested lattice vs landed lattice) ---------------------
    warp_n: int = 20                    # N x N requests over source_x, source_y in [0, 1]
    warp_ref: bool = True               # land with the high-resolution reference probe
    warp_examples: int = 6              # worst pairs featured in the report (one per lens)

    # --- metrics -----------------------------------------------------------
    ref_width_px: int = 1920            # every distance is reported in px at this width
    pop_px: float = 2.0                 # a step whose excess displacement exceeds this is a pop
    pop_ratio: float = 4.0              # ...or whose angle step exceeds this x the local median
    pop_min_deg: float = 0.02           # ...and is at least this large (ignores noise at tiny steps)
    stall_ratio: float = 0.25           # an angle step below this x the local median is a stall
    median_window: int = 9

    # --- render-level probe (GPU) -------------------------------------------
    render: bool = False
    render_width: int = 384
    render_ray_grid: int = 256
    render_spectral: int = 1
    render_topk: int = 2                # pop windows rendered per (lens, sensor)
    render_halfwin: int = 3             # samples either side of a pop
    render_sensors: list = field(default_factory=lambda: ["Super 35"])
    render_worst_sensor: bool = True    # also render each lens's worst sensor
    render_accelerators: bool = True    # cull/concentrate/adaptive, as the designer defaults

    # --- execution / output --------------------------------------------------
    workers: int = 8
    figures: str = "worst"              # "worst" | "all" | "none"
    out: str = ""

    def to_json(self):
        return json.dumps(asdict(self), indent=2)

    @property
    def n_line_samples(self):
        return int(round((self.range_hi - self.range_lo) / self.step)) + 1


PROFILES = {
    # Fast enough for pytest: the lenses the existing source-map tests use,
    # plus the deep-stop fixture, on two sensors.
    "quick": dict(
        lenses=["helios44.lens", "DoubleGauss.lens", "00081_zeiss_100mm.lens",
                "AtlasLensCo_40mm_F3.0_1.5x_US12379576B2_Table1.lens",
                "Cooke_50mm_F3_2x_US9341827B2.lens",
                "sirui_75mm_133xANA_f1_8_Modified2x_v01.lens",
                "zodiac1.lens"],
        sensors=["Super 35", "Panel fallback 24x16"],
        step=0.01, grid=17, h_lines=[0.5, 0.25], v_lines=[0.75], figures="none", warp_n=10),
    "standard": dict(),
    "deep": dict(
        sensors=["all"], range_lo=-1.0, range_hi=2.0, step=0.002, grid=81,
        h_lines=[0.5, 0.4, 0.25, 0.1], v_lines=[0.5, 0.6, 0.75, 0.9],
        ref_every=5, render=True, render_topk=3, figures="all"),
}


def build(profile="standard", overrides=None, json_path=None):
    if profile not in PROFILES:
        raise SystemExit(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
    cfg = replace(AuditConfig(), profile=profile, **PROFILES[profile])
    names = {f.name for f in fields(AuditConfig)}
    if json_path:
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        bad = set(data) - names
        if bad:
            raise SystemExit(f"unknown config keys in {json_path}: {sorted(bad)}")
        cfg = replace(cfg, **data)
    if overrides:
        cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    return cfg
