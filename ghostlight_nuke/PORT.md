# Porting the Nuke node's features into GhostLight

The Nuke node (this folder) renders with its own copy of the optics: a tracer generated from the Blink node's
kernels (`src/gen/`), CUDA / Metal / CPU backends, and CPU layers for what happens outside the glass. The goal is
for the engine (`ghostlight/`) and the Designer to have every one of its features, and then for a Nuke node to drive the
engine itself through the format / bounding-box hooks described in `ghostlight/bindings/nuke/NOT_IMPLEMENTED.md`.

This file is the plan, feature by feature, and the record of what is done.

## Done

| Step | Where | Checked |
|---|---|---|
| The engine's lens as the node's lens data: `nuke_lens_text()` writes, from a loaded `OpticalSystem`, the text block the node's layers read (surfaces, glass, coatings, roll, paraxial focal length, f-number, entrance pupil, ghost paths), with a note for anything the node can't trace (tilts, decentres, table coatings). `nuke_paraxial()` gives the paraxial numbers per meridian. | `ghostlight/src/nuke_bridge.h`, `.cpp`; added to `ghostlight_core` in `ghostlight/CMakeLists.txt` | `tests/engine_bridge_test.sh`: the engine's loader plus the bridge against the node's own converter (`python/ghostlight_cpp/blob.py`) on every lens in `lenses/`. 29 lenses: 27 identical to float precision (worst z 3e-5 mm, focal length 7e-7 relative, roll 4e-6 deg), 2 refused by both (no aperture stop). (Before the lens set was chosen, the same on the node's whole development menu: 48 lenses, none differing.) Plain C++17, built with clang on macOS (`-Wall -Wextra -pedantic -Werror`). **Not built with nvcc or MSVC.** |
| The node's lens menu in the library: the 14 lenses this copy's menu adds to GhostLight's own, as `.lens` files. In `lenses/spherical/`: the Helios 44-2, the Mir-1B 37 and Super-Takumar 50 (fitted versions of their patents) and the Canon 50 f/0.95 Dream. In `lenses/experiments/`: ten projector anamorphics, 25-150 mm, original designs. Each records its menu name (`metadata.ghostlight_nuke_preset`) and its data status (`metadata.data`: REAL / FITTED / DESIGNED). | `lenses/` | Valid against `lenses/schema/lens.schema.json` (checked with a validator for the schema's keywords; `jsonschema` was not installed) and loaded by the engine's loader (the bridge test above). |

## To do, in order

Each step ends with a check against the node, the way the bridge was checked: the same inputs through both, compared
numerically, then by eye.

1. **Python and the Designer.** Bind `nuke_lens_text` (`ghostlight.nuke_lens_text(system, nominal_fno=0, paths=None)`),
   and give the Designer a "Copy for Nuke" action: the lens data block, ghost paths ranked by the node's ranking
   (`ghostlight_cpp.rank.rank_all`), ready to paste into the node's custom lens.
2. **The CPU layers in the engine.** These are header-only C++ with no CUDA and no Nuke, fed by the lens data:
   build them into a `ghostlight_layers` library and run them after the engine's ghost pass, on the same buffer.
   | Layer | Node source | Engine today |
   |---|---|---|
   | Edge flare (the camera body's walls lit through the lens) | `src/bf_core.h` (BodyFlare's renderer) | `gate.h` / `gate_render.cu` scatter off the film gate's edges only |
   | Soviet ring (the ground bevel of the front glass), barrel loops, soft whites | `src/gl_loops.h` | none |
   | Lip Ring (a turned lip cutting into the beam) | `src/gl_loops.h` | none |
   | Aperture Reflection (light off the iris metal) | `src/gl_rings.h` | none |
   | Hood and matte box (what they cut off) | `src/gl_hood.h` | `baffle.h` (flags clip the rays); the node also cuts the veil and starburst |
   | Matte box and barn door flare (light off their walls) | `src/gl_walls.h` | none |
3. **The GPU features in the engine's kernels.** The node's CUDA backend (`src/gl_cuda.cu`) against
   `ghost_render.cu` / `starburst_render.cu` / `veil_render.cu`:
   | Feature | Node | Engine today |
   |---|---|---|
   | Focus distance, cylinders focused per meridian | `gl_core.h` focus solve | infinity only (changes doc GL-02) |
   | Lights at a distance (near field) | near-field source | infinity only (GL-03) |
   | Light size (an extended source, not a point) | per-ghost blur | points in the main ghost pass (GL-01) |
   | Ghost texture: smooth, not grainy, thin streaks whole | patch rasteriser | point splats (GL-04) |
   | Iris: curvature, uneven blades, ringing (0-40), marks on the glass (dust, scratches, smear, hairs, onion rings 0-20) | `gl_aperture.h`, `apAt` in `gl_cuda.cu` | `aperture_profile.h` (curvature, twist, notch) |
   | Starburst: FFT of the node's own ideal lens with obstacles, glow and fringe fixed at 0.5 | `gl_starburst.h` | `starburst_render.cu`, `mdft_render.cu` |
   | Grid flare (the sensor as a reflective grating) | `gl_scatter.h` | none |
   | Coatings: thin-film presets with seeds (Canon FD, Helios, Vivitar, cool modern, ...) | `gl_coating.h` (checked against the engine's `tmm.h`) | `tmm.h` stacks per surface; no presets |
   | Per-pixel sources (every pixel a light, through an alpha) | `gl_frame.h`, anchor grid | `SourceFlareRenderer` source map |
4. **An engine-backed Nuke node.** The node's panel and knobs, rendering through the engine: the format / bounding
   box mapping in `NOT_IMPLEMENTED.md`, the source map for per-pixel sources, and the layers from step 2.

## Engine fixes the node already has

Limits found while building the node, which it works around; the fixes belong in the engine: lights as points in the main ghost pass (GL-01), no focus distance (GL-02), lights only at infinity (GL-03),
grainy point-splat ghosts (GL-04), the simple coating model giving multi-coated glass the single-coat colour (GL-05),
the Designer's distortion goal treating anamorphic squeeze as distortion (GL-06), no horizontal-focus goal in the
anamorphic front-block wizard (GL-07), the calibration focal length from a single ray (GL-08), the viewport and
tracer disagreeing on cylinder apertures (GL-09), no toroidal or biconic surfaces (GL-10), sensor and filter-stack
reflections not modelled (GL-11), and the loader accepting impossible clear apertures (GL-12).
