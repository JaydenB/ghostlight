# Ghostlight Designer (C++ rebuild)

The C++20 / Dear ImGui replacement for the Python Designer. The design is in [spec/SPEC.md](spec/SPEC.md), and the order of work is in [spec/MILESTONES.md](spec/MILESTONES.md).

## You need

- Visual Studio 2022 with the C++ desktop workload
- CMake 3.25 or newer
- For the `win-cuda` preset: the CUDA toolkit (13.2 is tested), with its Visual Studio integration installed
- Internet access on the first configure. It downloads pinned ImGui, ImPlot, GLFW, OpenColorIO (and OCIO's own dependencies), Native File Dialog Extended, doctest and stb. The first configure and build take several minutes.
- Optional, for the lens schema check: Python 3 with `pip install jsonschema`. Without it that one test reports as skipped.
- Optional, for the frame parity check: the `ghostlight` Python binding built (`build_dev.ps1`) and numpy. Without them that test reports as skipped.

Every dependency and its licence is listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). They're all permissive, to suit the MIT licence.

## Build, test and run

Run these from this folder (`ghostlight_designer/`), in any PowerShell or terminal.

```powershell
cmake --preset win-cuda          # or win-cpu: no CUDA, CPU-only core
cmake --build --preset win-cuda
ctest --preset win-cuda
.\build\win-cuda\bin\Release\ghostlight_designer.exe
```

| Preset | Core | Notes |
|---|---|---|
| `win-cuda` | full `ghostlight_core`, CUDA arch 86 | Change `CMAKE_CUDA_ARCHITECTURES` for other GPUs. The CUDA runtime DLLs are copied next to the exe |
| `win-cpu` | the core's CPU sources only | No flare picture. Editing, the tree and charts work |
| `mac-metal` | full `ghostlight_core`, its CUDA kernels translated to Metal | Apple silicon only. See [macOS](#macos-apple-silicon) |

Debug builds use the `win-cuda-debug` and `win-cpu-debug` build presets.

### macOS (Apple silicon)

Needs an M1 or later, macOS 14 or later, the Xcode command line tools, CMake, Ninja and Python 3.

```bash
cmake --preset mac-metal
cmake --build --preset mac-metal
ctest --preset mac-metal
./build/mac-metal/bin/ghostlight_designer
```

Shortcuts use Cmd where this page says Ctrl. Settings and your own catalogues are kept in `~/.config/Ghostlight/Ghostlight Designer/`.

### Tests

| Program | What | Needs |
|---|---|---|
| `design_tests` | every library lens opens and saves unchanged; extended-source samples match the Python module (`tests/golden/source_sampling.json`); Solo / Off map to the core's ghost filter; System Properties' settings read and write by path, clamp to their ranges and reach the flare config; lens overrides reach the asked f-number without touching the lens file; the viewport's surfaces lie on every traced ray hit, sections pick the right face; pose bake matches the core's loader; every dragged edit equals the same edit saved and reloaded; adding, deleting and moving lenses and surfaces; random edits with undo; glass and coating catalogues; ghost geometry, ghost solver (200 random drags per lens; each result reports the ghost as the viewer measures it), metrics, spot diagram against `tests/golden/spot.json`, typed maths, workers | nothing |
| `lens_schema` | the lenses `design_tests` wrote match `lenses/schema/lens.schema.json` (`tools/validate_lens.py`) | Python 3 and `jsonschema`, else skipped |
| `ui_tests` | the OCIO view on the GPU matches OCIO's CPU processor within 1/255; settings save and load; a panel job runs again only when something it reads changed | an OpenGL 4.1 driver |
| `gpu_tests` | measured ghosts match where the core renders them | an NVIDIA GPU (`win-cuda` only) |
| `frame_parity` | the app's settled frames (`tests/scripts/frame_parity.json`: point and extended lights, every pass, Solo and Off, Helios and Venus, and each System Properties render setting and lens override changed on its own) equal the Python binding's render of the same settings, layer by layer, within the GPU's run-to-run noise (`tools/compare_frame.py`) | an NVIDIA GPU, the `ghostlight` binding and numpy, else skipped |

`tools/export_spot_golden.py` and `tools/export_source_golden.py` regenerate the golden data from the old Python code. Their comments say how to run them.

## Using it

- **Light:** drag the orange circle in the Source Flare viewer. Its position, brightness, colour and shape (point, circle, rectangle, square, polygon, in degrees) are in System Properties > GhostLight > Source; a shaped light renders in chunks and shows a dashed outline.
- **System Properties** (a tab beside Properties): the settings every panel shares, laid out like the Nuke node's panel. Knobs the Nuke build has and this engine doesn't are greyed. Held in memory only: Reset all, or a new launch, puts the defaults back.
  - **GhostLight:** the light; flare types (ghosts, veil, starburst, edge flare) with on, solo and gain (solo and gain never re-render); film back (sensor presets or a size); and **lens overrides** (f-stop, blades, rotation). Overrides change the lens every panel sees, tagged "override" and marked on the stop's row in the tree; the `.lens` file keeps its own values.
  - **Aperture:** blade curvature (override), a front-glass texture image (override), edge diffraction (HURB).
  - **Source scatter / Edge flare / Matte box:** veil, starburst (sprite or MDFT) and gate tuning; the matte box's flags, which block light.
  - **Pairs:** every ranked ghost with its share of the light, on or off.
  - **Quality:** draft, mid (the default) or high scale with the viewer's size; custom takes rays, wavelengths and width as given.
  - **Analysis:** wavelengths (with a primary) and fields for the spot diagram, the Section's rays and the paraxial numbers.
- **Viewer:** rgba / ghosts buttons pick the layer shown. Passes turns on the starburst, veil and gate, the same switches as System Properties' flare types (off by default; a pass that is off is never rendered and has no button). Gain is stops on top of auto exposure (Auto meters the frame again, Reset clears the gain). Show all ghosts clears Solo and Off.
- **HDR** (Mac displays that can go brighter than SDR white): the HDR button in the viewer shows highlights above SDR white. The view becomes ACES 2.0 within P3, with SDR white at 100 nits and a peak that follows what the display can do at that moment, so turning the screen's brightness down gives more highlight range. On by default, and the switch is remembered; scripts, screenshots and the bench start with it off. Screenshots are still SDR, with the highlights clipped.
- **Ghosts:**
  - Click a ghost to pick it. A ring shows its size.
  - Drag a ghost along the line to the light: the glass moves to follow.
  - Drag the square on its ring to resize it.
- **Optical Design Editor (the lens tree):**
  - Drag a radius, gap or clear radius to change it; each drag is one undo step.
  - Double-click or Ctrl-click to type a value, including maths like `25/2`.
  - Material rows: pick the glass maker (or Custom to type nd and Vd), then click the glass name to choose from the catalogue.
  - Click a surface's coating to change it: presets, AR layers, artist tint, tables with CSV import, layer stacks, attenuator.
  - Toolbar, Lens menu or right-click: add a lens or iris, add a surface, duplicate, move, delete (Delete key), rename, make a surface the iris, turn a surface off.
  - Tick Lock to keep a lens still during ghost drags.
- **Ghosts panel:** the visible ghosts, brightest first. Solo shows only the solo ghosts; Off hides one. Click a name to pick it.
- **Section:** the lens drawn as a cut (y-z, or x-z where anamorphic cylinders curve). Imaging shows a ray fan per System Properties field and wavelength; Ghost shows the picked ghost's bounce. Click to select a lens or a face (Lens / Surface), in sync with the tree; right-click for Solo ghosts, turn off, duplicate, delete. The info line gives the focal length, f-number and back focus.
- **Properties:** the ghost solver's keep switches (focal length, sharpness), and what is selected in the tree: a surface's form (sphere, asphere with its terms, cylinder), numbers, coating and iris shape; a lens's name, glass and placement; or, with nothing selected, the lens's name.
- **Undo:** Ctrl+Z. **Redo:** Ctrl+Y.
- **Files:** File > New lens (Ctrl+N), Open (Ctrl+O), Open recent, Open from library, Save (Ctrl+S), Save as (Ctrl+Shift+S). Unsaved changes are asked about before they're lost. The `.lens` file is the only document; there is no project file.
- **Catalogues:** the same glass (Schott, Ohara, Hoya, CDGM, Hikari, LZOS) and coating presets as the old Designer, in `resources/`. Your own glasses go in `%APPDATA%\Ghostlight\Ghostlight Designer\materials\user.json` and coatings in `...\coatings\user.json`, in the same formats; yours win on a clash.
- **Settings:** recent files, last folder, gain and the window layout are kept per user in `%APPDATA%\Ghostlight\Ghostlight Designer\` (`settings.json`, `imgui.ini`).

## Command line

| Option | Does |
|---|---|
| `--lens file.lens` | Opens that lens (default: Helios 44) |
| `--screenshot out.png` | Waits for the settled picture, saves the window and quits |
| `--script steps.json` | Runs commands, mouse and key input, checks and screenshots, then quits (exit code 1 if a step fails). Examples in `tests/scripts/`; `build_from_nothing.json` builds, saves and reopens a lens; `viewer_layers.json` and `viewport_pick.json` cover M3's viewer and viewport; `system_properties.json` covers every System Properties tab; `hdr.json` covers the HDR switch (Mac only) |
| `--bench [out.json]` | Times opening, a light drag, a ghost drag and the settled frame on Helios 44 and Venus 50 mm (or `--lens`), with the Section view in front, and splits kernel from copy time. Writes JSON, by default to `tests/bench/results/` |
| `--trace-shutdown` | Prints how long each step of closing takes (the window hides first; a render already in the core finishes behind it) |
| `--help` | Lists options |

Scripts, screenshots and the bench start from the default layout and read or write no settings.

## Layout

```text
design/   C++ library, no ImGui: lens document (.lens JSON, edits, pose bake, undo), catalogues, coating models, ghost geometry and solver, metrics, spot
ui/       ImGui, ImPlot, the panel interface, commands, OCIO display, drag fields, ui/colors.h
panels/   one folder per panel, registered in panels/register.cpp
app/      window, docking, render thread, solver thread, --script, --bench
tests/    doctest tests, golden data, UI scripts, bench results
resources/ glass and coating catalogues, copied next to the exe on build
tools/    golden-data export from the old Designer, lens schema check
cmake/    core linking and pinned dependencies
```

Format code with clang-format using `.clang-format` in this folder. It doesn't touch `../ghostlight`, which this build only reads.
