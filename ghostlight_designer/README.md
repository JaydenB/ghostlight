# Ghostlight Designer (C++ rebuild)

The C++20 / Dear ImGui replacement for the Python Designer. The design is in [spec/SPEC.md](spec/SPEC.md), and the order of work is in [spec/MILESTONES.md](spec/MILESTONES.md).

## You need

- Visual Studio 2022 with the C++ desktop workload
- CMake 3.25 or newer
- For the `win-cuda` preset: the CUDA toolkit (13.2 is tested), with its Visual Studio integration installed
- Internet access on the first configure. It downloads pinned ImGui, ImPlot, GLFW, OpenColorIO (and OCIO's own dependencies), Native File Dialog Extended, doctest and stb. The first configure and build take several minutes.
- Optional, for the lens schema check: Python 3 with `pip install jsonschema`. Without it that one test reports as skipped.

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

Debug builds use the `win-cuda-debug` and `win-cpu-debug` build presets.

### Tests

| Program | What | Needs |
|---|---|---|
| `design_tests` | every library lens opens and saves unchanged; pose bake matches the core's loader; every dragged edit equals the same edit saved and reloaded; adding, deleting and moving lenses and surfaces; random edits with undo; glass and coating catalogues; ghost geometry, ghost solver (200 random drags per lens), metrics, spot diagram against `tests/golden/spot.json`, typed maths, workers | nothing |
| `lens_schema` | the lenses `design_tests` wrote match `lenses/schema/lens.schema.json` (`tools/validate_lens.py`) | Python 3 and `jsonschema`, else skipped |
| `ui_tests` | the OCIO view on the GPU matches OCIO's CPU processor within 1/255; settings save and load | an OpenGL 4.1 driver |
| `gpu_tests` | measured ghosts match where the core renders them | an NVIDIA GPU (`win-cuda` only) |

`tools/export_spot_golden.py` regenerates the spot golden data from the old Python maths. Its comment says how to run it.

## Using it

- **Light:** drag the orange circle in the Source Flare viewer.
- **Ghosts:**
  - Click a ghost to pick it. A ring shows its size.
  - Drag a ghost along the line to the light: the glass moves to follow (Properties shows what it cost).
  - Drag the square on its ring to resize it.
- **Optical Design Editor (the lens tree):**
  - Drag a radius, gap or clear radius to change it; each drag is one undo step.
  - Double-click or Ctrl-click to type a value, including maths like `25/2`.
  - Material rows: pick the glass maker (or Custom to type nd and Vd), then click the glass name to choose from the catalogue.
  - Click a surface's coating to change it: presets, AR layers, artist tint, tables with CSV import, layer stacks, attenuator.
  - Toolbar, Lens menu or right-click: add a lens or iris, add a surface, duplicate, move, delete (Delete key), rename, make a surface the iris, turn a surface off.
  - Tick Lock to keep a lens still during ghost drags.
- **Properties:** shows what is selected in the tree: a surface's form (sphere, asphere with its terms, cylinder), numbers, coating and iris shape; a lens's name, glass and placement; or, with nothing selected, the lens's name.
- **Undo:** Ctrl+Z. **Redo:** Ctrl+Y.
- **Files:** File > New lens (Ctrl+N), Open (Ctrl+O), Open recent, Open from library, Save (Ctrl+S), Save as (Ctrl+Shift+S). Unsaved changes are asked about before they're lost. The `.lens` file is the only document; there is no project file.
- **Catalogues:** the same glass (Schott, Ohara, Hoya, CDGM, Hikari, LZOS) and coating presets as the old Designer, in `resources/`. Your own glasses go in `%APPDATA%\Ghostlight\Ghostlight Designer\materials\user.json` and coatings in `...\coatings\user.json`, in the same formats; yours win on a clash.
- **Settings:** recent files, last folder, gain and the window layout are kept per user in `%APPDATA%\Ghostlight\Ghostlight Designer\` (`settings.json`, `imgui.ini`).

## Command line

| Option | Does |
|---|---|
| `--lens file.lens` | Opens that lens (default: Helios 44) |
| `--screenshot out.png` | Waits for the settled picture, saves the window and quits |
| `--script steps.json` | Runs commands, mouse and key input, checks and screenshots, then quits (exit code 1 if a step fails). Examples in `tests/scripts/`; `build_from_nothing.json` builds, saves and reopens a lens |
| `--bench [out.json]` | Times opening, a light drag, a ghost drag and the settled frame on Helios 44 and Venus 50 mm (or `--lens`), and splits kernel from copy time. Writes JSON, by default to `tests/bench/results/` |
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
