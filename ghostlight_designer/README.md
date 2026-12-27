# Ghostlight Designer (C++ rebuild)

The C++20 / Dear ImGui replacement for the Python Designer. The design is in [spec/SPEC.md](spec/SPEC.md), and the order of work is in [spec/MILESTONES.md](spec/MILESTONES.md).

## You need

- Visual Studio 2022 with the C++ desktop workload
- CMake 3.25 or newer
- For the `win-cuda` preset: the CUDA toolkit (13.2 is tested), with its Visual Studio integration installed
- Internet access on the first configure, which downloads pinned ImGui, ImPlot, GLFW, doctest and stb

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
| `win-cuda` | full `ghostlight_core`, CUDA arch 86 | Change `CMAKE_CUDA_ARCHITECTURES` for other GPUs |
| `win-cpu` | the core's CPU sources only | Builds and tests with no CUDA toolkit |

Debug builds use the `win-cuda-debug` and `win-cpu-debug` build presets.

## Command line

| Option | Does |
|---|---|
| `--screenshot out.png` | Draws a few frames, saves the window and quits |
| `--help` | Lists options |

## Layout

```text
design/   C++ library, no ImGui. Links the core (with or without CUDA)
ui/       ImGui, ImPlot, the panel interface, ui/colors.h
panels/   one folder per panel, registered in panels/register.cpp
app/      window, docking, main loop
tests/    doctest tests
cmake/    core linking and pinned dependencies
```

Format code with clang-format using `.clang-format` in this folder. It doesn't touch `../ghostlight`, which this build only reads.
