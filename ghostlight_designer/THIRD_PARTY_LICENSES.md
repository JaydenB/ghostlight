# Third-party licences

Ghostlight Designer is MIT-licensed. Every dependency below has a permissive licence. Nothing here is GPL, LGPL or other copyleft, including what the dependencies pull in themselves.

All of these are downloaded at pinned versions on the first configure (`cmake/Dependencies.cmake`) and built from source. None is committed to this repository.

| Dependency | Version | Licence | Used for | Ships in the binary | Link |
|---|---|---|---|---|---|
| Dear ImGui (docking) | v1.93.1-docking | MIT | Interface | Yes | https://github.com/ocornut/imgui |
| ImPlot | v1.1 | MIT | Charts | Yes | https://github.com/epezent/implot |
| GLFW | 3.4 | zlib | Window, input, GL context | Yes | https://github.com/glfw/glfw |
| glad (generated, inside GLFW 3.4) | glad 2.0.0-beta output | (WTFPL or CC0-1.0) and Apache-2.0 for the Khronos parts | OpenGL loader | Yes | https://github.com/Dav1dde/glad |
| Native File Dialog Extended | v1.4.1 | zlib | Open and save dialogs | Yes | https://github.com/btzy/nativefiledialog-extended |
| stb_image_write | commit 2186693 | Public domain or MIT | `--screenshot` PNGs | Yes | https://github.com/nothings/stb |
| OpenColorIO | 2.5.2 | BSD-3-Clause | Colour view transform | Yes | https://github.com/AcademySoftwareFoundation/OpenColorIO |
| ACES studio config (built into OCIO) | studio-config-v4.0.0 ACES 2.0 | BSD-3-Clause | Default view | Yes | https://github.com/AcademySoftwareFoundation/OpenColorIO-Config-ACES |
| expat (fetched by OCIO) | 2.7.2 | MIT | OCIO config parsing | Yes | https://github.com/libexpat/libexpat |
| yaml-cpp (fetched by OCIO) | 0.8.0 | MIT | OCIO config parsing | Yes | https://github.com/jbeder/yaml-cpp |
| pystring (fetched by OCIO) | 1.1.4 | BSD-3-Clause | OCIO string helpers | Yes | https://github.com/imageworks/pystring |
| Imath (fetched by OCIO) | 3.2.1 | BSD-3-Clause | OCIO maths | Yes | https://github.com/AcademySoftwareFoundation/Imath |
| zlib (fetched by OCIO) | 1.3.1 | zlib | OCIO archives | Yes | https://zlib.net |
| minizip-ng (fetched by OCIO) | 4.0.10 | zlib | OCIO archives | Yes | https://github.com/zlib-ng/minizip-ng |
| doctest | v2.5.3 | MIT | Tests only | No | https://github.com/doctest/doctest |
| nlohmann/json (vendored in the core) | as in `ghostlight/third_party` | MIT | Reading `.lens` files | Yes | https://github.com/nlohmann/json |

## Data that ships with the app

| Data | Where | Terms |
|---|---|---|
| Glass catalogue (Schott, Ohara, Hoya, CDGM, Hikari, LZOS; 1413 glasses) | `resources/materials/` | Refractive-index data (dispersion formulas, nd, Vd and datasheet facts) from the vendors' published catalogues, converted for the old Designer and already part of this MIT repository. Facts like these carry no copyright licence of their own; each entry keeps its vendor reference. See `resources/materials/README.md` |
| Coating presets | `resources/coatings/builtin.json` | Written for Ghostlight; MIT like the rest of the repository |

OpenColorIO also includes small pieces from other projects under BSD-2, BSD-3 and the BSD-style ICC licence (argparse, strutil, SampleICC, xxHash). They're listed in its `THIRD-PARTY.md`.

OCIO's optional extras stay switched off: apps, tests, Python and Java bindings, docs, OpenFX and Nuke plugins. So lcms2, OpenEXR, pybind11 and OpenFX are never fetched.

## Not under a permissive licence

- **NVIDIA CUDA runtime (`cudart64_*.dll`) and cuFFT (`cufft64_*.dll`).** These are copied next to the exe from the CUDA toolkit. They're NVIDIA binaries under the CUDA Toolkit EULA's redistribution terms (SPEC section 13), not source we ship. Check those terms before packaging (milestone 8).

## For the installer (milestone 8)

The BSD, zlib, MIT and Apache-2.0 licences above require their copyright notices and licence texts to ship with binary releases. Collect them from each dependency's `LICENSE` file in `build/<preset>/_deps/`, including OCIO's `THIRD-PARTY.md`. glad's Apache-2.0 part has no NOTICE file to carry.
