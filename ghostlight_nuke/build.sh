#!/bin/zsh
# Build GhostLight.dylib for Nuke 16 on a Mac (Apple Silicon or Intel).
#   ./build.sh          the plugin -> build/GhostLight.dylib
#   ./build.sh reel     + the knob review reel's runner (tools/knob_reel)
#   ./build.sh test     + the renderer against the CPU raster renderer, the GPU against the CPU, the scatter
#                       kernels, and the plugin inside Nuke's own libDDImage (no Nuke licence needed)
# Other platforms / Nuke versions: CMakeLists.txt.
set -e -o pipefail
cd "${0:A:h}"
NUKE=${NUKE:-/Applications/Nuke16.0v8/Nuke16.0v8.app/Contents}
N=$NUKE/MacOS
F=$NUKE/Frameworks
[[ -d $N/include/DDImage ]] || { echo "Nuke's NDK headers not found under $N/include (set NUKE=/Applications/NukeXX/NukeXX.app/Contents)"; exit 1; }
INC=(-I$N/include -I$N/include/fdk -I$N/include/usg -I$N/include/ndk -Isrc)
FLAGS=(-std=c++17 -O3 -fPIC -DNDEBUG -Wall -Wno-unused-variable -Wno-unused-but-set-variable -Wno-nontrivial-memcall -mmacosx-version-min=13.1)
MF=(-framework Metal -framework Foundation -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph)
mkdir -p build bin
if [[ $(uname -m) == arm64 ]]; then
  clang++ $FLAGS -fobjc-arc -Isrc -c src/gl_metal.mm -o build/gl_metal.o
else
  clang++ $FLAGS -Isrc -c src/gl_gpu_stub.cpp -o build/gl_metal.o; MF=()
fi
FLAGS20=(-std=c++20 -O3 -fPIC -DNDEBUG -Wall -Wno-unused-variable -mmacosx-version-min=13.1)
clang++ $FLAGS20 -Isrc -c src/gl_cpu.cpp -o build/gl_cpu.o          # the CPU backend (gl_cuda.cu on CPU threads)
clang++ $FLAGS -shared $INC -Wl,-undefined,dynamic_lookup src/GhostLight.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/GhostLight.dylib
echo "built build/GhostLight.dylib"

if [[ "$1" == "reel" ]]; then                    # the knob review reel's runner (tests/knob_reel.cpp, tools/knob_reel/reel.py)
  clang++ $FLAGS -shared -DGL_TEST $INC -Wl,-undefined,dynamic_lookup src/GhostLight.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/GhostLight_test.dylib
  clang -o bin/ndk_runner tests/ndk_runner.c -Wl,-rpath,$N -Wl,-rpath,$F
  clang++ $FLAGS -shared $INC -Wl,-undefined,dynamic_lookup tests/knob_reel.cpp -o build/knob_reel.dylib
  echo "built the knob reel"; exit 0
fi
[[ "$1" == "test" ]] || exit 0
T=(-std=c++17 -O2 -Isrc -mmacosx-version-min=13.1)
clang++ $T tests/cli.cpp -o build/cli
clang++ $T tests/scatter_cli.cpp -o build/scatter_cli
clang++ $T tests/loops_cli.cpp -o build/loops_cli
clang++ $T tests/bevel_shade_test.cpp -o build/bevel_shade_test
clang++ $T tests/aim_test.cpp -o build/aim_test
clang++ $T tests/marks_test.cpp -o build/marks_test
clang++ $T tests/walls_test.cpp -o build/walls_test
clang++ $T tests/scratches_test.cpp -o build/scratches_test
clang++ $T tests/frame_test.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/frame_test
clang++ $T tests/hood_test.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/hood_test
clang++ $T tests/rings_test.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/rings_test
clang++ $T tests/aperture_test.cpp -o build/aperture_test
clang++ $T tests/nearfield_test.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/nearfield_test
clang++ $T tests/node_cli.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/node_cli
clang++ $T tests/farfield_test.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/farfield_test
clang++ $T tests/coating_test.cpp -o build/coating_test
export GL_WORK=${GL_WORK:-$PWD/build/work}; mkdir -p $GL_WORK
# the Python references (the CPU raster renderer, the grid flare's model, the Blink node) live in the development tree
# beside this folder; a copy without them (the one in the GhostLight repository) skips these two
PY=${PYTHON:-../.venv/bin/python}; [[ -x $PY ]] || PY=$(command -v python3 || true)
echo "\n== the C++ core against the CPU raster renderer (tools/raster_render.py)"
if [[ -n $PY && -f ../tools/raster_render.py && -d ../nuke/ghostlight_nk ]]; then $PY -W ignore tests/test_core.py
else echo "skipped: needs the development tree's tools/raster_render.py and Blink node beside this folder"; fi
echo "\n== grid flare against the original model (tools/microlens_diffraction.py)"
if [[ -n $PY && -f ../tools/microlens_diffraction.py && -d ../nuke/ghostlight_nk ]]; then $PY -W ignore tests/test_scatter.py
else echo "skipped: needs the development tree's tools/microlens_diffraction.py and Blink node beside this folder"; fi
echo "\n== ghost matrices against real rays"
./build/aperture_test
echo "\n== near field against theory"
./build/nearfield_test
echo "\n== coatings: thin films against tools/coating_lab.py, the presets' seeds"
./build/coating_test
echo "\n== the FFT starburst against the exact pattern of the blades"
./build/farfield_test
echo "\n== ghosts on the GPU (Metal), per-pixel sources"
./build/frame_test
echo "\n== the hood / matte box: never in the frame, deeper cuts more, every backend"
./build/hood_test
echo "\n== the metal aperture rings: light against a separate tracer, every backend, every lens"
./build/rings_test
echo "\n== the Soviet ring: the retaining ring shades the bevel (on axis whole; a degree off axis a sharp half on the axis side)"
./build/bevel_shade_test
echo "\n== a smooth move of the light is a smooth move of the flare, in the frame and far outside it"
./build/aim_test
echo "\n== the glass marks: steady, the same at any size, each streak in its disc"
./build/marks_test
echo "\n== the matte box: its walls stay put, open outward by their angle, and light up from the right side"
./build/walls_test
echo "\n== the bokeh scratches and the walls' rainbows"
./build/scratches_test 0 > build/scratches_0.txt & p=$!                # its two lenses at once
ok=0; ./build/scratches_test 1 || ok=1; wait $p || ok=1; cat build/scratches_0.txt; [[ $ok == 0 ]]
echo "\n== the CUDA backend standing in for the GPU, run on the CPU (src/gl_cuda_emu.h): the same tests"
clang++ -std=c++20 -O3 -DGL_CUDA_EMU -DGL_CUDA_EMU_AS_GPU -Isrc -x c++ -c src/gl_cuda.cu -o build/gl_cuda_emu.o
clang++ -std=c++20 -O3 -Isrc tests/frame_test.cpp build/gl_cuda_emu.o build/gl_cpu.o -o build/frame_test_cuda
clang++ -std=c++20 -O3 -Isrc tests/nearfield_test.cpp build/gl_cuda_emu.o build/gl_cpu.o -o build/nearfield_test_cuda
clang++ -std=c++20 -O3 -Isrc tests/hood_test.cpp build/gl_cuda_emu.o build/gl_cpu.o -o build/hood_test_cuda
clang++ -std=c++20 -O3 -Isrc tests/rings_test.cpp build/gl_cuda_emu.o build/gl_cpu.o -o build/rings_test_cuda
./build/nearfield_test_cuda
./build/rings_test_cuda
./build/frame_test_cuda
./build/hood_test_cuda
echo "\n== the CUDA backend compiled for NVIDIA GPUs (PTX, sm_70 .. sm_90)"
if [[ -x ${LLVM:-/opt/homebrew/opt/llvm}/bin/clang++ ]]; then ./tests/check_cuda.sh 2>&1 | grep -v "warning\|^ *[0-9]* |\|^ *|\|In file\|note:"; else echo "skipped: no LLVM with NVPTX (brew install llvm)"; fi
echo "\n== the engine's lens loader against this node's lens data (the port's bridge, PORT.md)"
GE=${GL_ENGINE:-}
if [[ -z $GE ]]; then for d in ../ghostlight ../repo/ghostlight/ghostlight; do [[ -f $d/src/nuke_bridge.cpp ]] && { GE=$d; break; }; done; fi
if [[ -n $GE && -n $PY ]]; then GL_ENGINE=$GE PYTHON=$PY ./tests/engine_bridge_test.sh | grep -v " ok$\| ok, both refuse"
else echo "skipped: needs the GhostLight engine beside this folder (ghostlight/ with src/nuke_bridge.cpp) and python3"; fi
echo "\n== the plugin inside Nuke's libDDImage"
clang++ $FLAGS -shared -DGL_TEST $INC -Wl,-undefined,dynamic_lookup src/GhostLight.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/GhostLight_test.dylib
clang -o bin/ndk_runner tests/ndk_runner.c -Wl,-rpath,$N -Wl,-rpath,$F
clang++ $FLAGS -shared $INC -Wl,-undefined,dynamic_lookup tests/ndk_test.cpp build/gl_metal.o build/gl_cpu.o $MF -o build/ndk_test.dylib
./bin/ndk_runner $F/Python.framework/Versions/3.11/Python $N/libDDImage.dylib $PWD/build/GhostLight_test.dylib \
  $PWD/build/ndk_test.dylib 2>&1 | grep -v "license handshake"
