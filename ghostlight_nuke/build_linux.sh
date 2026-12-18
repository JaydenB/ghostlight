#!/bin/bash
# Build GhostLight.so for Nuke on Linux with the CUDA backend.
#   ./build_linux.sh /usr/local/Nuke16.0v8 [extra cmake options]      e.g. -DCMAKE_CUDA_ARCHITECTURES=89
# Needs CMake 3.18+, the CUDA toolkit (nvcc, cuFFT) and a GCC that toolkit supports. Then copy build-linux/GhostLight.so and
# python/ghostlight_cpp into ~/.nuke (or a NUKE_PATH folder) on every machine that renders. NUKE_USER_DIR=... ./install.sh works too.
set -euo pipefail
cd "$(dirname "$0")"
NUKE=${1:?"usage: ./build_linux.sh /path/to/NukeXX.YvZ [cmake options]"}; shift
cmake -S . -B build-linux -DNuke_DIR="$NUKE/cmake" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build-linux -j"$(nproc)"
ls -la build-linux/GhostLight.so
