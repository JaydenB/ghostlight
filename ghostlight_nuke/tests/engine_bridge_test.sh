#!/bin/bash
# The engine's lens loader + ghostlight/src/nuke_bridge.cpp against blob.py on every lens in the repo's lenses/
# (plain C++ and Python: no CUDA, no Nuke).   ./tests/engine_bridge_test.sh      (from ghostlight_nuke/)
# GL_ENGINE: the engine's ghostlight/ folder (default ../ghostlight, the repo layout); GL_LENSES: the .lens root.
set -e
cd "$(dirname "$0")/.."
ENGINE=${GL_ENGINE:-../ghostlight}
LENSES=${GL_LENSES:-$ENGINE/../lenses}
WORK=${GL_WORK:-build/work}/engine_bridge
PY=${PYTHON:-python3}
mkdir -p build "$WORK"
if [[ ! -f $ENGINE/src/nuke_bridge.cpp ]]; then echo "skipped: no engine at $ENGINE (set GL_ENGINE)"; exit 0; fi
clang++ -std=c++17 -O1 -Wall -Wextra -pedantic -Werror -I"$ENGINE/src" -c "$ENGINE/src/nuke_bridge.cpp" -o build/nuke_bridge.o
clang++ -std=c++17 -O1 -I"$ENGINE/src" -I"$ENGINE/third_party" -Isrc \
  tests/engine_bridge_test.cpp build/nuke_bridge.o "$ENGINE/src/optical_system.cpp" -o build/engine_bridge_test
FILES=()
while IFS= read -r f; do FILES+=("$f"); done < <(find "$LENSES" -name "*.lens" | sort)
"$PY" -I tests/engine_bridge_ref.py "$PWD/python" "$WORK" "${FILES[@]}"
./build/engine_bridge_test "$WORK" "${FILES[@]}"
