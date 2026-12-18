#!/bin/bash
# Install the GhostLight plugin for Nuke (Linux or Mac):
#   ~/.nuke/GhostLight.so / .dylib  the plugin (Nuke loads plugins from ~/.nuke); build it first with
#                                   ./build_linux.sh /path/to/Nuke (Linux, CUDA) or ./build.sh (Mac)
#   ~/.nuke/ghostlight_cpp/         the Python helper behind the node's Load button
#   ~/.nuke/menu.py                 + Nodes > Filter > GhostLight
# Safe to run again (it replaces the plugin and helper). Restart Nuke afterwards.
#   ./install.sh --uninstall        removes all three
set -e
cd "$(dirname "$0")"
if [[ "$(uname)" == Darwin ]]; then LIB=GhostLight.dylib; BUILT=build/GhostLight.dylib; else LIB=GhostLight.so; BUILT=build-linux/GhostLight.so; fi
DEST=${NUKE_USER_DIR:-$HOME/.nuke}
if [[ "$1" == "--uninstall" ]]; then
  rm -f "$DEST/$LIB"
  rm -rf "$DEST/ghostlight_cpp"
  if [[ -f "$DEST/menu.py" ]]; then
    python3 - "$DEST/menu.py" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
s = re.sub(r"\n# --- GhostLight C\+\+ ---.*?# --- end GhostLight C\+\+ ---\n", "\n", s, flags=re.S)
open(p, "w").write(s)
PY
  fi
  echo "GhostLight removed from $DEST (restart Nuke)"; exit 0
fi
if [[ ! -f $BUILT ]]; then
  if [[ "$(uname)" == Darwin ]]; then ./build.sh; else echo "build it first: ./build_linux.sh /path/to/NukeXX.YvZ"; exit 1; fi
fi
mkdir -p "$DEST"
cp "$BUILT" "$DEST/$LIB"
rm -rf "$DEST/ghostlight_cpp"
cp -R python/ghostlight_cpp "$DEST/ghostlight_cpp"
find "$DEST/ghostlight_cpp" -name "__pycache__" -prune -exec rm -rf {} +
if ! grep -q "# --- GhostLight C++ ---" "$DEST/menu.py" 2>/dev/null; then
  cat >> "$DEST/menu.py" <<'PY'

# --- GhostLight C++ ---
import nuke
try:
    nuke.menu("Nodes").addCommand("Filter/GhostLight", "nuke.createNode('GhostLight')")
except Exception as _e:
    nuke.tprint("GhostLight menu failed: %s" % _e)
# --- end GhostLight C++ ---
PY
fi
echo "installed into $DEST: $LIB, ghostlight_cpp/, menu entry Filter > GhostLight (restart Nuke)"
