"""blob.py's lens data for each .lens given, with no ghost paths, as <out dir>/<file name>.txt: the reference
engine_bridge_test compares the engine's converter with. A file blob.py refuses gets "SKIP <why>".
    python3 -I engine_bridge_ref.py <plugin python dir> <out dir> <a.lens> [b.lens ...]"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from ghostlight_cpp import blob

out = sys.argv[2]
os.makedirs(out, exist_ok=True)
for p in sys.argv[3:]:
    dest = os.path.join(out, os.path.basename(p) + ".txt")
    try:
        with open(p) as f:
            text = blob.lens_blob(json.load(f), pairs=[])
    except Exception as e:  # noqa: BLE001 -- reported, not hidden
        text = "SKIP %s: %s\n" % (type(e).__name__, e)
    with open(dest, "w") as f:
        f.write(text)
