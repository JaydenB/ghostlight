"""Python side of the GhostLight C++ node: loads a custom .lens file into the node.

The plugin's 'Load' button calls load(nuke.thisNode()): the file is flattened with the
same validated code the Blink node uses, every ghost path with light on the sensor is
listed in the order the node takes them (rank.py), and the result is stored in the node's
hidden lens_data knob -- so the script no longer needs the file.
"""
import json, os


def load(node):
    import nuke
    from . import blob
    k = node["lens_file"]
    try:
        path = k.evaluate()
    except Exception:
        path = k.value()
    if not path:
        nuke.message("Pick a .lens file first.")
        return
    with open(path) as f:
        doc = json.load(f)
    task = None
    try:
        task = nuke.ProgressTask("GhostLight: ranking ghost paths")
    except Exception:
        pass

    def progress(done, total):
        if task is None:
            return False
        task.setProgress(int(100.0 * done / max(total, 1)))
        return task.isCancelled()

    try:
        name = (doc.get("metadata", {}) or {}).get("name") or os.path.splitext(os.path.basename(path))[0]
        text = blob.lens_blob(doc, name=name, progress=progress)
    except KeyboardInterrupt:
        return
    finally:
        del task
    node["lens_data"].setValue(text)
    node["lens"].setValue(node["lens"].values()[-1])     # "Custom lens file"
