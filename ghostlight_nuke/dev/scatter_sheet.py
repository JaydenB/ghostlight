"""The light's own scatter, as the node draws it: the FFT starburst across f-stops and blade shapes, and the sensor's grid flare.
    GL_WORK=<scratch> python3 dev/scatter_sheet.py out.png        needs build/node_cli (tests/node_cli.cpp)"""
import os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).resolve().parents[1]; W = Path(os.environ["GL_WORK"]); W.mkdir(parents=True, exist_ok=True)
M = np.array([[1.70505, -.62179, -.08326], [-.13026, 1.14080, -.01055], [-.02400, -.12897, 1.15297]])
F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
def run(args, half=300):
    f = W / "s.f32"
    subprocess.run([str(H / "build/node_cli"), "0", str(f), "ghosts=0", "x=0.5", "y=0.5"] + args, check=True, capture_output=True)
    return np.fromfile(f, "f4").reshape(1080, 1920, 3)[::-1][540 - half:540 + half, 960 - half:960 + half]
def show(a, g):
    x = 1 - np.exp(-np.maximum(a @ M.T * g, 0)); return Image.fromarray((x ** (1 / 2.2) * 255).astype("u1")).resize((300, 300), Image.LANCZOS)
star = ["spikes=1", "light=0.15", "exposure=6"]
grid = ["spikes=0", "dots=1", "light=0.15", "exposure=6"]
P = [("starburst f/4, 9 blades", star + ["fno=4", "blades=9"], 0.5), ("f/8", star + ["fno=8", "blades=9"], 0.5), ("f/16", star + ["fno=16", "blades=9"], 0.5),
     ("f/16, 6 blades", star + ["fno=16", "blades=6"], 0.5), ("f/16, curved blades 0.3", star + ["fno=16", "blades=9", "curve=0.3"], 0.5),
     ("f/16, uneven blades", star + ["fno=16", "blades=9", "wear=1"], 0.5), ("f/16, dust + scratches", star + ["fno=16", "blades=9", "dust=1", "scratches=1"], 0.5),
     ("f/16, size 2 (Hullin's w0)", star + ["fno=16", "blades=9", "spikeSize=2"], 0.5),
     ("grid flare, f/16, lens back focus", grid + ["fno=16", "blades=9"], 60), ("grid, IR-cut filter 3 mm", grid + ["fno=16", "blades=9", "reflector=1", "L=3"], 25),
     ("grid, f/8, cover glass 1.5 mm", grid + ["fno=8", "blades=9", "L=1.5"], 25), ("grid, IR-cut 3 mm, 3.8 um, dusty", grid + ["fno=16", "blades=9", "reflector=1", "L=3", "pitch=3.8", "dust=1"], 25)]
cv = Image.new("RGB", (4 * 306 + 6, 3 * 326 + 6), (16, 16, 18)); d = ImageDraw.Draw(cv)
for i, (n, a, g) in enumerate(P):
    x0, y0 = 6 + (i % 4) * 306, 6 + (i // 4) * 326
    cv.paste(show(run(a, 540 if a is not None and "dots=1" in a else 300), g), (x0, y0 + 22)); d.text((x0 + 2, y0 + 3), n, fill=(210, 210, 210), font=F)
cv.save(sys.argv[1]); print("saved")
