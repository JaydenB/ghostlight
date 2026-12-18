"""Every aperture preset of the node, on one lens: ghosts (near field) and the star (far field).
    GL_WORK=<scratch> python3 dev/aperture_sheet.py out.png [preset index]      needs build/node_cli (tests/node_cli.cpp)"""
import os, re, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).resolve().parents[1]; W = Path(os.environ["GL_WORK"]); lens = sys.argv[2] if len(sys.argv) > 2 else "0"
src = (H / "src/GhostLight.cpp").read_text()
names = re.findall(r'"([^"]+)"', re.search(r"kAperture\[\] = \{(.*?)nullptr", src, re.S)[1])[1:]
rows = [[float(x.rstrip("f")) for x in r.split(",")] for r in re.findall(r"\{([-\d.f, ]+)\}", re.search(r"static const P t\[\] = \{(.*?)\};", src, re.S)[1])]
M = np.array([[1.70505, -.62179, -.08326], [-.13026, 1.14080, -.01055], [-.02400, -.12897, 1.15297]])
def run(args, name):
    subprocess.run([str(H / "build/node_cli"), lens, str(W / name)] + args, check=True, capture_output=True)
    return np.fromfile(W / name, "f4").reshape(1080, 1920, 3)[::-1]
def im(a, g):
    x = 1 - np.exp(-np.maximum(a @ M.T * g, 0)); return Image.fromarray((x ** (1 / 2.2) * 255).astype("u1"))
F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
TW, TH = 480, 270; cv = Image.new("RGB", (4 * (TW + 6) + 6, 5 * (TH + 28) + 6), (16, 16, 18)); d = ImageDraw.Draw(cv)
for i, (n, r) in enumerate(zip(names, rows)):
    ap = ["curve=%g" % r[0], "wear=%g" % r[1], "dust=%g" % r[2], "scratches=%g" % r[3], "smear=%g" % r[4], "hairs=%g" % r[5], "onion=%g" % r[6]]
    c, k = (i % 2) * 2, i // 2; x0, y0 = 6 + c * (TW + 6), 6 + k * (TH + 28)
    a = im(run(["fno=5.6", "blades=9", "spikes=0", "exposure=2"] + ap, "a.f32"), 6.0).crop((150, 300, 1110, 840))
    s = im(run(["ghosts=0", "fno=11", "blades=9", "x=0.5", "y=0.5", "light=0.25", "exposure=6"] + ap, "s.f32"), 0.35)
    cv.paste(a.resize((TW, TH), Image.LANCZOS), (x0, y0 + 22)); cv.paste(s.crop((960 - 480, 540 - 270, 960 + 480, 540 + 270)).resize((TW, TH), Image.LANCZOS), (x0 + TW + 6, y0 + 22)); d.text((x0 + 2, y0 + 2), n, fill=(210, 210, 210), font=F)
cv.save(sys.argv[1]); print(len(names), "presets")
