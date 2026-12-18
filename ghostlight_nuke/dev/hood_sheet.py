"""The hood / matte box, before and after: GhostLight's whole flare (ghosts + starburst, the node's defaults) with no hood, a
60 mm round hood, a 60 mm matte box and a 120 mm matte box, for a sun just outside the frame (the BodyFlare sheet's).
    GL_WORK=<scratch> python3 dev/hood_sheet.py out.png        needs build/node_cli (tests/node_cli.cpp)"""
import math, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).resolve().parents[1]; W = Path(os.environ["GL_WORK"]); W.mkdir(parents=True, exist_ok=True)
M = np.array([[1.70505, -.62179, -.08326], [-.13026, 1.14080, -.01055], [-.02400, -.12897, 1.15297]])   # ACEScg -> Rec.709
F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15); FB = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
FS = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
RW, RH, HALF, EFL = 1440, 960, 18.0, 58.0                     # full frame 3:2; the Helios 44-2's focal length (its lens data: 58)
LENS, SUN = "0", "0.53"

def beside(deg):                                              # x (fraction of the width) of a light `deg` beyond the right edge
    return (RW + (math.tan(math.atan(HALF / EFL) + math.radians(deg)) * EFL - HALF) * RW / (2 * HALF)) / RW

def render(name, deg, hood):
    out = W / (name + ".f32")
    a = [str(H / "build/node_cli"), LENS, str(out), "W=%d" % RW, "H=%d" % RH, "halfX=%g" % HALF, "x=%.6f" % beside(deg), "y=0.5",
         "fno=2", "blades=6", "light=" + SUN, "nL=16"] + hood
    subprocess.run(a, check=True, capture_output=True, env=dict(os.environ, GL_LAYERS=str(W / name)))
    img = np.fromfile(out, "f4").reshape(RH, RW, 3)[::-1]
    gh = np.fromfile(str(W / name) + "_ghosts.f32", "f4").sum()
    return img, gh

def show(a, g):
    x = 1 - np.exp(-np.maximum(a @ M.T * g, 0))
    return Image.fromarray((np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype("u1")).resize((480, 320), Image.LANCZOS)

COLS = [("no hood", []), ("round hood, 60 mm", ["hood=1", "hood_depth=60"]), ("matte box, 60 mm", ["hood=2", "hood_depth=60"]),
        ("matte box, 120 mm", ["hood=2", "hood_depth=120"])]
ROWS = [6.0, 8.5]
PW, PH, TOP, LEFT = 480, 320, 108, 150
cv = Image.new("RGB", (LEFT + 4 * (PW + 8) + 8, TOP + len(ROWS) * (PH + 50) + 10), (24, 24, 26)); d = ImageDraw.Draw(cv)
d.text((12, 10), "A hood or matte box in front of the lens (its opening just clears the frame)  -  GhostLight, the whole flare", fill=(235, 235, 235), font=FB)
d.text((12, 42), "Helios 44-2 58mm f/2, 6 blades, a sun (0.53 deg) beside a full-frame 3:2 frame; ghosts and starburst, the node's defaults. The same knobs as "
       "BodyFlare's (hood, depth, clearance): link them and both nodes see one hood.", fill=(190, 190, 190), font=FS)
d.text((12, 60), "The box cuts the ghosts the shadowed part of the beam would have made; the round hood is cut for the corners, so beside the frame it cuts less. "
       "The starburst keeps its own lens (lens-agnostic, by design) and is not clipped.", fill=(190, 190, 190), font=FS)
d.text((12, 78), "Every panel at the same display exposure (set from the unhooded render).", fill=(150, 150, 150), font=FS)
for r, deg in enumerate(ROWS):
    imgs = [render("r%d_c%d" % (r, c), deg, h) for c, (_, h) in enumerate(COLS)]
    base = imgs[0][0]; g = 0.9 / max(1e-12, np.percentile(base @ M.T, 99.7))
    y0 = TOP + r * (PH + 50)
    d.text((12, y0 + PH // 2 - 18), "Helios 44-2\nsun %.1f deg right\nof the frame" % deg, fill=(220, 220, 220), font=F)
    for c, ((label, _), (img, gh)) in enumerate(zip(COLS, imgs)):
        x0 = LEFT + c * (PW + 8)
        d.rectangle([x0, y0, x0 + PW, y0 + 24], fill=(0, 0, 0)); d.text((x0 + 8, y0 + 4), label, fill=(230, 230, 230), font=F)
        cv.paste(show(img, g), (x0, y0 + 24))
        d.rectangle([x0, y0 + 24 + PH, x0 + PW, y0 + PH + 46], fill=(0, 0, 0))
        d.text((x0 + 8, y0 + PH + 28), "ghost light %.1f%% of no hood" % (100 * gh / max(1e-30, imgs[0][1])), fill=(200, 200, 200), font=FS)
cv.save(sys.argv[1]); print("saved", sys.argv[1])
