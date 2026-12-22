"""A drawing of the node's properties panel, generated from the knob definitions in src/GhostLight.cpp.
(A drawing: Nuke itself can't run on this Mac.)    python3 dev/panel_sheet.py out.png"""
import re, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(H.parent / "nuke")]
src = (H / "src/GhostLight.cpp").read_text() if len(sys.argv) < 3 else Path(sys.argv[2]).read_text();   # (argv[2]: another copy of the node)
hdr = (H / "src/gl_scatter.h").read_text(); hap = (H / "src/gl_aperture.h").read_text()
body = src[src.index("void knobs(Knob_Callback f)"):src.index("// ---- panel behaviour")]
arr = {m[1]: [x for x in re.findall(r'"([^"]*)"', m[2])] for m in re.finditer(r"static const char\* const (k\w+)\[\] = \{(.*?)\};", src, re.S)}
for hf in ("src/gl_coating.h", "src/gl_walls.h"):   # menus defined in the headers (the coatings, the matte box's)
    arr.update({m[1]: re.findall(r'"([^"]*)"', m[2]) for m in re.finditer(r"static const char\* const (k\w+)\[\] = \{(.*?)\};", (H / hf).read_text(), re.S)})
ENUMS = {m[1]: int(m[2]) for m in re.finditer(r"\b(k\w+) = (\d+)", re.search(r"(enum Finish.*?enum IRCut[^;]*;)", (H / "src/bf_core.h").read_text(), re.S)[1])}
ENUMS.update({m[1]: int(m[2]) for m in re.finditer(r"\b(k\w+) = (\d+)", "".join(re.findall(r"enum \w+ \{[^}]*\}", (H / "src/gl_loops.h").read_text())))})   # gll::kBezel etc.
_w = (H / "src/gl_walls.h").read_text()
arr["glw::kWallKinds"], arr["glw::kWallFinishes"] = arr["kWallKinds"], arr["kWallFinishes"]
arr["glw::presetMenu()"] = ["custom"] + re.findall(r'\{"([^"]+)", \{k', _w)            # the matte box presets (gl_walls.h kPresets)
ENUMS.update({"glw::" + m[1]: int(m[2]) for m in re.finditer(r"\b(k\w+) = (\d+)", "".join(re.findall(r"enum \w+ \{[^}]*\}", _w)))})
arr["glc::kLensMenu"] = re.findall(r'"((?:[^"\\]|\\.)*)"', re.search(r"kLensMenu\[\] = \{(.*?)nullptr", (H / "src/gen/gl_presets.inc").read_text(), re.S)[1])
def default(var):
    if var.startswith("_ap."):
        n = var[4:]; m = re.search(r"\b%s = ([-\w.]+?)f?[;,]" % n, hap); return m[1]
    if var.startswith("_st.") and "marks." not in var:
        return re.search(r"\b%s = ([-\w.]+?)f?[;,]" % var[4:], (H / "src/gl_starburst.h").read_text())[1]
    if var.startswith("_ring."):
        return re.search(r"\b%s = ([-\w.]+?)f?;" % var[6:], (H / "src/gl_rings.h").read_text())[1]
    if var.startswith("_sc."):
        n = var[4:]; m = re.search(r"\b%s = ([-\w.]+?)f?[;,]" % n, hdr)
        o = re.search(r"_sc\.%s = ([-\d.]+)f?;" % n, src); return (o or m)[1] if (o or m) else "0"
    m = re.search(r"\b%s(?:\[\d\])? = (\{[^}]*\}|[-\w.:]+?)f?[;,]" % re.escape(var), src)
    v = m[1] if m else "0"
    if v in ENUMS: return str(ENUMS[v])                                         # glw::kFlocked etc. (the matte box's menus)
    return str(ENUMS[v.split("::")[-1]]) if v.split("::")[-1] in ENUMS else v      # bf::kSatin etc. (the body flare's menus)
items = []                                     # (kind, label, value, range, sameline, knob name)
for m in re.finditer(r'(Tab_knob|Divider|Enumeration_knob|Float_knob|Int_knob|Bool_knob|XY_knob|Color_knob|File_knob|PyScript_knob|Input_Channel_knob|Named_Text_knob|SetRange|ClearFlags|SetFlags|BeginGroup)\(f(.*?)\);', body, re.S):
    k, a = m[1], m[2]; q = re.findall(r'"((?:[^"\\]|\\.)*)"', a); var = (re.search(r"&?(_[\w.]+)", a) or [None, ""])[1]
    if k == "Tab_knob": items.append(["tab", q[0], None, None, False, None])
    elif k == "Divider": items.append(["div", q[0] if q else "", None, None, False, None])
    elif k == "SetRange": items[-1][3] = [float(x) for x in re.findall(r"[-\d.]+", a.replace("glc::MG", "2048"))]   # (paths: up to glc::MG)
    elif k == "ClearFlags": items[-1][4] = True
    elif k == "SetFlags":
        if "INVISIBLE" in a: pass
    elif k == "Enumeration_knob":
        an = re.search(r"(k\w+|glc::kLensMenu)", a.split(",", 2)[2])
        an = "glc::kLensMenu" if "kLensMenu" in a else "glw::presetMenu()" if "presetMenu" in a else ("glw::" if "glw::k" in a else "") + an[1]
        items.append(["enum", q[-1] if q else "", arr[an][int(float(default(var)))], None, False, q[0] if q else None])
    elif k == "Named_Text_knob": items.append(["text", q[0], q[-1] if len(q) > 1 else "", None, False, q[0]])
    elif k == "PyScript_knob": items.append(["button", q[-1], None, None, False, q[0]])
    elif "_pair[" in a: items.append(["pairs", "", None, None, False, "pairs"])
    else: items.append([{"Float_knob": "slider", "Int_knob": "slider", "Bool_knob": "bool", "XY_knob": "xy", "Color_knob": "color", "File_knob": "file", "Input_Channel_knob": "chan"}[k], q[-1], default(var), None, False, q[0] if q else None])
def _strs(name): return re.findall(r'"([^"]*)"', re.search(r"\b%s\[[^\]]*\] = \{(.*?)\};" % name, src, re.S)[1])
EL_ON, EL_SOLO = _strs("kElementOn"), _strs("kElementSolo")
EL_KNOBS = [_strs(n) for n in re.findall(r"\bkKnobs\w+", re.search(r"kElementKnobs\[kElements\] = \{(.*?)\};", src, re.S)[1])]
def values(over=None):
    v = {it[5]: it[2] for it in items if it[5]}; v.update(over or {}); return v
def greyed(v):
    """the knobs the node greys for these values (the same rules as refreshPanel; per-pixel source mode not drawn)"""
    t = lambda k: str(v.get(k)) in ("true", "1", "1.0")
    live = [t(EL_ON[e]) or t(EL_SOLO[e]) for e in range(len(EL_ON))]
    g = set()
    for e, ks in enumerate(EL_KNOBS):
        if not live[e]: g.update(ks)
    if not (live[0] or live[4]): g.update(["ringing", "pairs_on", "pairs_off", "pairs"])
    bev, loo = live[6] or live[7], live[8] or live[9]          # the bevel's two renders; the loops' two
    if not bev: g.update(_strs("kSharedBevel"))
    if not loo: g.update(_strs("kSharedLoops"))
    if not (bev or loo): g.update(_strs("kSharedBarrel"))
    if not (live[5] or bev or loo or live[10] or live[11]): g.add("ir_cut")
    fin, satin = live[5] and v.get("finish") != "flocked", live[5] and v.get("finish") == "satin black"
    if not fin: g.update(["texture", "cool_warm"])
    if not satin: g.update(["roughness", "tool_marks"])
    if not (satin and float(v.get("tool_marks", 0)) > 0): g.update(["mark_pitch", "mark_angle", "mark_irregularity"])
    return g
TEXT = {"info": "", "asphere_info": "this lens has no aspheric surfaces", "rainbow_info": "rainbow spacing at f/2: 35.2 px (550 nm)", "device_info": "CUDA: NVIDIA RTX (your card)", "starburst_info": "reaches about 920 px from the light at f/8 (red), less in blue"}
from ghostlight_nk import presets as PS
P0 = PS.PRESETS[0]; tot = sum(p[2] for p in P0["pairs"]); P0L = ["S%d > S%d  %.2f%%" % (p, q, 100 * sh / tot) for q, p, sh in P0["pairs"]]
TEXT["info"] = "58.0 mm  f/2  %d of %d ghost paths (100.0%% of their light)" % (len(P0L), len(P0L))
F = lambda s: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s)
f13, f12, f16 = F(13), F(12), F(16)
BG, ROW, TXT, DIM, FLD, LINE, TAB = (50, 50, 50), (42, 42, 42), (205, 205, 205), (150, 150, 150), (34, 34, 34), (82, 82, 82), (62, 62, 62)
tabs = []
for it in items:
    if it[0] == "tab": tabs.append((it[1], []))
    else: tabs[-1][1].append(it)
PW, LX = 470, 158
def panel(name, its, chrome=True, over=None):
    V = values(over); G = greyed(V); dim = []          # (the greyed knobs: dimmed after drawing)
    if V.get("source_mode") != "per pixel (alpha)":     # (the per-pixel knobs: hidden for the xy position source, as refreshPanel does)
        its = [it for it in its if it[5] not in ("mask_channel", "threshold", "max_sources", "per_pixel", "anchors", "reference")]
    rows = []
    for it in its:
        if it[4] and rows and rows[-1][0][0] not in ("div", "text"): rows[-1].append(it)
        elif it[0] == "pairs":
            if not any(r[0][0] == "pairs" for r in rows): rows.append([it])
        elif it[0] == "button" and rows and rows[-1][0][0] in ("button", "file"): rows[-1].append(it)
        elif it[0] == "bool" and it[1] in ("layers",) : rows[-1].append(it)
        else: rows.append([it])
    tall = lambda r: 27 + (15 * str(r[0][2]).count("<br>") if r[0][0] == "text" else 0)
    h = (96 if chrome else 12) + sum({"div": 34, "pairs": 22 * 12 + 16}.get(r[0][0], tall(r)) for r in rows) + 16
    im = Image.new("RGB", (PW, h), BG); d = ImageDraw.Draw(im)
    if chrome: d.rectangle([0, 0, PW, 30], fill=(38, 38, 38)); d.text((12, 8), "GhostLight1", fill=TXT, font=f13)
    y = 8
    if chrome:
        x = 8
        for t, _ in tabs:
            w = int(d.textlength(t, font=f13)) + 20; on = t == name
            d.rectangle([x, 40, x + w, 66], fill=BG if on else (40, 40, 40), outline=LINE); d.text((x + 10, 46), t, fill=TXT if on else DIM, font=f13); x += w + 2
        d.line([0, 66, PW, 66], fill=LINE); 
        y = 80
    for r in rows:
        k = r[0][0]
        if k == "div":
            d.line([10, y + 14, PW - 10, y + 14], fill=LINE)
            if r[0][1]: w = d.textlength(r[0][1], font=f13); d.rectangle([14, y + 4, 24 + w, y + 24], fill=BG); d.text((19, y + 6), r[0][1], fill=(230, 230, 230), font=f13)
            y += 34; continue
        if k == "pairs":
            if "pairs" in G: dim.append((0, y, PW, y + 22 * 12 + 10))
            for i, s in enumerate(P0L[:48]):
                X, Y = 14 + (i % 4) * 113, y + (i // 4) * 22
                d.rectangle([X, Y + 3, X + 12, Y + 15], outline=DIM, fill=FLD); d.line([X + 3, Y + 9, X + 5, Y + 12, X + 10, Y + 5], fill=(235, 170, 60), width=2); d.text((X + 16, Y + 3), s, fill=TXT, font=F(10))
            y += 22 * 12 + 16; continue
        x = LX; starts = []
        for j, (kk, lab, val, rng, same, kn) in enumerate(r):
            val = V.get(kn, val) if kn else val; starts.append((x if j else 0, kn))
            if kk == "text":
                for n, line in enumerate(TEXT.get(lab, val).split("<br>")): d.text((LX - 140, y + 5 + 15 * n), line, fill=DIM, font=f12)
                continue
            if kk == "button":
                w = int(d.textlength(lab, font=f12)) + 20; X = x if j else (LX if len(r) == 1 else LX)
                d.rounded_rectangle([X, y + 2, X + w, y + 22], 3, fill=(72, 72, 72), outline=LINE); d.text((X + 10, y + 5), lab, fill=TXT, font=f12); x = X + w + 8; continue
            if kk == "bool":
                X = x if j else LX; on = val in ("true", "1")
                d.rectangle([X, y + 5, X + 13, y + 18], outline=DIM, fill=FLD)
                if on: d.line([X + 3, y + 11, X + 6, y + 15, X + 11, y + 7], fill=(235, 170, 60), width=2)
                d.text((X + 19, y + 5), lab, fill=TXT, font=f12); x = X + 30 + int(d.textlength(lab, font=f12)); continue
            lw = d.textlength(lab, font=f12)
            if j == 0: d.text((LX - 8 - lw, y + 5), lab, fill=TXT, font=f12)
            else: d.text((x + 4, y + 5), lab, fill=TXT, font=f12); x += lw + 10
            if kk in ("enum", "chan"):
                s = {"Chan_Alpha": "rgba.alpha"}.get(val, val); s = s if d.textlength(s, font=f12) < 250 else s[:38] + "…"
                w = min(PW - 12 - x, max(150, int(d.textlength(s, font=f12)) + 34))
                d.rounded_rectangle([x, y + 2, x + w, y + 22], 3, fill=(66, 66, 66), outline=LINE); d.text((x + 8, y + 5), s, fill=TXT, font=f12); d.polygon([(x + w - 14, y + 10), (x + w - 6, y + 10), (x + w - 10, y + 15)], fill=DIM); x += w + 8
            elif kk == "file": d.rectangle([x, y + 2, x + 200, y + 22], fill=FLD, outline=LINE); x += 208
            elif kk == "xy":
                for v in re.findall(r"[\d.]+", val): d.rectangle([x, y + 2, x + 62, y + 22], fill=FLD, outline=LINE); d.text((x + 6, y + 5), v.rstrip("0").rstrip("."), fill=TXT, font=f12); x += 68
            elif kk == "color":
                d.rectangle([x, y + 2, x + 48, y + 22], fill=FLD, outline=LINE); d.text((x + 6, y + 5), "1", fill=TXT, font=f12); d.rectangle([x + 54, y + 2, x + 76, y + 22], fill=(235, 235, 235)); x += 84
            else:
                v = float(val); s = ("%.4g" % v); d.rectangle([x, y + 2, x + 52, y + 22], fill=FLD, outline=LINE); d.text((x + 6, y + 5), s, fill=TXT, font=f12); x += 60
                w = (PW - 16 - x) if len(r) == 1 else min(120, PW - 16 - x)
                d.line([x, y + 12, x + w, y + 12], fill=LINE, width=3); lo, hi = (rng or [0, 1])[:2]
                t = max(0, min(1, (v - lo) / (hi - lo))); X = x + t * w; d.rectangle([X - 3, y + 5, X + 3, y + 19], fill=(150, 150, 150)); x += w + 8
        for i, (sx, kn) in enumerate(starts):
            if kn in G: dim.append((sx, y, starts[i + 1][0] if i + 1 < len(starts) else PW, y + 25))
        y += 27 + (15 * str(r[0][2]).count("<br>") if k == "text" else 0)
    for b in dim:                                  # greyed: as Nuke draws a disabled knob, faint
        box = tuple(int(v) for v in b); im.paste(Image.blend(im.crop(box), Image.new("RGB", (box[2] - box[0], box[3] - box[1]), BG), 0.62), box[:2])
    return im
if __name__ == "__main__":
    ims = [panel(n, i) for n, i in tabs]
    # columns: main | aperture over scatter | edge flare over barrel | matte box over quality | pairs
    by = dict(zip([n for n, _ in tabs], ims))
    def stack(*a):
        c = Image.new("RGB", (PW, sum(x.height for x in a) + 14 * (len(a) - 1)), (22, 22, 22)); y = 0
        for x in a: c.paste(x, (0, y)); y += x.height + 14
        return c
    cols = [by["GhostLight"], stack(by["Aperture"], by["Source scatter"]), stack(by["Edge flare"], by["Barrel"]), stack(by["Matte box"], by["Quality"]), by["Pairs"]]
    HH = max(c.height for c in cols) + 46
    cv = Image.new("RGB", (len(cols) * PW + 60, HH), (22, 22, 22)); d = ImageDraw.Draw(cv)
    d.text((12, 12), "GhostLight properties panel, drawn from the node's knob definitions (not a screenshot)", fill=(190, 190, 190), font=f16)
    for i, c in enumerate(cols): cv.paste(c, (10 + i * (PW + 10), 40))
    cv.save(sys.argv[1]); print(cv.size)
