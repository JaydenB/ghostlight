// A whole node frame without Nuke (ghostlight_render):  node_cli <preset> <out.f32> key=value ...   [src=<W x H x 3 f32>] (per pixel)
// layers=<prefix>: also writes <prefix>_ghosts.f32 etc.
// body=1: the body flare too (bf_core.h, as the node's Body flare tab): bgain finish tex tseed micro dye marks mpitch mangle
//   mjit ircut shutter sh (sensor height) mount tw th brays bbounces bsmooth; with the same light, iris, coatings and hood.
// bevel=1 loops=1: the lens barrel's ring and loops (gl_loops.h): vgain vmarks vdeg, lgain metal satin lmarks lstreaks lseed,
//   soft=<the soft white's gain, 0 off> lrays lsmooth glints=1 / vglints=1: the loops' / the Soviet ring's soft white traced as tool marks too
//   (the node's 'tool marks' dissolve above 0; 0, smooth, as released), lmix / vmix the dissolve in the output (1; layers: _loops_marks.f32 =
//   tool marks less smooth), glints' size: lfacet vfacet (um) gdisp (rainbow length) gblur (px) gband; lip=1: the Lip Ring (lipgain lipsize)
// Prints the time of each repeat (the first includes building kernels and compiling shaders).
#include "gl_scratches.h"
#include "gl_frame.h"
#include "bf_core.h"
#include "gl_loops.h"
#include "gl_walls.h"
#include <chrono>
#include <fstream>
#include <cstdlib>
#include <map>
#include <sstream>
int main(int argc, char** argv) {
  std::map<std::string, double> a; std::string src, coats, corder, only, lensfile, path, obst;
  for (int i = 3; i < argc; ++i) {
    std::string s = argv[i]; auto e = s.find('=');
    if (s.substr(0, e) == "src") src = s.substr(e + 1); else if (s.substr(0, e) == "coats") coats = s.substr(e + 1); else if (s.substr(0, e) == "corder") corder = s.substr(e + 1);
    else if (s.substr(0, e) == "only") only = s.substr(e + 1); else if (s.substr(0, e) == "lensfile") lensfile = s.substr(e + 1);
    else if (s.substr(0, e) == "path") path = s.substr(e + 1);
    else if (s.substr(0, e) == "obst") obst = s.substr(e + 1); else a[s.substr(0, e)] = std::atof(s.c_str() + e + 1);
  }
  auto g = [&](const char* k, double d) { auto it = a.find(k); return it == a.end() ? d : it->second; };
  glc::LensData L; std::string err;
  if (!lensfile.empty()) {                 // lensfile=<a lens blob (python/ghostlight_cpp blob.lens_blob)>: a lens of my own
    std::ifstream in(lensfile); std::stringstream ss; ss << in.rdbuf();
    if (!glc::parseLens(ss.str(), L, err)) { std::printf("%s\n", err.c_str()); return 2; }
  } else if (!glc::parseLens(glc::kPresetData[std::atoi(argv[1])], L, err)) { std::printf("%s\n", err.c_str()); return 2; }
  glc::FrameSettings F; glc::Settings& S = F.S; glc::ScatterSettings& C = F.scatter;
  S.W = int(g("W", 1920)); S.H = int(g("H", 1080)); S.halfX = float(g("halfX", 18)); S.lightX = float(g("x", 0.72) * S.W); S.lightY = float(g("y", 0.68) * S.H);
  S.space = int(g("space", 0));            // 0 ACEScg (the node's default), 1 Rec.709 linear
  S.fno = float(g("fno", 0)); S.blades = int(g("blades", 6)); S.irisRotDeg = float(g("rot", 0)); S.nL = int(g("nL", 16)); S.lightSizeDeg = float(g("light", 0)); S.focusMm = float(g("focus", 0));   // focus=<mm>
  S.lightDistMm = float(g("dist", 0));   // dist=<mm>: the light's distance (0: infinity)
  F.energy = float(1e5 * std::pow(2, g("exposure", 0))); F.sourceGain = float(std::pow(2, g("exposure", 0)));
  F.threshold = float(g("threshold", 1)); F.maxSources = int(g("sources", 64)); F.ghosts = g("ghosts", 1) != 0; F.ghostGain = float(g("gain", 1));
  S.maxGhosts = std::max(1, std::min(int(g("paths", 48)), glc::MG));      // paths=<n>: the node's "paths" knob (all: 2048)
  F.reference = g("reference", 0) != 0; F.anchors = int(g("anchors", 0)); F.hotShare = float(g("hot", 0.5));
  F.gpu = g("gpu", 1) != 0; F.legacyCpu = g("legacy", 0) != 0; F.meshPx = float(g("meshPx", 1.5)); F.preview = int(g("preview", 0)); F.rays = int(g("rays", 160)); F.split = g("split", 0) != 0;
  C.spikes = g("spikes", 1) != 0; C.spikeGain = float(g("spikeGain", 1)); C.spikeScale = float(g("spikeSize", 1));
  C.dots = g("dots", 0) != 0; C.dotGain = float(g("dotGain", 1)); C.pitchUm = float(g("pitch", 5.98)); C.fill = float(g("fill", 0.62));
  C.maxOrder = int(g("orders", 6)); C.reflectorMm = float(g("L", 0)); C.reflector = int(g("reflector", 0)); C.depthWaves = float(g("depth", 1.15));
  C.veil = g("veil", 0) != 0; C.veilGain = float(g("vgain", 0.03)); C.veilSpread = float(g("vspread", 0.12)); C.veilFalloff = float(g("vfall", 1.5));
  glc::ApertureSettings& A = F.aperture;
  A.ringing = float(g("ringing", 1)); A.dust = float(g("dust", 0)); A.scratches = float(g("scratches", 0)); A.smear = float(g("smear", 0)); A.hairs = float(g("hairs", 0)); A.onion = float(g("onion", 0));
  A.seedDust = A.seedScratches = A.seedSmear = A.seedHairs = A.seedOnion = S.bladeSeed = int(g("seed", 0));
  S.coat.preset = int(g("coat", 0)); S.coat.seed = int(g("coatSeed", 0));
  {                                        // the starburst's own lens and obstacles: sopen= glow= fringe= sdust= sscratches= ssmear= shairs= sstrokes= scrack= sseed= orot= ; obst=<f32 file>:<w>:<h>
    glc::StarSettings& St = F.star;
    St.marks.dust = float(g("sdust", 0)); St.marks.scratches = float(g("sscratches", 0)); St.marks.smear = float(g("ssmear", 0)); St.marks.hairs = float(g("shairs", 0));
    St.marks.seedDust = St.marks.seedScratches = St.marks.seedSmear = St.marks.seedHairs = int(g("sseed", 0));
    St.strength = float(g("ostrength", 1)); St.scale = float(g("oscale", 1)); St.rotDeg = float(g("orot", 0));
    St.fnoOpen = float(g("sopen", 2)); St.glow = float(g("glow", 0.5)); St.fringe = float(g("fringe", 0.5));   // the starburst's own lens
    St.strokes = float(g("sstrokes", 0)); St.crack = float(g("scrack", 0)); St.seed = int(g("sseed", 0));
    if (!obst.empty()) {
      const auto c1 = obst.find(':'), c2 = obst.rfind(':');
      St.iw = std::atoi(obst.substr(c1 + 1, c2 - c1 - 1).c_str()); St.ih = std::atoi(obst.substr(c2 + 1).c_str());
      St.image.resize(size_t(St.iw) * St.ih);
      std::ifstream(obst.substr(0, c1), std::ios::binary).read(reinterpret_cast<char*>(St.image.data()), St.image.size() * 4);
      double h = 0; for (size_t i = 0; i < St.image.size(); i += 97) h = h * 1.0000001 + St.image[i] * (i % 13 + 1);
      St.imageKey = h;
    }
  }
  if (!coats.empty()) {                    // a family of my own: coats=share:Mat@nm/Mat@nm;share:... (fitting, presets in the making)
    S.coat.custom = true; S.coat.family = glc::CoatFamily(); S.coat.family.jitter = g("cjit", 0.02);
    static const char* const films[] = {"MgF2", "SiO2", "Al2O3", "CeF3", "ZrO2", "Ta2O5", "ZnS", "TiO2"};
    std::stringstream ks(coats); std::string kind;
    while (std::getline(ks, kind, ';')) {
      glc::CoatKind K{std::atof(kind.c_str()), {}, "custom"};
      std::stringstream ls(kind.substr(kind.find(':') + 1)); std::string layer;
      while (std::getline(ls, layer, '/')) {
        const auto at = layer.find('@'); const std::string m = layer.substr(0, at);
        int f = -1; for (int i = 0; i < 8; ++i) if (m == films[i]) f = i;
        if (m == "BARE" || m.empty()) continue;                // an uncoated surface
        if (m.rfind("SL", 0) == 0) { const auto st = glc::singleMgF2(std::atof(m.c_str() + 2)); K.stack.insert(K.stack.end(), st.begin(), st.end()); continue; }   // SL540: a single quarter wave at 540 nm
        if (f < 0) { std::printf("unknown film %s\n", m.c_str()); return 2; }
        K.stack.push_back({f, std::atof(layer.c_str() + at + 1)});
      }
      S.coat.family.kinds.push_back(K);
    }
    if (!corder.empty()) { std::stringstream os(corder); std::string k; while (std::getline(os, k, ',')) S.coat.family.base.push_back(std::atoi(k.c_str())); }   // corder=0,1,2,...: seed 0's kinds
  }
  S.bladeCurve = float(g("curve", 0)); S.bladeWear = float(g("wear", 0)); S.clearStop = int(g("clear", 1));
  F.rings.on = g("rings", 0) != 0; F.rings.finish = int(g("rfinish", 2)); F.rings.thickMm = float(g("rthick", 0.08)); F.rings.gain = float(g("rgain", 1)); F.rings.wear = float(g("rwear", 1)); F.rings.seed = int(g("rseed", 0));   // the metal aperture rings
  S.hood = int(g("hood", 0)); S.hoodDepth = float(g("hood_depth", 100)); S.hoodClearDeg = float(g("hood_clearance", 0));   // hood=1 round, 2 matte box
  if (!only.empty()) {                     // only=3,5: just these ghost paths (by rank)
    F.pairOn.assign(glc::MG, 0); std::stringstream os(only); std::string k;
    while (std::getline(os, k, ',')) { const int i = std::atoi(k.c_str()); if (i >= 0 && i < glc::MG) F.pairOn[size_t(i)] = 1; }
  }
  std::vector<float> img;
  if (!src.empty()) { F.mode = 1; img.resize(size_t(S.W) * S.H * 3); std::ifstream(src, std::ios::binary).read(reinterpret_cast<char*>(img.data()), img.size() * 4); }
  glc::FlareFrame f; glc::FrameLayers O;
  // the body flare (BodyFlare's renderer), from the same lens, light, iris, coatings and hood: GhostLight's units
  auto bodyFlare = [&](std::vector<float>& o, const std::string& lay) {
    if (g("body", 0) == 0 || F.mode != 0) return;
    bf::Settings B;
    B.W = S.W; B.H = S.H; B.halfX = S.halfX; B.sensorH = float(g("sh", 24)); B.lightX = S.lightX; B.lightY = S.lightY;
    B.fno = S.fno; B.blades = S.blades; B.rotDeg = S.irisRotDeg; B.clearStop = S.clearStop;
    B.bladeCurve = S.bladeCurve; B.bladeWear = S.bladeWear; B.bladeSeed = S.bladeSeed;
    B.lightSizeDeg = S.lightSizeDeg; for (int c = 0; c < 3; ++c) B.light[c] = F.energy;
    B.nL = S.nL; B.space = S.space; B.coatPreset = S.coat.preset; B.coatSeed = S.coat.seed;
    B.finish = int(g("finish", 0)); B.textureDeg = float(g("tex", 3)); B.textureSeed = int(g("tseed", 0)); B.microUm = float(g("micro", 0.25));
    B.dyeCast = float(g("dye", 0)); B.markDepthUm = float(g("marks", 0)); B.markPitchUm = float(g("mpitch", 10));
    B.markAngleDeg = float(g("mangle", 0)); B.markJitter = float(g("mjit", 0)); B.ircut = int(g("ircut", 0)); B.shutter = g("shutter", 1) != 0;
    B.mountToSensor = float(g("mount", 18)); B.throatW = float(g("tw", 41)); B.throatH = float(g("th", 30));
    B.hood = S.hood; B.hoodDepth = S.hoodDepth; B.hoodMarginDeg = S.hoodClearDeg;
    B.rays = int(g("brays", 1536)); B.bounces = int(g("bbounces", 6)); B.smoothPx = float(g("bsmooth", 4));
    bf::Result R; std::string e;
    if (!bf::render(L, B, R, e)) { std::printf("body flare failed: %s\n", e.c_str()); return; }
    const float gain = float(g("bgain", 1));
    for (size_t i = 0; i < o.size() && i < R.rgb.size(); ++i) o[i] += gain * R.rgb[i];
    std::printf("body flare: %.0f ms, %.2f%% of the beam\n", 1000 * R.seconds, 100 * R.wallShare);
    if (!lay.empty()) std::ofstream(lay + "_body.f32", std::ios::binary).write(reinterpret_cast<const char*>(R.rgb.data()), R.rgb.size() * 4);
  };
  auto barrel = [&](std::vector<float>& o, const std::string& lay) {      // the front bevel's ring, the metal's loops, the Lip Ring
    if (F.mode != 0) return;
    static const char* const on[3] = {"bevel", "loops", "lip"};
    for (int i = 0; i < 3; ++i) {
      if (g(on[i], 0) == 0) continue;
      gll::Settings Q; bf::Settings& B = Q.b; Q.loops = i == 1; Q.bevel = i == 0; Q.lip = i == 2; Q.lipFrac = float(g("lipsize", 0.83));
      B.W = S.W; B.H = S.H; B.halfX = S.halfX; B.lightX = S.lightX; B.lightY = S.lightY; B.fno = S.fno; B.blades = S.blades; B.rotDeg = S.irisRotDeg; B.clearStop = S.clearStop;
      B.bladeCurve = S.bladeCurve; B.bladeWear = S.bladeWear; B.bladeSeed = S.bladeSeed; B.lightSizeDeg = S.lightSizeDeg; for (int c = 0; c < 3; ++c) B.light[c] = F.energy;
      B.nL = S.nL; B.space = S.space; B.coatPreset = S.coat.preset; B.coatSeed = S.coat.seed; B.ircut = int(g("ircut", 0)); B.hood = S.hood; B.hoodDepth = S.hoodDepth; B.hoodMarginDeg = S.hoodClearDeg;
      Q.focusMm = S.focusMm; Q.bevelMarks = int(g("vmarks", 0)); Q.bevelDeg = float(g("vdeg", 44));
      Q.metal = int(g("metal", 0)); Q.satinUm = float(g("satin", 0.4)); Q.markDepthUm = float(g("lmarks", 1.8)); Q.streakDeg = float(g("lstreaks", 1.5)); Q.seed = i == 2 ? 0 : int(g("lseed", 0)); Q.glints = i == 0 ? g("vglints", 0) != 0 : i == 1 ? g("glints", 0) != 0 : false; if (a.count("vfacet")) Q.grindFacetUm = float(g("vfacet", 60));   // (the node's soft white looks: tool marks)
      if (i == 1 && g("lathe", 0) != 0) { Q.lobeDeg = 12; Q.lobeTDeg = float(g("latheT", 0.4)); Q.stripes = float(g("latheMarks", 0.8)); Q.streakMinMm = float(g("latheMin", 0.04)); Q.streakMaxMm = float(g("latheMax", 0.4)); }   // lathe=1: the loops' soft white off fine lathe marks (fibres pointing at the light); a smoother bore: latheMarks (their contrast) down, latheT (deg, the spread across them) up
      if (a.count("lfacet")) Q.facetUm = Q.facetAcrossUm = float(g("lfacet", 200)); if (a.count("gdisp")) Q.glintDisp = float(g("gdisp", 1));
      if (a.count("gblur")) Q.glintSmoothPx = float(g("gblur", 0)); if (a.count("gband")) Q.glintBand = float(g("gband", 0.15));
      Q.raysM = float(g("lrays", 2)); Q.smoothPx = float(g("lsmooth", 1.3));
      gll::Result R; std::string e; if (!gll::render(L, Q, R, e)) { std::printf("barrel failed: %s\n", e.c_str()); return; }
      const float gs = float(g(i == 2 ? "lipgain" : i ? "lgain" : "vgain", 1)), gw = i == 2 ? gs : float(g("soft", 0));   // the lip: sharp + soft, one gain
      const float mix = float(g(i ? "lmix" : "vmix", 1));   // (the dissolve, smooth 0 .. tool marks 1)
      for (size_t k = 0; k < o.size(); ++k) o[k] += gs * R.loops[k] + gw * (R.glow[k] + (R.marks.empty() ? 0.0f : mix * R.marks[k]));
      std::printf("%s: %.0f ms, %.3f%% + soft %.3f%% of the beam\n", i == 2 ? "Lip Ring" : i ? "metal loops" : "bevel ring", 1000 * R.seconds, 100 * R.loopShare, 100 * R.glowShare);
      if (!lay.empty()) {
        if (i == 2) { std::vector<float> I(R.loops); for (size_t k = 0; k < I.size(); ++k) I[k] += R.glow[k]; std::ofstream(lay + "_lip_ring.f32", std::ios::binary).write(reinterpret_cast<const char*>(I.data()), I.size() * 4); }
        else for (int s = 0; s < 3; ++s) { const auto& I = s == 2 ? R.marks : s ? R.glow : R.loops; if (I.empty()) continue;
          std::ofstream(lay + (i ? "_loops" : "_bevel") + (s == 2 ? "_marks.f32" : s ? "_soft.f32" : ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(I.data()), I.size() * 4); }
      }
    }
  };
  auto scratches = [&](std::vector<float>& o, const std::string& lay) {   // bokeh scratches (gl_scratches.h): samount scluster sdepth ssize sirregular sseed sgain
    if (F.mode != 0 || g("samount", 0) <= 0) return;
    gls::Settings Q; bf::Settings& B = Q.w.b;
    B.W = S.W; B.H = S.H; B.halfX = S.halfX; B.lightX = S.lightX; B.lightY = S.lightY; B.fno = S.fno; B.blades = S.blades; B.rotDeg = S.irisRotDeg; B.clearStop = S.clearStop;
    B.bladeCurve = S.bladeCurve; B.bladeWear = S.bladeWear; B.bladeSeed = S.bladeSeed; B.lightSizeDeg = S.lightSizeDeg; for (int c = 0; c < 3; ++c) B.light[c] = F.energy;
    B.nL = S.nL; B.space = S.space; B.coatPreset = S.coat.preset; B.coatSeed = S.coat.seed; B.ircut = int(g("ircut", 0)); Q.w.focusMm = S.focusMm; Q.w.lightDistMm = S.lightDistMm;
    Q.amount = float(g("samount", 60)); Q.cluster = float(g("scluster", 0.5)); Q.depth = float(g("sdepth", 0.5)); Q.seed = int(g("sseed", 0)); Q.size = float(g("ssize", 1)); Q.irregular = float(g("sirregular", 0.5));
    const auto t0 = std::chrono::steady_clock::now(); gls::Result R; std::string e; if (!gls::render(L, Q, R, e)) { std::printf("scratches failed: %s\n", e.c_str()); return; }
    const float gs = float(g("sgain", 1)); for (size_t k = 0; k < o.size(); ++k) o[k] += gs * R.rgb[k];
    std::printf("bokeh scratches: %.0f ms, %d lit\n", 1000 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), R.seen);
    if (!lay.empty()) std::ofstream(lay + "_scratches.f32", std::ios::binary).write(reinterpret_cast<const char*>(R.rgb.data()), R.rgb.size() * 4);
  };
  auto walls = [&](std::vector<float>& o, const std::string& lay) {       // the matte box flare (gl_walls.h): walls=1 (wpreset=<1..>
    if (F.mode != 0 || g("walls", 0) == 0) return;                       // or wkind wdepth wreach wflags wfinish), wrays (M), wgain
    glw::Settings Q; bf::Settings& B = Q.b;
    B.W = S.W; B.H = S.H; B.halfX = S.halfX; B.lightX = S.lightX; B.lightY = S.lightY; B.fno = S.fno; B.blades = S.blades; B.rotDeg = S.irisRotDeg; B.clearStop = S.clearStop;
    B.bladeCurve = S.bladeCurve; B.bladeWear = S.bladeWear; B.bladeSeed = S.bladeSeed; B.lightSizeDeg = S.lightSizeDeg; for (int c = 0; c < 3; ++c) B.light[c] = F.energy;
    B.nL = S.nL; B.space = S.space; B.coatPreset = S.coat.preset; B.coatSeed = S.coat.seed; B.ircut = int(g("ircut", 0));
    Q.focusMm = S.focusMm; Q.lightDistMm = S.lightDistMm; const int pr = int(g("wpreset", 0)); if (pr > 0 && pr <= glw::kNumPresets) Q.shape = glw::kPresets[pr - 1].s;
    Q.shape.kind = int(g("wkind", Q.shape.kind)); Q.shape.depth = float(g("wdepth", Q.shape.depth)); Q.shape.reach = float(g("wreach", Q.shape.reach));
    Q.shape.flags = float(g("wflags", Q.shape.flags)); Q.shape.finish = int(g("wfinish", Q.shape.finish)); Q.shape.open = float(g("wopen", Q.shape.open)); Q.raysM = float(g("wrays", 8)); Q.smoothPx = float(g("wsmooth", 1.3)); Q.marks = float(g("wmarks", 0)); Q.streaks = float(g("wstreaks", 0)); Q.markCount = int(g("wmcount", 1500)); Q.markSize = float(g("wmsize", 25)); Q.markSeed = int(g("wmseed", 0));
    if (g("wdebug", 0) != 0) { const glw::Box Bx = glw::boxFor(L, Q); for (const auto& q : Bx.q) { std::printf("quad"); for (int k = 0; k < 4; ++k) std::printf("  %.2f %.2f %.2f", q.c[k][0], q.c[k][1], q.c[k][2]); std::printf("   n %.3f %.3f %.3f\n", q.n[0], q.n[1], q.n[2]); }
      std::printf("lens %.2f plate %d %.2f %.2f %.2f\n", Bx.zLens, int(Bx.plate), Bx.pz, Bx.pX, Bx.pY); }
    const auto t0 = std::chrono::steady_clock::now();
    glw::Result R; std::string e; if (!glw::render(L, Q, R, e)) { std::printf("walls failed: %s\n", e.c_str()); return; }
    const float gs = float(g("wgain", 1)); for (size_t k = 0; k < o.size(); ++k) o[k] += gs * R.rgb[k];
    std::printf("matte box flare: %.0f ms, %.4f%% of the beam\n", 1000 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 100 * R.share);
    if (!lay.empty()) std::ofstream(lay + "_walls.f32", std::ios::binary).write(reinterpret_cast<const char*>(R.rgb.data()), R.rgb.size() * 4);
  };
  if (!path.empty()) {                     // path=<file of "x y" lines>: one frame per light position, kernels cached;
    std::ifstream pin(path); double px, py; int n = 0;   // writes <out>_NNN.f32 (and GL_LAYERS <prefix>_NNN_ghosts.f32)
    const char* lp = std::getenv("GL_LAYERS");
    if (g("aimonly", 0) != 0) {            // aimonly=1: just the light's solved direction for each position: x y tX tY
      const glc::SpectralTable& sp = glc::spectralTable(S.space, std::max(3, std::min(S.nL, glc::ML)));
      while (pin >> px >> py) { S.lightX = float(px * S.W); S.lightY = float(py * S.H); glc::Tracer T; glc::fillCommon(T, L, sp, S); T.init(); std::printf("%.6f %.6f  %.6f %.6f\n", px, py, T.tX, T.tY); }
      return 0;
    }
    while (pin >> px >> py) {
      S.lightX = float(px * S.W); S.lightY = float(py * S.H);
      if (!f.render(L, F, nullptr, O, err)) { std::printf("failed: %s\n", err.c_str()); return 3; }
      std::vector<float> o(size_t(S.W) * S.H * 3, 0.0f);
      for (auto* l : {&O.ghosts, &O.rings, &O.spikes, &O.dots, &O.veil}) for (size_t i = 0; i < l->size(); ++i) o[i] += (*l)[i];
      char nb[32]; std::snprintf(nb, sizeof nb, "_%03d", n);
      bodyFlare(o, lp ? std::string(lp) + nb : std::string()); barrel(o, lp ? std::string(lp) + nb : std::string()); walls(o, lp ? std::string(lp) + nb : std::string()); scratches(o, lp ? std::string(lp) + nb : std::string());
      std::ofstream(std::string(argv[2]) + nb + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(o.data()), o.size() * 4);
      if (lp) {                            // every layer of its own
        const char* nm[5] = {"ghosts", "rings", "spikes", "dots", "veil"}; const std::vector<float>* l[5] = {&O.ghosts, &O.rings, &O.spikes, &O.dots, &O.veil};
        for (int i = 0; i < 5; ++i) if (!l[i]->empty()) std::ofstream(std::string(lp) + nb + "_" + nm[i] + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(l[i]->data()), l[i]->size() * 4);
      }
      ++n;
    }
    std::printf("%d frames\n", n);
    return 0;
  }
  const float y0 = S.lightY;
  for (int rep = 0; rep < int(g("reps", 1)); ++rep) {
    if (F.mode == 0) S.lightY = y0 + 0.5f * float(rep);          // as a tracked light: the kernels stay cached
    const auto t = std::chrono::steady_clock::now();
    if (!f.render(L, F, F.mode ? &img : nullptr, O, err)) { std::printf("failed: %s\n", err.c_str()); return 3; }
    std::printf("%.0f ms  %d light(s)  %s%s\n", 1000 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(), O.nLights, O.used.c_str(), F.anchors > 0 && F.mode ? ("  " + std::to_string(O.anchorTasks) + " anchor x ghost renders").c_str() : "");
  }
  std::vector<float> o(size_t(S.W) * S.H * 3, 0.0f);
  for (auto* l : {&O.ghosts, &O.rings, &O.spikes, &O.dots, &O.veil}) for (size_t i = 0; i < l->size(); ++i) o[i] += (*l)[i];
  if (F.mode) for (size_t i = 0; i < o.size(); ++i) o[i] += img[i] * float(g("addsrc", 1));
  { const char* lp = std::getenv("GL_LAYERS"); const std::string lay = lp ? lp : ""; bodyFlare(o, lay); barrel(o, lay); walls(o, lay); scratches(o, lay); }
  std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<const char*>(o.data()), o.size() * 4);
  if (const char* lp = std::getenv("GL_LAYERS")) {
    const char* nm[5] = {"ghosts", "rings", "spikes", "dots", "veil"}; const std::vector<float>* l[5] = {&O.ghosts, &O.rings, &O.spikes, &O.dots, &O.veil};
    for (int i = 0; i < 5; ++i) if (!l[i]->empty()) std::ofstream(std::string(lp) + "_" + nm[i] + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(l[i]->data()), l[i]->size() * 4);
  }
}
