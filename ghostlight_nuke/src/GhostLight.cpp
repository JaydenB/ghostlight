// GhostLight for Nuke (C++ NDK plugin): lens ghosts traced from real lens prescriptions and the light's own scatter
// (iris arm spikes, pixel diffraction, veil), from one light or from every bright pixel of an alpha-masked source.
// The renderer is src/gl_frame.h (GPU: gl_cuda.cu on NVIDIA, gl_metal.mm on a Mac; CPU: gl_cpu.cpp); this file is the node.
//
// The flare is rendered once per frame, then served row by row. Nuke makes an Op per frame (and view); the renderer's caches
// (near field, starburst, kernels) and the last frames live on the node's first Op, so every frame shares them. Exposure and
// the gains are applied when rows are served: changing them renders nothing.
#include "DDImage/Iop.h"
#include "DDImage/Row.h"
#include "DDImage/Knobs.h"
#include "DDImage/Knob.h"
#include "DDImage/Format.h"

#include "gl_frame.h"
#include "bf_core.h"                   // BodyFlare's renderer: the light the lens lets into the camera body
#include "gl_loops.h"                  // metal loops: light off the lens's own barrel metal
#include "gl_walls.h"                  // the matte box flare: light off walls in front of the lens
#include "gl_scratches.h"              // the bokeh scratches: pinned out-of-focus discs with rainbows inside, off damage on the front glass
#include "gl_marks.h"                  // the glass marks: streaks off hairline marks on the front glass

#include <mutex>
#include <array>
#include <thread>
#include <cmath>
#include <sstream>
#include <future>

using namespace DD::Image;

static const char* const CLASS = "GhostLight";
static const char* const HELP =
    "GhostLight: lens ghosts traced from real lens prescriptions (GhostLight .lens data) and the light's own scatter "
    "(aperture spikes, pixel diffraction, veil), added to the plate.\n\n"
    "Source 'xy position': put 'light position' on the light (link it to a track).\n"
    "Source 'per pixel': every bright pixel of the source flares, masked by a channel (alpha by default). The source is "
    "the second input, or the plate when nothing is connected there.\n\n"
    "Every flare type has its own on / off, solo and gain, on the GhostLight tab or the Scratches tab (while any solo is on, only the soloed ones "
    "show); each has its details on its own tab, and the list follows the tabs' order. Besides the lens's ghosts, the iris's own metal "
    "(aperture reflection) and the light's own scatter (veil, starburst, pixel diffraction), "
    "xy position only: marks and scratches on the glass (Scratches tab: rainbow streaks off hairline marks on the front or the back glass, out-of-focus discs with rainbows off scratches on the front one); the edge flare (Edge flare tab: the light the lens lets into the camera body, off the body's walls -- the flare a "
    "light just outside the frame throws in at the frame's edge); three of the lens's own barrel (Barrel tab): barrel loops (rainbow "
    "loops with the light on their edge), the Lip Ring (a rainbow ring centred on the lens, off a lip in front of an element) and the "
    "Soviet ring (a large rainbow ring centred on the light, off the ground bevel at the front glass's edge), the loops and the ring each "
    "with its own soft white; and the matte box flare (Matte box tab: bands along the frame's edges off a matte box's walls, barn doors or flags).";

static const char* const kSource[] = {"xy position", "per pixel (alpha)", nullptr};
static const char* const kOutput[] = {"plate + flare", "flare only", "sources", nullptr};
static const char* const kWave[] = {"3", "4", "5", "6", "8", "10", "12", "16", "20", "24", "32", nullptr};
static const int kWaveN[] = {3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32};
static const char* const kSpace[] = {"ACEScg", "Rec.709 linear", nullptr};
#ifdef __APPLE__
static const char* const kDevice[] = {"GPU (Metal)", "CPU", nullptr};
#else
static const char* const kDevice[] = {"GPU (CUDA)", "CPU", nullptr};       // the default: NVIDIA on Linux / Windows
#endif
static const char* const kPreview[] = {"off", "fast (half size)", "fastest (quarter size)", nullptr};
static const char* const kReflector[] = {"plain glass", "IR-cut filter (red)", nullptr};
static const char* const kAperture[] = {"custom", "clean", "used lens", "dusty", "cleaning marks", "greasy smear", "hairs", "worn iris", "rounded blades",
                                        "ground asphere (onion rings)", nullptr};
static const char* const kHood[] = {"none", "round hood", "matte box", nullptr};      // as BodyFlare's
static const char* const kPerPixel[] = {"grouped lights", "anchor grid", nullptr};
static const char* const kBodyFinish[] = {"satin black", "matte black paint", "flocked", nullptr};
static const char* const kBodyIR[] = {"dichroic (cyan at an angle)", "absorbing + dichroic (muted)", "none", nullptr};
static const char* const kRingMetal[] = {"black paint", "blackened steel", "worn blades", "blued steel", "bare steel", nullptr};   // glc::kRingFinishes
static const char* const kLayer[] = {"ghosts", "spikes", "diffraction", "veil", "source", "edge_flare", "aperture_rings", "soviet_ring", "soviet_soft",
                                     "barrel_loops", "loops_soft", "lip_ring", "matte_box", "glass_marks", "bokeh_scratches", "rear_marks"};
static const int kLayers = 16;           // (from body on: only while those are on)
// The flare's elements. Each has a checkbox (on / off) and a solo; while any solo is on only the soloed ones are shown.
// An element renders while its checkbox or its solo is on, so soloing one that is on renders nothing new.
enum Element { eGhosts, eStarburst, eDots, eVeil, eRings, eBody, eBevel, eBevelSoft, eLoops, eLoopsSoft, eLip, eBox, eMarks, eScratches, eMarksRear, kElements };
static const char* const kElementName[kElements] = {"ghosts", "starburst", "pixel diffraction", "veil", "aperture reflection", "edge flare",
                                                    "Soviet ring", "Soviet ring soft white", "barrel loops", "barrel loops soft white", "Lip Ring",
                                                    "matte box / barn door flare", "front glass marks", "front glass scratches", "rear glass marks"};
static const char* const kElementOn[kElements] = {"ghosts_on", "spikes", "dots", "veil", "aperture_rings", "body_flare", "bevel_ring", "bevel_soft",
                                                  "metal_loops", "loops_soft", "lip_ring", "box_flare", "glass_marks", "bokeh_scratches", "rear_marks"};
// the order the panel lists them in: the GhostLight tab's (Source scatter, Edge flare, Barrel, Matte box), then the Scratches tab's
static const Element kPanelOrder[kElements] = {eGhosts, eVeil, eStarburst, eRings, eDots, eBody, eLoops, eLoopsSoft, eLip, eBevel, eBevelSoft, eBox,
                                               eMarks, eMarksRear, eScratches};
static const char* const kElementSolo[kElements] = {"ghosts_solo", "spikes_solo", "dots_solo", "veil_solo", "rings_solo", "body_solo", "bevel_solo",
                                                    "bevel_soft_solo", "loops_solo", "loops_soft_solo", "lip_solo", "box_solo", "marks_solo", "bokeh_solo", "rear_marks_solo"};
// each element's own knobs: greyed while it is off (and not soloed)
static const char* const kKnobsGhosts[] = {"ghost_gain", "ghosts", nullptr};
static const char* const kKnobsStarburst[] = {"spike_gain", "spike_size", "sb_dust", "sb_scratches", "sb_smear",
                                              "sb_hairs", "sb_strokes", "sb_crack", "sb_seed", "sb_rotate", nullptr};
static const char* const kKnobsDots[] = {"dot_gain", "pitch", "pitch_y", "microlens", "fill", "r_photodiode", "r_metal", "max_order", "reflector",
                                         "reflector_mm", "oval", nullptr};
static const char* const kKnobsVeil[] = {"veil_gain", "veil_spread", "veil_falloff", nullptr};
static const char* const kKnobsRings[] = {"ring_gain", "ring_metal", "ring_wear", "ring_seed", nullptr};
static const char* const kKnobsBody[] = {"body_gain", "sensor_height", "finish", "texture", "roughness", "cool_warm", "tool_marks",
                                         "mark_pitch", "mark_angle", "mark_irregularity", "shutter_frame", "mount_to_sensor", "throat_width",
                                         "body_rays", "body_denoise", nullptr};
static const char* const kKnobsBevel[] = {"bevel_gain", nullptr};
static const char* const kKnobsBevelSoft[] = {"bevel_soft_gain", "bevel_soft_marks", nullptr};
static const char* const kKnobsLoops[] = {"loops_gain", nullptr};
static const char* const kKnobsLoopsSoft[] = {"loops_soft_gain", "loops_soft_marks", nullptr};
static const char* const kKnobsLip[] = {"lip_gain", "lip_size", nullptr};
static const char* const kKnobsBox[] = {"box_gain", "box_preset", "box_kind", "box_reach", "box_depth", "box_open", "box_flags", "box_finish", "box_streaks", "box_marks", "box_seed",
                                        "box_rays", "box_denoise", nullptr};
static const char* const kKnobsMarks[] = {"marks_gain", "marks_count", "marks_length", "marks_width", "marks_curve", "marks_wipe", "marks_rotate",
                                          "marks_seed", nullptr};
static const char* const kKnobsScratches[] = {"bokeh_gain", "bokeh_amount", "bokeh_cluster", "bokeh_size", "bokeh_irregular", "bokeh_depth", "bokeh_seed", nullptr};
static const char* const kKnobsMarksRear[] = {"rear_marks_gain", "rear_marks_count", "rear_marks_width", "rear_marks_curve", "rear_marks_wipe", "rear_marks_rotate",
                                              "rear_marks_seed", nullptr};
static const char* const* const kElementKnobs[kElements] = {kKnobsGhosts, kKnobsStarburst, kKnobsDots, kKnobsVeil, kKnobsRings, kKnobsBody,
                                                            kKnobsBevel, kKnobsBevelSoft, kKnobsLoops, kKnobsLoopsSoft, kKnobsLip,
                                                            kKnobsBox, kKnobsMarks, kKnobsScratches, kKnobsMarksRear};
// knobs two elements share: live while either is (the bevel's two renders; the loops' two; all of the barrel's)
static const char* const kSharedBevel[] = {"bevel_marks", "bevel_angle", nullptr};
static const char* const kSharedLoops[] = {"loops_metal", "loops_satin", "loops_marks", "loops_streaks", "loops_seed", nullptr};
static const char* const kSharedBarrel[] = {"barrel_rays", "barrel_denoise", nullptr};
static const char* const kSoloTip = "Show only this element (and any other soloed). It shows even with its checkbox off. Soloing an element "
                                    "that is on renders nothing new: only what is added up changes. Clear every solo to see the rest again; "
                                    "the top of the GhostLight tab says while one is on.";
static const char* const kBevelMarks[] = {"ground (smooth ring)", "scratches across the bevel", nullptr};
static const char* const kLoopMetal[] = {"front bezel", "bores between the elements", "both", nullptr};
static const int kPairs = 96;            // the Pairs tab: the first 96 of a lens's ghost paths (any further are always on)
static const char* const kLoadPy =
    "import nuke\n"
    "try:\n"
    "    import ghostlight_cpp\n"
    "except ImportError:\n"
    "    nuke.message('The ghostlight_cpp Python helper is not installed next to the plugin (run install.sh).')\n"
    "else:\n"
    "    ghostlight_cpp.load(nuke.thisNode())\n";
static const char* const kPairsOnPy = "n = nuke.thisNode()\nfor i in range(96):\n    n['pair_%d' % i].setValue(True)\n";
static const char* const kPairsOffPy = "n = nuke.thisNode()\nfor i in range(96):\n    n['pair_%d' % i].setValue(False)\n";

class GhostLight : public Iop {
  // ---- knobs
  int _lens = 0;
  int _coatPreset = 0, _coatSeed = 0;     // coatings (gl_coating.h)
  const char* _file = nullptr;
  const char* _data = nullptr;          // custom lens data (written by the Load button)
  int _source = 0;
  bool _motionBlur = false;
  double _light[2] = {1382.0, 734.0};
  float _exposure = 0.0f;
  float _tint[3] = {1.0f, 1.0f, 1.0f};
  float _lightSize = 0.0f;
  Channel _mask = Chan_Alpha;
  float _threshold = 1.0f;
  int _maxSources = 256;
  bool _reference = false;
  int _perPixel = 1;                    // anchor grid
  int _anchors = 16;
  float _fstop = 2.0f;
  float _focus = 0.0f;                  // metres, 0 = infinity
  int _blades = 6;
  float _rot = 0.0f;
  bool _clear = true;
  int _hood = 0;                        // in front of the lens: none, round hood, matte box (BodyFlare's knobs)
  float _hoodDepth = 100.0f, _hoodClear = 0.0f;
  float _backW = 36.0f;
  bool _ghostsOn = true;
  bool _solo[kElements] = {};          // the elements' solos (kElementSolo)
  float _ghostGain = 1.0f;
  int _output = 0;
  bool _layers = false;
  // scatter
  glc::ScatterSettings _sc;
  // aperture
  int _apPreset = 0;
  float _curve = 0.0f, _wear = 0.0f;
  int _bladeSeed = 0;
  glc::ApertureSettings _ap;
  // the iris's own metal, reflecting into the ghosts (gl_rings.h)
  glc::RingSettings _ring;
  // starburst: its own marks on the glass (the obstacles), apart from the Aperture tab's
  glc::StarSettings _st;
  int _stSeed = 0;
  // body flare (bf_core.h, BodyFlare's renderer): its own cache, rendered on the CPU while the GPU renders the ghosts
  bool _body = false;
  float _bodyGain = 1.0f, _sensorH = 24.0f;
  int _finish = bf::kSatin; float _texture = 3.0f; int _texSeed = 0; float _roughness = 0.25f;
  float _marks = 0.0f, _markPitch = 10.0f, _markAngle = 0.0f, _markIrregular = 0.0f, _cast = 0.0f;
  int _ir = bf::kDichroic; bool _shutter = true; float _mount = 18.0f, _throatW = 41.0f, _throatH = 30.0f;
  int _bodyRays = 1536, _bodyBounces = 6; float _bodySmooth = 4.0f;
  Hash _bodyHash;
  // the lens barrel (gl_loops.h): the Soviet ring (the front glass's bevel), the metal's loops, and the soft white both scatter; on the CPU too,
  // with a cache of their own
  bool _bevel = false; float _bevelGain = 1.0f; int _bevelMarks = gll::kGround; float _bevelDeg = 44.0f;
  bool _loops = false; float _loopGain = 1.0f; int _loopMetal = gll::kBezel;
  float _loopSatin = 0.4f, _loopMarks = 1.8f, _loopStreaks = 1.5f; int _loopSeed = 0;
  bool _bevelSoft = false, _loopsSoft = false; float _bevelSoftGain = 1.0f, _loopsSoftGain = 1.0f;   // the soft white of each
  float _bevelSoftMarks = 0.0f, _loopsSoftMarks = 0.0f;   // ... dissolved from smooth (0, as released) to tool marks (1: glints, gl_loops.h 2026-12-17)
  bool _lip = false; float _lipGain = 1.0f, _lipSize = 0.83f;   // the Lip Ring (the same tracer)
  float _barrelRays = 2.0f, _barrelSmooth = 1.3f;
  Hash _loopHash, _bevelHash, _lipHash;
  // the matte box flare (gl_walls.h): walls in front of the lens, from a preset (glw::kPresets; 0 custom); on the CPU, its own cache
  bool _box = false; float _boxGain = 1.0f; int _boxPreset = 2;
  int _boxKind = glw::kMatteBox; float _boxReach = 0.3f, _boxDepth = 150.0f, _boxFlags = 100.0f, _boxOpen = 8.0f; int _boxFinish = glw::kFlocked;
  float _boxStreaks = 0.0f, _boxMarks = 0.0f; int _boxSeed = 0;   // the walls' soft light: ruled with rainbows, gathered into dots (0, 0: smooth, as released; 2026-12-30)
  float _boxRays = 16.0f, _boxSmooth = 2.5f;
  Hash _boxHash;
  // the glass marks (gl_marks.h): their own lens, as the starburst; worked out on the CPU in a fraction of a second, its own cache
  // on the front glass [0] and on the back of the last [1]: hairline marks (gl_marks.h); on the front, scratches (gl_scratches.h)
  struct GlassMarks { bool on = false; float gain = 1.0f; int count = 1500; float length = 7.5f, width = 2.0f, curve = 1.0f, wipe = 0.5f, rot = 0.0f; int seed = 0; Hash hash; } _gm[2];
  struct GlassScratches { bool on = false; float gain = 1.0f, amount = 60.0f, cluster = 0.5f, size = 1.0f, irregular = 0.5f, depth = 0.5f; int seed = 0; Hash hash; } _bs;
  // the barrel's three renders: 0 the bevel's (Soviet ring), 1 the metal's (loops), 2 the lip's
  Hash& barrelHash(int i) { return i == 0 ? _bevelHash : i == 1 ? _loopHash : _lipHash; }
  const Hash& barrelHash(int i) const { return i == 0 ? _bevelHash : i == 1 ? _loopHash : _lipHash; }
  // pairs
  bool _pair[kPairs];
  // quality
  int _device = 0;
  int _preview = 0;
  int _ghosts = 48;
  int _rays = 160;
  int _wave = 7;                        // 16 wavelengths
  int _space = 0;
  // ---- state
  struct LoopImages { std::vector<float> loops, glow, marks; };   // marks: tool marks less the smooth soft white (empty: not traced)
  struct Shared {                       // one per node, on its first Op
    std::mutex render;                  // one render at a time
    glc::FlareFrame frame;              // and its caches
    std::mutex lock;                    // guards `done`
    std::vector<std::pair<Hash, std::shared_ptr<const glc::FrameLayers>>> done;   // the latest frames, newest first
    std::mutex bodyRender;              // the body flare: rendered apart (its own knobs), alongside the ghosts
    std::vector<std::pair<Hash, std::shared_ptr<const std::vector<float>>>> bodyDone;   // (guarded by `lock`)
    std::mutex loopRender;              // the metal loops: the same way; two images, the loops and the soft glow
    std::vector<std::pair<Hash, std::shared_ptr<const LoopImages>>> loopDone;
    std::mutex boxRender;               // the matte box flare: the same way
    std::vector<std::pair<Hash, std::shared_ptr<const std::vector<float>>>> boxDone;
    std::mutex marksRender;             // the glass marks: the same way
    std::mutex scratchesRender;         // the bokeh scratches: the same way
    std::vector<std::pair<Hash, std::shared_ptr<const std::vector<float>>>> scratchesDone;
    std::vector<std::pair<Hash, std::shared_ptr<const std::vector<float>>>> marksDone;
  };
  std::shared_ptr<Shared> _own = std::make_shared<Shared>();
  Shared& shared() const { const GhostLight* f = static_cast<const GhostLight*>(firstOp()); return f ? *f->_own : *_own; }
  Hash _wantHash;
  std::vector<std::array<double, 2>> _mbPath;   // motion blur: the light's positions over the shutter (empty: one render)
  std::vector<std::array<double, 3>> _mbStep;   // ... and at each, the local direction (unit x, y) and the step (px) it covers
  std::vector<std::vector<std::array<double, 2>>> _mbSub;   // ... and the light along its slice, at most 0.5 px apart
#ifdef GL_TEST
  double _mbTest[2] = {0, 0};                   // tests: the light's travel over the shutter (no knobs, no animation)
  double _mbRot = 0;                            // ... and a turn about the frame centre (degrees over the shutter)
#endif
  Channel _layerCh[kLayers][3];
  glc::LensData _lensData;
  std::string _lensError, _renderError;

  bool currentLens(glc::LensData& L, std::string& err) const {
    if (_lens < glc::kPresetCount) return glc::parseLens(glc::kPresetData[_lens], L, err);
    if (!_data || !*_data) { err = "No custom lens loaded yet: pick a .lens file and press Load."; return false; }
    return glc::parseLens(_data, L, err);
  }
  Iop& sourceInput() { return node_inputs() > 1 && input(1) ? *input(1) : input0(); }

 public:
  explicit GhostLight(Node* n) : Iop(n) {
    std::fill(_pair, _pair + kPairs, true); _gm[1].count = 100;      // (the back glass is smaller)
    for (int i = 0; i < kLayers; ++i) {
      static const char* const c[] = {".red", ".green", ".blue"};
      for (int k = 0; k < 3; ++k) _layerCh[i][k] = getChannel((std::string(kLayer[i]) + c[k]).c_str());
    }
  }
  const char* Class() const override { return CLASS; }
  const char* node_help() const override { return HELP; }
  int minimum_inputs() const override { return 1; }
  int maximum_inputs() const override { return 2; }
  const char* input_label(int i, char*) const override { return i ? "source" : "plate"; }
  // a disconnected source arrow is null (Nuke would hand an Iop a black image), so the source falls back to the plate
  Op* default_input(int i) const override { return i == 0 ? Iop::default_input(i) : nullptr; }

  void knobs(Knob_Callback f) override {
    Tab_knob(f, "GhostLight");
    Enumeration_knob(f, &_lens, glc::kLensMenu, "lens");
    Tooltip(f, "The lens whose ghosts are traced; names give the patent each design was read from. "
               "The Mir-1B and the Super-Takumar are fitted versions of their patents; the projector anamorphics are "
               "original designs (a projection anamorphoser's patent glass in front of a taking lens).");
    File_knob(f, &_file, "lens_file", "lens file");
    Tooltip(f, "A GhostLight .lens file (JSON). Press Load to read it into the node.");
    PyScript_knob(f, kLoadPy, "load", "Load");
    Tooltip(f, "Read the file, rank its ghost paths by brightness and store the result in this node "
               "(the script no longer needs the file). Selects 'Custom lens file'.");
    Multiline_String_knob(f, &_data, "lens_data", "lens data", 3);
    SetFlags(f, Knob::INVISIBLE);
    Named_Text_knob(f, "info", "");
    Enumeration_knob(f, &_coatPreset, glc::kCoatPresets, "coating", "coatings");
    Tooltip(f, "The coatings on the lens's air-glass surfaces: real thin-film stacks, their colour through every ghost.\n"
               "as in the lens data: what the lens file says (the built-in patent lenses are uncoated).\n"
               "uncoated: bare glass, bright grey ghosts with rainbow edges.\n"
               "Canon FD: Canon's coatings: gold and "
               "yellow ghosts, a little violet.\n"
               "Helios: two makes of the Helios 44. Seed 0 and the even seeds: lavender and purple ghosts, "
               "pink-magenta, orange-red rims on the rings (seed 0 adds a little neutral). Seeds 1, 5, 7, 9: the blue make, periwinkle rims. "
               "Seeds 2-4: a mix of the two.\n"
               "Vivitar: amber-brown ghosts, small violet and pink ones.\n"
               "Warm Vintage, Cool Vintage: single and early two- and three-layer coats, some surfaces bare (brighter ghosts). "
               "Warm: amber, honey, rose gold, copper, straw, cherry, blush... Cool: steel blue, periwinkle, violet, azure, ice, cobalt...\n"
               "Warm Modern, Cool Modern: multicoats, dim saturated ghosts. Warm: gold, amber, copper red, rose, saffron, ruby... "
               "Cool: azure, teal, violet, cobalt, cyan, emerald teal, arctic...\n"
               "Each generic's seeds are different makes: seed changes the colour itself, not just the arrangement.");
    Int_knob(f, &_coatSeed, "coating_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another lens of the same make (which surface gets which coat, and its exact thickness). 0 is the preset's "
               "own: its balanced mix. Helios: some seeds are its second make, or a mix (see coatings). "
               "Warm/Cool Vintage/Modern: every seed is a different make, a different colour.");

    Divider(f, "Source");
    Enumeration_knob(f, &_source, kSource, "source_mode", "source");
    Tooltip(f, "xy position: one light, at the light position below.\n"
               "per pixel: every pixel of the source brighter than the threshold flares, weighted by the mask channel. "
               "The source is the second input, or the plate.");
    Bool_knob(f, &_motionBlur, "motion_blur", "motion blur");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "xy position: the flare follows the light across the shutter, so a moving light streaks its ghosts, "
               "starburst and veil. The shutter is half a frame centred on the frame (a track sits in the middle of the streak "
               "it was measured on). The light position is read at every sample, so link it to a track or animate it. "
               "Samples follow how far the light travels; a still light costs nothing.");
    XY_knob(f, _light, "light", "light position");
    Tooltip(f, "Where the light is, in pixels. Link it to a track. It may sit outside the frame.");
    Float_knob(f, &_lightSize, "light_size", "light size");
    SetRange(f, 0, 5);
    Tooltip(f, "The light's angular diameter in degrees. 0 = a point (sharp). The sun is 0.53. It softens the ghosts as "
               "each ghost sees the light, and widens the spikes and dots.");
    Input_Channel_knob(f, &_mask, 1, 0, "mask_channel", "mask channel");
    Tooltip(f, "Per pixel: the source's RGB is multiplied by this channel. Roto or key what should flare into alpha. "
               "'none' uses the RGB as it is.");
    Float_knob(f, &_threshold, "threshold");
    SetRange(f, 0, 20);
    Tooltip(f, "Per pixel: pixels whose brightest channel (after the mask) is at or below this don't flare. Pixels above it "
               "flare with their whole value.");
    Int_knob(f, &_maxSources, "max_sources", "max sources");
    SetRange(f, 1, 1024);
    Tooltip(f, "Per pixel: how many lights the bright pixels are grouped into for the ghosts (all of their energy is kept; "
               "large bright areas get more). Too few and a long bright line's ghosts break into beads. Time grows with it. "
               "The spikes, dots and veil are exact per pixel and don't use this.");
    Enumeration_knob(f, &_perPixel, kPerPixel, "per_pixel", "ghosts by");
    Tooltip(f, "Per pixel.\ngrouped lights: the bright pixels grouped into at most 'max sources' lights.\nanchor grid: each ghost rendered exactly at a "
               "grid of anchors across the frame and spread over the image with FFTs (positions and brightness traced on a finer grid); "
               "the brightest pixels, half the light, are rendered as lights. Its time doesn't grow with the number of bright pixels.");
    Int_knob(f, &_anchors, "anchors", "anchors across");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 4, 48);
    Tooltip(f, "More = closer to exact, slower (about twice the time for each doubling; the error halves). A final-render setting: "
               "about a minute a frame at 640 x 480 with 16 (M1 Pro). Quality > preview shows grouped lights instead while you work.");
    Bool_knob(f, &_reference, "reference", "every pixel (reference)");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Per pixel: each source pixel is its own light, not grouped, with full rays and resolution and no preview. The slow, exact "
               "answer (minutes to hours a frame) to measure faster settings against.");
    Float_knob(f, &_exposure, "exposure", "exposure");
    SetRange(f, -8, 8);
    Tooltip(f, "Stops. xy position: 0 = a light whose direct image would sum to 1e5 on the lens axis; off axis the lens vignettes "
               "it, and the ghosts follow the lens's own transmission (a pan in from off frame is smooth). per pixel: 0 = the pixels' "
               "own values; raise it for clipped plates.");
    Color_knob(f, _tint, "tint", "colour");
    Tooltip(f, "The light's colour. Every flare type takes it (white: the light as traced, its colour from the lens alone).");

    Divider(f, "Flare types");
    Named_Text_knob(f, "types_note", "", "Tick what to add. gain: its brightness (1 = as traced; renders nothing new).<br>solo: only the soloed ones show. Details: each type's own tab.");
    Bool_knob(f, &_ghostsOn, "ghosts_on", "ghosts");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Ghosts: coloured copies of the iris strung along the line from the light through the frame's centre. "
               "How: the light bouncing twice between the lens's glass surfaces, traced through the chosen lens. Which bounces: the Pairs tab; "
               "how many: Quality > ghost paths.");
    Bool_knob(f, &_solo[eGhosts], "ghosts_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_ghostGain, "ghost_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the ghosts (1 = as traced). It renders nothing new.");
    Bool_knob(f, &_sc.veil, "veil");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Veil: a soft glow round the light that lifts the blacks near it. Details: the Source scatter tab.");
    Bool_knob(f, &_solo[eVeil], "veil_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_sc.veilGain, "veil_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 0.2);
    Tooltip(f, "The share of the light spread into the glow.");
    Bool_knob(f, &_sc.spikes, "spikes", "starburst");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Starburst: the light's star and glow. Wide open a round glow; stopping down brings in rays from the iris blades (even blades: "
               "as many rays, odd: twice as many). "
               "How: the far field |FFT|^2 of an ideal lens's pupil, summed over wavelength. It is its own lens, the same whatever lens is chosen, "
               "so a tuned starburst survives a lens change. One pattern for the whole frame. Details: the Source scatter tab.");
    Bool_knob(f, &_solo[eStarburst], "spikes_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_sc.spikeGain, "spike_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 10);
    Tooltip(f, "Brightness of the starburst. 1 = physical: the pattern holds the light the lens focuses (its core is the light's own glow).");
    Bool_knob(f, &_ring.on, "aperture_rings", "aperture reflection");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Aperture reflection: the iris blades themselves in the flare, blurred or nearly sharp, their scratches running through the ghosts, "
               "as in many vintage lenses. Nothing shows wide open; the first stops down give thin rainbow-edged slivers, f/5.6 and up the most metal. "
               "How: light that hits the iris's metal and comes back off the glass. The blades follow the f-stop, blades, rotation and curvature. "
               "For the xy position source and for grouped lights (not the anchor grid). Details: the Aperture tab.");
    Bool_knob(f, &_solo[eRings], "rings_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_ring.gain, "ring_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the aperture reflection. 1 = the metal's own brightness next to the ghosts.");
    Bool_knob(f, &_sc.dots, "dots", "pixel diffraction");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Pixel diffraction (grid flare): a grid of small coloured dots round the light. "
               "How: the sensor is a reflective diffraction grating; its orders go back up to a reflector (the lens's last surface, or the "
               "IR-cut filter) and land as a grid of images of the aperture. Details: the Source scatter tab.");
    Bool_knob(f, &_solo[eDots], "dots_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_sc.dotGain, "dot_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 10);
    Tooltip(f, "Brightness of the grid. 1 = physical.");
    Bool_knob(f, &_body, "body_flare", "edge flare");          // (knob names as before: saved scripts keep their settings)
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Edge flare: a glow that pushes in from the frame's edge as a light comes close to it from outside, with a sheen, cyan at its outer "
               "parts, and a second, separate one as the light reaches the edge. "
               "How: the light the lens lets into the camera body, off the body's black inner walls at grazing angles onto the sensor. Traced "
               "through this lens, from the same light, iris, coatings and hood, in the same units as the ghosts. xy position source only; on the CPU, "
               "alongside the ghosts (about half a second an HD frame on an M1 Pro). Details: the Edge flare tab. The body's sizes and finishes are "
               "estimates for a full-frame mirrorless body with a lens adapter.");
    Bool_knob(f, &_solo[eBody], "body_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_bodyGain, "body_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the edge flare (1 = as traced).");
    Bool_knob(f, &_loops, "metal_loops", "barrel loops");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Barrel loops: loops of light, often rainbow, with the light on their edge. "
               "How: light that misses the glass and meets the lens barrel's black metal, which still reflects at a grazing angle; a round wall "
               "throws what it reflects into loops, and its lathe marks split them into rainbows. Traced through this lens, from the same light, "
               "iris, focus, coatings and hood, in the same units as the ghosts. xy position source only; on the CPU, one to two seconds an HD frame on "
               "an M1 Pro. Details: the Barrel tab. The metal's shape and finish are estimates: a lens's patent gives only its glass.");
    Bool_knob(f, &_solo[eLoops], "loops_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_loopGain, "loops_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the barrel loops (1 = as traced).");
    Bool_knob(f, &_loopsSoft, "loops_soft", "barrel loops soft white");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "A wide, soft white glow: the light the rough metal scatters instead of mirroring (more of it as the Barrel tab's 'satin' goes up). "
               "The same render as the loops: with the loops on, switching it renders nothing new. The Barrel tab's 'soft white tool marks' dissolves it into tiny rainbows.");
    Bool_knob(f, &_solo[eLoopsSoft], "loops_soft_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_loopsSoftGain, "loops_soft_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the barrel loops' soft white (1 = as traced).");
    Bool_knob(f, &_lip, "lip_ring", "Lip Ring");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Lip Ring: a rainbow ring centred on the lens, not on the light, with a dark disc inside it. The disc grows as the iris closes "
               "(it takes the iris's shape) and its edge is pulled toward the light. "
               "How: a turned metal lip just in front of one element cuts into the beam, and each part of the frame sees the lit lip only through "
               "the part of the lens it cuts off; the lip's lathe marks split it into radial rainbow fibres. Traced through this lens, from the "
               "same light, iris, focus, coatings and hood, in the same units as the ghosts. xy position source only; on the CPU, a few seconds an HD "
               "frame on an M1 Pro. Details: the Barrel tab. The lip's place is an estimate "
               "(it sits after the widest air gap in front of the iris).");
    Bool_knob(f, &_solo[eLip], "lip_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_lipGain, "lip_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the Lip Ring (1 = as traced).");
    Bool_knob(f, &_bevel, "bevel_ring", "Soviet ring");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Soviet ring: a large ring centred on the light, red inside and blue outside: the big ring of a Helios. It needs the light in or near the frame. "
               "How: the front glass's edge is ground to a narrow bevel, a ring-shaped prism that bends the light entering there by nearly one angle "
               "all round. The retaining ring covers all but a hair of the bevel, so a degree off axis the ring is a sharp half, a C "
               "facing the frame's centre that swings round the light as it passes the centre. Traced through this lens, from the same light, iris, focus, coatings and hood, in the same units as the ghosts. Single "
               "light only; on the CPU, under a second an HD frame on an M1 Pro. Details: the Barrel tab. The bevel is fitted on a Helios "
               "(44 degrees, 0.6 mm wide): an estimate for other lenses.");
    Bool_knob(f, &_solo[eBevel], "bevel_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_bevelGain, "bevel_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the Soviet ring (1 = as traced).");
    Bool_knob(f, &_bevelSoft, "bevel_soft", "Soviet ring soft white");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "A wide, soft white glow round the light with a dark hole near it: the light the ground bevel scatters instead of bending. "
               "The same render as the Soviet ring: with the ring on, switching it renders nothing new. The Barrel tab's 'soft white tool marks' dissolves it into tiny rainbows.");
    Bool_knob(f, &_solo[eBevelSoft], "bevel_soft_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_bevelSoftGain, "bevel_soft_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the Soviet ring's soft white (1 = as traced).");
    Bool_knob(f, &_box, "box_flare", "matte box / barn doors");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Matte box and barn door flare. A matte box: soft bands of light, sometimes rainbow, along the frame's edges, "
               "sliding with the light. Barn doors swung in: bright out-of-focus bars at the left and right edges (flags: top and bottom). "
               "Pick one in 'preset' below, or on the Matte box tab. "
               "How: the light catching the inside walls of the matte box, its barn doors or its flags, seen by the lens "
               "out of focus where the walls cut into the edge of the picture. Traced through this lens, from the same light, iris, "
               "focus and coatings, in the same units as the ghosts. xy position source only; on the CPU, about four seconds an HD frame on an "
               "M1 Pro (Quality tab). The walls are placed from the lens's "
               "own beams, so a preset fits any lens. " "Details: the Matte box tab. It doesn't cut the ghosts: for that, set 'hood' "
               "(below) to matte box.");
    Bool_knob(f, &_solo[eBox], "box_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_boxGain, "box_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 4);
    Tooltip(f, "Brightness of the matte box / barn door flare (1 = as traced).");
    Enumeration_knob(f, &_boxPreset, glw::presetMenu(), "box_preset", "preset");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Fill in a rig: generic matte boxes and barn doors for wide, normal and long lenses (24 - 150 mm), top and bottom flags, "
               "and matte boxes with machined, lathe-cut or gloss walls. Not tied to the lens "
               "above (the walls are placed from whatever lens is loaded). Everything stays editable on the Matte box tab; editing it "
               "sets this to custom.");

    Named_Text_knob(f, "glass_note", "", "Glass marks and scratches: the Scratches tab.");
    Divider(f, "Camera and aperture");
    Float_knob(f, &_backW, "film_back", "film back width (mm)");
    SetRange(f, 8, 70);
    Tooltip(f, "Width of the sensor area the plate covers (36 = full frame). The height follows the format.");
    Enumeration_knob(f, &_ir, kBodyIR, "ir_cut", "IR-cut filter");
    Tooltip(f, "The filter on the sensor. Wall light reaches it at 20 - 40 degrees, where a dichroic's cut-off moves toward blue: "
               "the edge flare's outer parts lose red and turn cyan (the Leica M8 / M9 cyan corners). Most mirrorless bodies use an "
               "absorbing + dichroic filter, which mutes this. The camera's white balance keeps light at normal incidence neutral. For the edge flare, the barrel's flares and the matte box flare.");
    Float_knob(f, &_fstop, "fstop", "f-stop");
    SetRange(f, 0.9, 32);
    Tooltip(f, "Clamped to the lens's widest aperture.");
    Float_knob(f, &_focus, "focus_distance", "focus distance (m)");
    SetRange(f, 0, 30);
    Tooltip(f, "Where the lens is focused, metres. 0 = infinity; picking an anamorphic sets 3 m, other lenses infinity "
               "(a focus you set yourself is kept). The lights are far away (at infinity), so focusing closer "
               "puts them out of focus: the ghosts change, and an anamorphic streak thickens to the height of the light's own "
               "out-of-focus image (at f/1.8 on a 50 mm, about 8 px at 10 m and 26 px at 3 m on a 2K frame). "
               "An anamorphic focuses each way on its own (its two focal lengths), so its out-of-focus light takes the design's "
               "own shape -- desqueezed, an upright oval for a front anamorphic. The starburst keeps its own lens and is not changed.");
    Int_knob(f, &_blades, "blades");
    SetRange(f, 0, 16);
    Tooltip(f, "Iris blades, for the ghosts, the arm spikes and the discs of the glass scratches. 0 = round.");
    Float_knob(f, &_rot, "rotation");
    SetRange(f, 0, 360);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Iris rotation, degrees: 0 = a blade tip pointing right, as in GhostLight.");
    Bool_knob(f, &_clear, "clear_stop", "blades close into the round stop");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "On: wide open the opening is round (the lens's stop), and the blades' corners only show as you stop down, as in most "
               "lenses. Off: the blades' polygon at every f-stop, wide open too.");

    Divider(f, "In front of the lens");
    Enumeration_knob(f, &_hood, kHood, "hood");
    Tooltip(f, "A hood or matte box keeps light from outside the frame off the front element. Its opening just clears the frame "
               "(the frame's edge seen from the front element's rim, the lens's distortion included), so a light in the frame is "
               "never touched; a light outside it loses the part of its beam the hood shadows, and with it the ghosts that part made "
               "(the pixel diffraction and veil dim with it). The starburst has its own lens and is not clipped.\n"
               "round hood: cut for the frame's corners, so a light beside the frame (not past a corner) is barely touched.\n"
               "matte box: the frame's shape, flagged to its edges: it cuts the ghosts within a few degrees.\n"
               "It cuts the edge flare and the barrel's flares the same way: one hood for all.\n"
               "The same knobs as BodyFlare's: link hood, depth and clearance so both nodes see one hood.");
    Float_knob(f, &_hoodDepth, "hood_depth", "depth (mm)");
    SetRange(f, 10, 250);
    Tooltip(f, "From the front element to the hood's or matte box's opening. Deeper cuts the light off closer to the frame.");
    Float_knob(f, &_hoodClear, "hood_clearance", "clearance (deg)");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "How far outside the frame the opening (or the flags) sits, in degrees seen from the lens.");

    Divider(f, "Output");
    Enumeration_knob(f, &_output, kOutput, "output");
    Tooltip(f, "sources: what flares, after the mask and threshold (per pixel).");
    Bool_knob(f, &_layers, "layers", "separate layers");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Also write ghosts, spikes, diffraction, veil and source as layers (and edge_flare, aperture_rings, soviet_ring, soviet_soft, barrel_loops, loops_soft, lip_ring, matte_box and glass_marks, while those are on).");

    Tab_knob(f, "Aperture");
    Enumeration_knob(f, &_apPreset, kAperture, "aperture_preset", "set to");
    Tooltip(f, "Fill in the settings of an aperture. Everything stays editable.");
    Named_Text_knob(f, "aperture_note", "", "Shapes the ghosts (near field) and the arm spikes (the FFT of the pupil).");
    Divider(f, "Iris");
    Float_knob(f, &_curve, "blade_curve", "blade curvature");
    SetRange(f, 0, 1);
    Tooltip(f, "0 = straight blades, 1 = a circle. Curved blades open each arm into a fan and round the ghosts' edges.");
    Float_knob(f, &_wear, "blade_wear", "uneven blades");
    SetRange(f, 0, 1);
    Tooltip(f, "Each blade a little out of angle and place: uneven arms that split.");
    Int_knob(f, &_bladeSeed, "blade_wear_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Divider(f, "Aperture reflection (the iris's own metal)");
    Enumeration_knob(f, &_ring.finish, kRingMetal, "ring_metal", "metal");
    Tooltip(f, "black paint: dim and soft. blackened steel: dark satin. worn blades: the same rubbed down in places, the usual vintage "
               "look. blued steel: thin blue oxide. bare steel: bright, the sharpest reflections.");
    Float_knob(f, &_ring.wear, "ring_wear", "metal wear");
    SetRange(f, 0, 1.5);
    Tooltip(f, "The blades' surface: grain, brushing and scratches as a bump map. 0 = clean metal, 1 = a used lens.");
    Int_knob(f, &_ring.seed, "ring_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Divider(f, "Glass");
    Float_knob(f, &_ap.dust, "dust");
    SetRange(f, 0, 1);
    Tooltip(f, "Specks: dark spots with rings in the ghosts, a soft halo around the light.");
    Int_knob(f, &_ap.seedDust, "dust_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Float_knob(f, &_ap.scratches, "scratches");
    SetRange(f, 0, 1);
    Tooltip(f, "Cleaning marks: lines in the ghosts, streaks across them around the light.");
    Int_knob(f, &_ap.seedScratches, "scratches_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Float_knob(f, &_ap.smear, "smear");
    SetRange(f, 0, 1);
    Tooltip(f, "A wiped film of grease: streaky ghosts, a streak across the wipe around the light.");
    Int_knob(f, &_ap.seedSmear, "smear_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Float_knob(f, &_ap.hairs, "hairs");
    SetRange(f, 0, 1);
    Tooltip(f, "Hairs and fibres: thin dark curved lines across the ghosts.");
    Int_knob(f, &_ap.seedHairs, "hairs_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Float_knob(f, &_ap.onion, "onion", "onion rings");
    SetRange(f, 0, 20);
    Tooltip(f, "Ring marks from grinding or moulding an aspheric element, seen in the ghosts. 1 = 9 nm deep (a good asphere: "
               "barely visible); from about 5 a fine ripple shows through the ghosts; 20 = 180 nm, a rough moulded asphere, rings "
               "throughout. Spherical glass doesn't have them; the line below says whether this lens has aspheres.");
    Int_knob(f, &_ap.seedOnion, "onion_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of these.");
    Named_Text_knob(f, "asphere_info", "");
    Divider(f, "Diffraction in the ghosts");
    Float_knob(f, &_ap.ringing, "ringing");
    SetRange(f, 0, 40);
    Tooltip(f, "Fresnel ringing at the iris edge and around the marks. 1 = physical: every ghost's propagation distance is computed from the "
               "lens, not chosen. 0 = the geometric iris. Above 1 exaggerates the fringes (no longer physical): from about 10 they "
               "show as fine rings and a rainbow edge on the soft, defocused ghosts; the sharp ghosts barely ring at any setting.");

    Tab_knob(f, "Source scatter");
    Named_Text_knob(f, "scatter_note", "", "The light's own halo: at the light position, or at every source pixel in per-pixel mode.");
    Divider(f, "Veil");
    Float_knob(f, &_sc.veilSpread, "veil_spread", "spread");
    SetRange(f, 0.01, 1);
    Tooltip(f, "The veil's size: the radius of its bright core, as a share of the frame's half height.");
    Float_knob(f, &_sc.veilFalloff, "veil_falloff", "falloff");
    SetRange(f, 1, 3);
    Tooltip(f, "How fast the veil fades outside its core: 1 = a long, wide haze over the frame; 3 = a tight glow round the light.");
    Divider(f, "Starburst");
    Float_knob(f, &_sc.spikeScale, "spike_size", "size");
    SetRange(f, 0.25, 20);
    Tooltip(f, "1 = physical: the pattern's spread from the f-number. Larger spreads the diffraction wider -- the rays, their "
               "colours, the obstacles' streaks and halos -- as V-Ray's glare size does (its obstacle examples look like 10-20 "
               "at HD). The glow keeps its own few pixels.");
    Divider(f, "Starburst obstacles");
    Named_Text_knob(f, "sb_note", "", "On the glass in front of the stop: the starburst's own,<br>apart from the Aperture tab's marks (those are the ghosts').");
    Float_knob(f, &_st.marks.dust, "sb_dust", "dust");
    SetRange(f, 0, 1);
    Tooltip(f, "Specks, as an obstacle image's (up to an eighth of the glass at 1, denser than the Aperture tab's real-lens "
               "dust): a soft halo and coloured speckle around the light.");
    Float_knob(f, &_st.marks.scratches, "sb_scratches", "scratches");
    SetRange(f, 0, 1);
    Tooltip(f, "Fine cleaning marks: faint streaks across the light, at right angles to them.");
    Float_knob(f, &_st.marks.smear, "sb_smear", "smear");
    SetRange(f, 0, 1);
    Tooltip(f, "A wiped film of grease: a streak across the light, across the wipe.");
    Float_knob(f, &_st.marks.hairs, "sb_hairs", "hairs");
    SetRange(f, 0, 1);
    Tooltip(f, "Hairs and fibres: thin curved streaks through the light.");
    Float_knob(f, &_st.strokes, "sb_strokes", "strokes");
    SetRange(f, 0, 1);
    Tooltip(f, "Long straight strokes across the glass in three or four directions (as V-Ray's obstacle images): a thin "
                "streak through the light at right angles to each direction.");
    Float_knob(f, &_st.crack, "sb_crack", "crack");
    SetRange(f, 0, 1);
    Tooltip(f, "A crack in the glass: a break in a few long straight runs, slivers beside it and a finer branch. A few "
               "strong spikes across the break.");
    Int_knob(f, &_stSeed, "sb_seed", "seed");
    SetRange(f, 0, 10);
    Tooltip(f, "0 to 10: another set of these marks.");
    Float_knob(f, &_st.rotDeg, "sb_rotate", "rotate");
    SetRange(f, -180, 180);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Turns the marks on the glass (degrees), and their streaks with them. The blades stay where they are.");
    Divider(f, "Pixel diffraction (grid flare)");
    Float_knob(f, &_sc.pitchUm, "pitch", "pixel pitch (um)");
    SetRange(f, 1, 12);
    Tooltip(f, "The microlens / pixel pitch. Sony a9 III: 5.98. Finer = the grid further apart.");
    Float_knob(f, &_sc.pitchYUm, "pitch_y", "pitch y (um)");
    SetRange(f, 0, 12);
    Tooltip(f, "For pixels that aren't square. 0 = the same as x.");
    Float_knob(f, &_sc.depthWaves, "microlens", "microlens depth (waves)");
    SetRange(f, 0, 3);
    Tooltip(f, "The lenslets' peak-to-valley optical depth at 550 nm. It sets how fast the orders fade, not where they land.");
    Float_knob(f, &_sc.fill, "fill", "photodiode fill");
    SetRange(f, 0.05, 0.95);
    Tooltip(f, "The photodiode opening over the pitch.");
    Float_knob(f, &_sc.rPd, "r_photodiode", "photodiode reflectance");
    SetRange(f, 0, 1);
    Tooltip(f, "How much the photodiode itself reflects. Against the wiring's, it sets how much light stays in the grid's centre dot.");
    Float_knob(f, &_sc.rMetal, "r_metal", "wiring reflectance");
    SetRange(f, 0, 1);
    Tooltip(f, "The metal around the photodiode. It is what puts light in the off-axis orders.");
    Int_knob(f, &_sc.maxOrder, "max_order", "orders");
    SetRange(f, 1, 16);
    Tooltip(f, "How many dots out from the light the grid reaches, each way.");
    Enumeration_knob(f, &_sc.reflector, kReflector, "reflector");
    Tooltip(f, "plain glass: the lens's last surface, its Fresnel reflectance; a rainbow grid. IR-cut filter: a dichroic that returns only "
               "red: compact red dots.");
    Float_knob(f, &_sc.reflectorMm, "reflector_mm", "reflector distance (mm)");
    SetRange(f, 0, 40);
    Tooltip(f, "0 = the lens's back focal distance (its last surface). A cover glass or filter is a few mm.");
    Float_knob(f, &_sc.oval, "oval", "cat's eye toward the edge");
    SetRange(f, 0, 1);
    Tooltip(f, "Dots further from the frame centre are clipped into cat's eyes (the lens's rims).");

    Tab_knob(f, "Scratches");
    Named_Text_knob(f, "scratches_note", "", "Marks and scratches on the glass. Off by default; for the xy position source.");
    Divider(f, "Front glass marks");
    Bool_knob(f, &_gm[0].on, "glass_marks", "front glass marks");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Front glass marks: a burst of short rainbow streaks round the light. As the light moves, each streak slides through "
               "it and out the other side, like looking through a scratched window.\nHow: hairline marks on the front glass (cleaning "
               "marks, fine hairs, wipes) each spread the light at right angles to themselves, and the iris cuts each streak off "
               "inside a disc that stays put in the frame. Like the starburst it is its own lens (a wide angle), the same whatever "
               "lens is chosen.");
    Bool_knob(f, &_solo[eMarks], "marks_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_gm[0].gain, "marks_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 10);
    Tooltip(f, "Brightness. It renders nothing new.");
    Int_knob(f, &_gm[0].count, "marks_count", "marks");
    SetRange(f, 0, 5000);
    Tooltip(f, "How many marks are on the glass. More adds to the ones already there. About one in ten shows a streak at any one "
               "light position.");
    Float_knob(f, &_gm[0].length, "marks_length", "streak length (%)");
    SetRange(f, 2, 20);
    Tooltip(f, "The longest streak at f/2 or wider, as a share of the frame's width. Stopping down shortens them all.");
    Float_knob(f, &_gm[0].width, "marks_width", "mark width (um)");
    SetRange(f, 0.5, 6);
    Tooltip(f, "How wide the marks are, in thousandths of a millimetre. Fine marks throw their light far out over the frame, nearly "
               "white; wide ones keep it close to the light, in tighter rainbows.");
    Float_knob(f, &_gm[0].curve, "marks_curve", "bent marks");
    SetRange(f, 0, 3);
    Tooltip(f, "A straight mark throws one thin line, a bent one a fan. 0 = every mark straight, 1 = slightly bent, as hand wiping "
               "leaves them.");
    Float_knob(f, &_gm[0].wipe, "marks_wipe", "lined up");
    SetRange(f, 0, 1);
    Tooltip(f, "How much the marks follow the way the glass was wiped. 0 = every direction, an even burst. 1 = all one way: the "
               "streaks gather into a band across the light.");
    Float_knob(f, &_gm[0].rot, "marks_rotate", "rotate");
    SetRange(f, -180, 180);
    Tooltip(f, "Turns the glass, and its marks with it (degrees). The iris blades stay where they are.");
    Int_knob(f, &_gm[0].seed, "marks_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of marks.");
    Divider(f, "Rear glass marks");
    Bool_knob(f, &_gm[1].on, "rear_marks", "rear glass marks");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Rear glass marks: long, thin rainbow rays right through the light and across the frame. As the light moves, rays go "
               "out and others come on.\nHow: hairline marks on the back of the last glass each spread the light at right angles to "
               "themselves. Nothing sits behind them but the sensor, so no iris cuts the rays short. The light passes through only a "
               "small patch of that glass, so few marks are lit at a time; stopping down makes the patch smaller: fewer rays, not "
               "shorter ones. Like the starburst it is its own lens (a wide angle), the same whatever lens is chosen.");
    Bool_knob(f, &_solo[eMarksRear], "rear_marks_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_gm[1].gain, "rear_marks_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 10);
    Tooltip(f, "Brightness. It renders nothing new.");
    Int_knob(f, &_gm[1].count, "rear_marks_count", "marks");
    SetRange(f, 0, 500);
    Tooltip(f, "How many marks are on the back glass. More adds to the ones already there. The light's own patch of glass holds a "
               "good part of them wide open, a few stopped down.");
    Float_knob(f, &_gm[1].width, "rear_marks_width", "mark width (um)");
    SetRange(f, 0.5, 6);
    Tooltip(f, "How wide the marks are, in thousandths of a millimetre. Fine marks throw their light far out over the frame, nearly "
               "white; wide ones keep it close to the light, in tighter rainbows.");
    Float_knob(f, &_gm[1].curve, "rear_marks_curve", "bent marks");
    SetRange(f, 0, 3);
    Tooltip(f, "A straight mark throws one thin line, a bent one a fan. 0 = every mark straight, 1 = slightly bent, as hand wiping "
               "leaves them.");
    Float_knob(f, &_gm[1].wipe, "rear_marks_wipe", "lined up");
    SetRange(f, 0, 1);
    Tooltip(f, "How much the marks follow the way the glass was wiped. 0 = every direction, an even burst. 1 = all one way: the "
               "streaks gather into a band across the light.");
    Float_knob(f, &_gm[1].rot, "rear_marks_rotate", "rotate");
    SetRange(f, -180, 180);
    Tooltip(f, "Turns the glass, and its marks with it (degrees). The iris blades stay where they are.");
    Int_knob(f, &_gm[1].seed, "rear_marks_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "0 to 10: another set of marks.");
    Divider(f, "Front glass scratches (bokeh)");
    Bool_knob(f, &_bs.on, "bokeh_scratches", "front glass scratches");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Front glass scratches: small discs of out-of-focus light with rainbows inside (bokeh scratches). Each disc stays put "
               "in the frame and lights up as the light comes near it, its colours sliding through.\nHow: chips and scratches on the "
               "front glass. The lens is focused far past them, so each one shows as the shape of the iris (its blades, their "
               "rotation and curvature, once they close into the round stop); its cuts, a few hundredths of a millimetre apart, split "
               "the light into colours. Traced through the chosen lens: small discs on a lens with a large front glass (most "
               "anamorphics), large ones that run together on a short prime until it is stopped down.");
    Bool_knob(f, &_solo[eScratches], "bokeh_solo", "solo");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, kSoloTip);
    Float_knob(f, &_bs.gain, "bokeh_gain", "gain");
    ClearFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 10);
    Tooltip(f, "Brightness. It renders nothing new.");
    Float_knob(f, &_bs.amount, "bokeh_amount", "amount");
    SetRange(f, 0, 300);
    Tooltip(f, "How many scratches are on the whole glass. More adds to the ones already there.");
    Float_knob(f, &_bs.cluster, "bokeh_cluster", "cluster strength");
    SetRange(f, 0, 1);
    Tooltip(f, "0 = scattered evenly over the glass. 1 = all gathered in a few small patches, their discs overlapping.");
    Float_knob(f, &_bs.size, "bokeh_size", "scratch size");
    SetRange(f, 0.25, 4);
    Tooltip(f, "How large the scratches on the glass are: small ones hold a few broad colours, large ones many fine rainbow lines, and more light. "
               "The size of the discs in the picture comes from the lens and its f-stop.");
    Float_knob(f, &_bs.irregular, "bokeh_irregular", "irregularity");
    SetRange(f, 0, 1);
    Tooltip(f, "0 = scratches all alike, along one wipe. Turning it up varies their size, direction, depth and strength, bends them, "
               "lets their cuts cross, and adds long scratches that smear into odd shapes.");
    Float_knob(f, &_bs.depth, "bokeh_depth", "scratch depth");
    SetRange(f, 0, 1);
    Tooltip(f, "How deep the glass is cut. 0 = faint polishing marks, in broad soft colours. 1 = deep cuts: much brighter, with finer "
               "rainbows.");
    Int_knob(f, &_bs.seed, "bokeh_seed", "seed");
    SetRange(f, 0, 50);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Another set of scratches.");

    Tab_knob(f, "Edge flare");
    Named_Text_knob(f, "body_note", "", "The camera body's walls: the edge flare.<br>On / off and gain: the GhostLight tab.");
    Float_knob(f, &_sensorH, "sensor_height", "sensor height (mm)");
    SetRange(f, 8, 50);
    Tooltip(f, "The whole sensor's height: full frame 24, Super 35 open gate 18.7. A 16:9 plate is a crop of it, so the "
               "shutter frame (just outside the sensor) sits above and below the plate, not at its edges. Its width is the film back's.");
    Divider(f, "Walls");
    Enumeration_knob(f, &_finish, kBodyFinish, "finish");
    Tooltip(f, "The walls behind the mount and the shutter frame.\n"
               "satin black: moulded black plastic or anodised metal. Smooth enough at grazing angles to mirror part of the light "
               "(more of it red), which gives the edge flare a bright core that changes shape as the light moves.\n"
               "matte black paint: every bounce spreads into the same 10 degree lobe -- a softer edge flare that mostly scales as the light moves.\n"
               "flocked: velvet-like, 1 % diffuse: very little.\n"
               "(The adapter's bore, from the rear element to the mount, is always matte paint.)");
    Float_knob(f, &_texture, "texture", "texture");
    SetRange(f, 0, 8);
    Tooltip(f, "Waviness moulded or machined into the walls, rms slope in degrees (0.5 - 4 mm long). Through the satin's mirror share "
               "it breaks the core into streaks that shift as the light moves. Under matte paint it changes little.");
    Float_knob(f, &_roughness, "roughness", "roughness (um)");
    SetRange(f, 0.03, 0.5);
    Tooltip(f, "The satin walls' micro-roughness, rms um. At grazing angles a surface mirrors exp(-(4 pi roughness cos i / "
               "wavelength)^2) of the light and scatters the rest into its sheen; smoother walls mirror more: a brighter, "
               "sharper core and, with tool marks, more rainbow (only the mirrored light is split into spectra). 0.25 is a "
               "satin finish, 0.1 a polished one.");
    Float_knob(f, &_cast, "cool_warm", "cool / warm");
    SetRange(f, -1, 1);
    Tooltip(f, "The colour of the walls' black. 0: black paint (neutral). Anodised black is a dye in a clear oxide over the "
               "aluminium; a blue-black dye (toward -1) thins below about 500 nm, a brown-black one (toward +1) above about 560, "
               "and there the metal beneath shows through, mostly at the steep angles of the edge flare's core: a cool or warm "
               "edge flare, a little brighter. The IR-cut filter's own cyan still applies on top.");
    Divider(f, "Tool marks (rainbows)");
    Float_knob(f, &_marks, "tool_marks", "tool marks");
    SetRange(f, 0, 2);
    Tooltip(f, "Rainbows. The depth (peak to valley, um) of the fine grooves a lathe leaves around a bore -- under anodising "
               "they are still there. Their regular spacing makes the walls a diffraction grating, and at the grazing angles "
               "wall light meets them it splits the edge flare's bright core into a line of diffraction orders running into the "
               "frame, each a small spectrum: a rainbow streak. Deeper marks send more of the light into more orders (0.5 - 1 "
               "is a turned finish; past about 1.5 the orders overlap and the colours wash out). 0 = smooth walls. Satin only: "
               "paint and flock fill the grooves. Clearest with a little texture (about 1).");
    Float_knob(f, &_markPitch, "mark_pitch", "spacing");
    SetRange(f, 5, 100);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "The tool marks' spacing (the lathe's feed per turn), um. Finer marks throw the orders further apart and "
               "spread each one's colours wider: 5 - 15 (a fine finishing cut) gives distinct rainbows, 20 - 40 a coloured "
               "streak, coarser only a tinted core.");
    Float_knob(f, &_markAngle, "mark_angle", "direction");
    SetRange(f, -90, 90);
    Tooltip(f, "The marks' direction, degrees: 0 = around the axis (a turned bore). Tilted grooves (a wall milled at an angle) "
               "tilt the rainbow streak that way, and shorten it. Grooves along the axis (+-90, drawn or brushed) only fan the "
               "light sideways, where grazing incidence doesn't spread it: no rainbow, a slightly wider edge flare.");
    Float_knob(f, &_markIrregular, "mark_irregularity", "irregularity");
    SetRange(f, 0, 5);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "How uneven the marks' spacing is (rms fraction of the spacing): chatter or a varying feed. 0: the rainbow streak "
               "is a row of separate small spectra; 0.25 - 0.5 merges them into one continuous line; 1 - 2 fades it; toward 5 "
               "only a short warm tip stays at the core.");
    Divider(f, "Camera body");
    Bool_knob(f, &_shutter, "shutter_frame", "shutter frame");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "The shutter frame's walls, 6 mm in front of the sensor and just outside the frame: a second, separate edge flare when the "
               "light is 1 - 3 mm (on the sensor) outside the frame edge.");
    Float_knob(f, &_mount, "mount_to_sensor", "mount to sensor (mm)");
    SetRange(f, 10, 50);
    Tooltip(f, "Where the adapter's bore ends and the body's throat begins (Sony E 18 mm, Canon RF 20 mm, Nikon Z 16 mm, "
               "ARRI LPL 44 mm).");
    Float_knob(f, &_throatW, "throat_width", "throat width (mm)");
    SetRange(f, 20, 70);
    Tooltip(f, "The width of the body's opening behind the mount (its height is 30 mm), and the adapter's bore diameter.");
    Tab_knob(f, "Barrel");
    Named_Text_knob(f, "barrel_note", "", "The lens's own metal and the front glass's edge.<br>On / off and gain: the GhostLight tab.");
    Divider(f, "Barrel loops");
    Enumeration_knob(f, &_loopMetal, kLoopMetal, "loops_metal", "metal");
    Tooltip(f, "Which metal the light meets.\n"
               "front bezel: nine narrow facets in front of the first element, each a loop of its own: nested loops.\n"
               "bores between the elements: the walls from each element's edge to the next: fewer, larger, fainter loops.\n"
               "both. (The metal left out is black.)");
    Float_knob(f, &_loopSatin, "loops_satin", "satin (um)");
    SetRange(f, 0.1, 0.8);
    Tooltip(f, "The metal's micro-roughness, rms um: how much of its light stays in the loops, the rest going to their soft white. "
               "0.25: bright loops. 0.4: fainter and warmer (red is mirrored longest). 0.6 and up: hardly any.");
    Float_knob(f, &_loopMarks, "loops_marks", "tool marks (um)");
    SetRange(f, 0, 3);
    Tooltip(f, "The depth of the grooves the lathe left around the metal, 0.15 mm apart. They split the loops into rainbows; 0 leaves them "
               "white. Deeper marks also move the loops.");
    Float_knob(f, &_loopStreaks, "loops_streaks", "axial streaks");
    SetRange(f, 0, 4);
    Tooltip(f, "Fine streaks along the barrel (drawing, hand polishing), rms slope in degrees: they break the loops into beads. "
               "0 = clean, unbroken loops.");
    Int_knob(f, &_loopSeed, "loops_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Another lens: the same streaks, laid out differently.");
    Float_knob(f, &_loopsSoftMarks, "loops_soft_marks", "soft white tool marks");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 1);
    Tooltip(f, "Dissolves the soft white from an even glow (0, as released) to tool marks (1): thousands of tiny rainbows, each pointing back at the light. The machined metal of the front bezel is a patchwork of facets a few hundredths of a millimetre across, each with its own fixed tilt; each throws one sharp glint, and its roughness spreads that glint into a short spectrum. A real lens's soft white up close is usually somewhere between. Leaving 0 renders the barrel loops once more; any other change renders nothing.");
    Divider(f, "Lip Ring");
    Float_knob(f, &_lipSize, "lip_size", "lip size");
    SetRange(f, 0.6, 1.0);
    Tooltip(f, "The lip's opening, as a share of the glass behind it. It sets the size of the dark disc: a smaller lip cuts in "
               "sooner, so the disc is smaller and the ring comes in closer to the centre. Lenses that barely "
               "vignette (most fast primes) show little at 0.83: lower it to bring the ring in.");
    Divider(f, "Soviet ring");
    Enumeration_knob(f, &_bevelMarks, kBevelMarks, "bevel_marks", "bevel");
    Tooltip(f, "How the bevel was ground.\n"
               "ground (smooth ring): an even, softly edged ring.\n"
               "scratches across the bevel: fine scratches from the glass's edge inward spread the light around the ring: wider, "
               "brighter, white in the middle.");
    Float_knob(f, &_bevelDeg, "bevel_angle", "ring size (deg)");
    SetRange(f, 30, 55);
    Tooltip(f, "The bevel's angle: it sets the size of the ring. A steeper bevel bends the light further: a larger ring. Most are "
               "ground near 45 degrees.");
    Float_knob(f, &_bevelSoftMarks, "bevel_soft_marks", "soft white tool marks");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 1);
    Tooltip(f, "Dissolves the soft white from an even glow (0, as released) to tool marks (1): thousands of tiny rainbows, each pointing back at the light. The ground bevel is a patchwork of facets a few hundredths of a millimetre across, each with its own fixed tilt; each throws one sharp glint, and its roughness spreads that glint into a short spectrum. A real lens's soft white up close is usually somewhere between. Leaving 0 renders the Soviet ring once more; any other change renders nothing.");
    Tab_knob(f, "Matte box");
    Named_Text_knob(f, "box_note", "", "In front of the lens: a matte box, its barn doors or its flags.<br>On / off, gain and the presets: the GhostLight tab.");
    Enumeration_knob(f, &_boxKind, glw::kWallKinds, "box_kind", "walls");
    Tooltip(f, "matte box: four walls round the frame, its flags opened out along the frame's edges: bands along the edges.\n"
               "barn doors: the box's left and right doors swung in from its front edge, their tips cutting into the picture: "
               "out-of-focus bars at the left and right edges, brightest with the light near the middle.\n"
               "flags: the same, top and bottom.");
    Float_knob(f, &_boxReach, "box_reach", "cut-in");
    SetRange(f, 0, 0.8);
    Tooltip(f, "How far the walls (the doors' tips) cut into the picture, as a share of the way from the frame's edge to its centre: it "
               "sets where the band of flare starts. 0 = just clear of the frame; 0.3 a typical matte box. Only out of focus: the walls "
               "are much too close to the lens to be seen sharp. The plate itself isn't darkened.\n"
               "Set with the lens wide open. The walls stay there, so stopping down slides the bands out toward the frame's edge.");
    Float_knob(f, &_boxDepth, "box_depth", "depth (mm)");
    SetRange(f, 30, 300);
    Tooltip(f, "The box's length, from the front glass to its front edge (barn doors and flags: their hinges).");
    Float_knob(f, &_boxOpen, "box_open", "wall angle (deg)");
    SetRange(f, -15, 20);
    Tooltip(f, "matte box: how far its walls open outward, away from the lens, like a funnel. It decides where the light has to be "
               "to light the bands. 5-12, as on most real boxes: brightest with the light part way in from the far side, fading out as "
               "it leaves the frame. 0 (parallel walls): brightest as the light crosses the frame's edge, and still lit a good way "
               "outside. Below 0 (leaning in): lit only by a light near the edge or outside the frame, its soft reflection sliding out "
               "through the band. The walls never open past the picture's own angle, where the lens would stop seeing them.");
    Float_knob(f, &_boxFlags, "box_flags", "flags / doors (mm)");
    SetRange(f, 0, 250);
    Tooltip(f, "matte box: the flags on its front edges, opened out along the frame's edge (0: a bare box). They keep steep light "
               "off the inside walls: without them a light far outside the frame leaves a bright strip at the frame's edge that real "
               "matte boxes don't show.\nbarn doors, flags: how long the doors are.");
    Enumeration_knob(f, &_boxFinish, glw::kWallFinishes, "box_finish", "finish");
    Tooltip(f, "The walls' finish.\n"
               "flocked black: satin black with a felt-like matte share (0.5 %): soft bands.\n"
               "satin black: flat black paint or anodising (3 % matte): brighter, broader bands.\n"
               "gloss black: sharper copies of the light.\n"
               "machined, marks along the walls: milled marks split the walls' sheen into rainbows that move with the light.\n"
               "machined, marks across the walls (a fly cutter): rainbow copies of the light.");
    Float_knob(f, &_boxStreaks, "box_streaks", "rainbow streaks");
    SetRange(f, 0, 1);
    Tooltip(f, "Rainbows that run right across the walls: bright lines at the light's own height (at its place across, on the top and bottom "
               "walls), and coloured rays fanning out from there over the whole band. They slide as the light moves. 0 = the plain glow.\n"
               "How: long grooves from the cutter split the light by direction. The walls are far out of focus, but the lens still turns each "
               "direction into one place, so the colours stay sharp. The light is only moved about: the band is as bright as before.");
    Float_knob(f, &_boxMarks, "box_marks", "rainbow dots");
    SetRange(f, 0, 1);
    Tooltip(f, "Gathers the walls' soft light into separate marks: out-of-focus discs that stay put, rainbows sliding through each as the light "
               "moves. 0 = the plain glow (or the streaks), 1 = only dots. The nearer the walls are to the lens (a short depth), the "
               "larger and rounder the discs.");
    Int_knob(f, &_boxSeed, "box_seed", "seed");
    SetRange(f, 0, 10);
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Another set of streaks and dots.");

    Tab_knob(f, "Pairs");
    PyScript_knob(f, kPairsOnPy, "pairs_on", "all on");
    Tooltip(f, "Every ghost below on.");
    PyScript_knob(f, kPairsOffPy, "pairs_off", "all off");
    Tooltip(f, "Every ghost below off: then tick only the ones you want.");
    Named_Text_knob(f, "pairs_note", "", "Each ghost: the two surfaces it bounces between, and its share of the ghost light.");
    Divider(f);
    for (int i = 0; i < kPairs; ++i) {
      _pairName[i] = "pair_" + std::to_string(i);
      Bool_knob(f, &_pair[i], _pairName[i].c_str(), _pairName[i].c_str());
      if (i % 4 == 0) SetFlags(f, Knob::STARTLINE); else ClearFlags(f, Knob::STARTLINE);
    }

    Tab_knob(f, "Quality");
    Enumeration_knob(f, &_preview, kPreview, "preview");
    Tooltip(f, "For working: fewer rays, wavelengths and pixels for the ghosts (fastest: at most 32 sources too). Per pixel, the anchor grid's "
               "preview is grouped lights (128 fast, 32 fastest: about 0.4 s and 0.1 s a frame at 640 x 480 on an M1 Pro, against a minute). "
               "Turn it off for the render.");
    Enumeration_knob(f, &_device, kDevice, "device", "render on");
    Tooltip(f, "CUDA on Linux and Windows (NVIDIA), Metal on an Apple Silicon Mac. Without either the CPU renders, whatever this says: "
               "the same frame (the same code), many times slower. The GhostLight tab says which is rendering.");
    Named_Text_knob(f, "device_info", "");
    Enumeration_knob(f, &_wave, kWave, "wavelengths");
    Tooltip(f, "Spectral samples (GhostLight's engine uses 16). More = smoother colour fringes; time grows with it.");
    Enumeration_knob(f, &_space, kSpace, "colourspace", "colour space");
    Tooltip(f, "The colour primaries of the node's output: match your script's working space. ACEScg, or Rec.709 linear (linear sRGB).");
    Divider(f, "Ghosts");
    Int_knob(f, &_ghosts, "ghosts", "ghost paths");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 1, glc::MG);
    Tooltip(f, "How many of the lens's ghost paths to trace, from the top of its list (the GhostLight tab's top line says how many it has, and how much "
               "of their light that is). 48 is quick. A lens of many surfaces has hundreds -- the Cooke anamorphic zoom 1540 -- and more of "
               "them fills in the fainter and the small bright ghosts; time grows with the count. The list puts the most light first "
               "(the patent anamorphics: every fourth pick is instead the brightest small ghost left).");
    Int_knob(f, &_rays, "rays");
    SetRange(f, 48, 400);
    Tooltip(f, "Rays across the lens's pupil per ghost, at most: a ghost a few pixels across uses fewer (its mesh needn't be finer than "
               "about a pixel and a half). Per-pixel sources share them out.");
    Divider(f, "Edge flare");
    Int_knob(f, &_bodyRays, "body_rays", "rays");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 128, 4096);
    Tooltip(f, "Rays across the lens's pupil (each at every wavelength), only where they reach a wall. More = less sampling noise "
               "(grain that crawls as the light moves); time grows with the square. 1536: about half a second an HD frame on an M1 Pro; "
               "2048 halves the grain; 1024 for a quick look. Frames wider than 1920 get more by themselves. Quality > preview lowers it while you work.");
    Float_knob(f, &_bodySmooth, "body_denoise", "denoise");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 16);
    Tooltip(f, "A Gaussian (sigma, pixels) that takes the sampling noise out. Lower it as you raise the rays; 0 shows the raw rays.");

    Divider(f, "Soviet ring, barrel loops and Lip Ring");
    Float_knob(f, &_barrelRays, "barrel_rays", "rays (millions)");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 0.5, 16);
    Tooltip(f, "For the Soviet ring, the barrel loops and the Lip Ring. More = less grain, most of all in the soft whites; time grows with it. "
               "Frames wider than 1920 get more by themselves (4K: twice as many). "
               "Quality > preview lowers it while you work.");
    Float_knob(f, &_barrelSmooth, "barrel_denoise", "denoise");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 0, 6);
    Tooltip(f, "A Gaussian (sigma, pixels) that takes the sampling noise out: this much on the rainbow ring and the loops, three times as much "
               "on the soft whites (and on the Lip Ring's soft part).");

    Divider(f, "Matte box flare");
    Float_knob(f, &_boxRays, "box_rays", "rays (millions)");
    SetFlags(f, Knob::STARTLINE);
    SetRange(f, 0.5, 64);
    Tooltip(f, "Rays on the walls (each at three wavelengths). More = less grain; time grows with it (16: about four seconds an HD "
               "frame on an M1 Pro; 32 halves the grain's spread for a final render). They are the same rays every "
               "frame, so the grain stays on the walls instead of crawling as the light moves. Frames wider than 1920 get more by themselves. "
               "Quality > preview lowers it while you work.");
    Float_knob(f, &_boxSmooth, "box_denoise", "denoise");
    SetRange(f, 0, 6);
    Tooltip(f, "A Gaussian (sigma, pixels) that takes the sampling noise out: this much on the walls' sharp reflections, three times as "
               "much on their soft part.");

    // knobs taken off the panel (2026-12-17 knob review: little or no visible change). Kept as obsolete knobs so a script
    // that set them still loads without errors; what it set is ignored, and the render uses the values they had by default
    // (starburst glow 0.5 and fringe 0.5, and its iris fully open at f/2 -- the f-stop alone sets it, 2026-12-22 --, the edge flare's texture seed 0, throat height 30 mm, 6 bounces).
    for (const char* k : {"sb_open", "sb_glow", "sb_fringe", "texture_seed", "throat_height", "body_bounces"})
      Obsolete_knob(f, k, nullptr);
  }

  // ---- panel behaviour
  // (knob values are read through the knobs: the op's members may not be stored yet in knob_changed)
  bool _busy = false;
  bool _anaShown = false;               // the lens last shown in the panel is an anamorphic (its focus default is 3 m)
  double val(const char* k, double d) { Knob* p = knob(k); return p ? p->get_value() : d; }
  bool panelLens(glc::LensData& L, std::string& err) {
    const int i = int(val("lens", _lens));
    if (i < glc::kPresetCount) return glc::parseLens(glc::kPresetData[i], L, err);
    Knob* p = knob("lens_data");
    const char* t = p ? p->get_text(&uiContext()) : _data;
    if (!t || !*t) { err = "No custom lens loaded yet: pick a .lens file and press Load."; return false; }
    return glc::parseLens(t, L, err);
  }
  void en(const char* k, bool on) { if (Knob* p = knob(k)) p->enable(on); }
  void setv(const char* k, double v) { if (Knob* p = knob(k)) p->set_value(v); }

  void refreshPanel(bool lensChanged) {
    glc::LensData L;
    std::string err;
    std::ostringstream s;
    if (!panelLens(L, err)) s << err;
    else {
      const int n = std::min(int(L.q.size()), int(val("ghosts", _ghosts)));
      double share = 0;
      for (int i = 0; i < n; ++i) share += L.share[i];
      char buf[256];
      std::snprintf(buf, sizeof buf, "%.1f mm  f/%.2g  %d surfaces  %d of %d ghost paths (%.1f%% of their light)",
                    L.efl, L.fnoOpen, L.N, n, int(L.q.size()), 100.0 * share);
      s << buf;
      for (auto& note : L.notes) s << "<br><i>approximated: " << note << "</i>";
      const bool ana = glc::isAnamorphic(L);
      if (lensChanged) {
        Knob* fk = knob("fstop");
        if (fk && fk->get_value() < L.fnoOpen - 1e-6) fk->set_value(L.fnoOpen);
        // anamorphics focus at 3 m by default, other lenses at infinity; a focus the artist set is kept
        Knob* dk = knob("focus_distance");
        const double was = _anaShown ? glc::kAnamorphicFocusM : 0.0;
        if (dk && std::fabs(dk->get_value() - was) < 1e-6) dk->set_value(ana ? glc::kAnamorphicFocusM : 0.0);
      }
      _anaShown = ana;
      for (int i = 0; i < kPairs; ++i) {
        Knob* p = knob(_pairName[i].c_str());
        if (!p) continue;
        const bool have = i < int(L.q.size());
        if (have) {
          char b[64];
          std::snprintf(b, sizeof b, "S%d > S%d  %.2f%%", L.p[i], L.q[i], 100.0 * L.share[i]);
          p->label(b);
        }
        p->visible(have);
        if (lensChanged && p->get_value() == 0) p->set_value(1);     // another lens: these are other ghosts
      }
      int asph = 0;
      for (int i = 0; i < L.N; ++i) if (int(L.s[i][3]) == 1 && i != L.stop) ++asph;
      std::snprintf(buf, sizeof buf, asph ? "this lens has %d aspheric surface%s" : "this lens has no aspheric surfaces", asph, asph == 1 ? "" : "s");
      if (Knob* r = knob("asphere_info")) r->set_text(buf);
    }
    {                                   // what renders: said here, as the CPU is many times slower
      std::string g, why;
      const bool want = val("device", _device) == 0;
      const glc::Backend& B = glc::pickDevice(want, g, &why);
      if (s.tellp() > 0) s << "<br>";
      if (!B.cpu) s << "renders on " << g << " (" << glc::gpuBackend() << ")";
      else if (want) s << "<b>renders on the CPU</b>, many times slower than a GPU (" << why << ")";
      else s << "renders on the CPU (" << g << "), as Quality &gt; render on says";
    }
    {                                   // a solo is easy to forget: say so at the top
      std::string so;
      for (int e : kPanelOrder) if (val(kElementSolo[e], _solo[e]) != 0) so += std::string(so.empty() ? "" : ", ") + kElementName[e];
      if (!so.empty()) s << (s.tellp() > 0 ? "<br>" : "") << "<b>solo: only " << so << " shown</b>";
    }
    if (Knob* ik = knob("info")) ik->set_text(s.str().c_str());
    en("coating_seed", val("coating", _coatPreset) >= 2);
    const bool hood = val("hood", _hood) > 0;
    en("hood_depth", hood); en("hood_clearance", hood);
    const bool px = val("source_mode", _source) == 1;
    en("light", !px); en("light_size", !px); en("motion_blur", !px); en("mask_channel", px); en("threshold", px); en("reference", px); en("per_pixel", px);
    for (const char* k : {"mask_channel", "threshold", "max_sources", "per_pixel", "anchors", "reference"}) if (Knob* p = knob(k)) p->visible(px);   // (hidden for the xy position source)
    const bool grid = px && val("per_pixel", _perPixel) == 1;
    en("max_sources", px && !grid); en("anchors", grid);
    {                                   // each element: checkbox + solo live where it can render; its own knobs while it is on or soloed
      const bool mode[kElements] = {true, true, true, true, !grid, !px, !px, !px, !px, !px, !px, !px, !px, !px, !px};
      const double dflt[kElements] = {double(_ghostsOn), double(_sc.spikes), double(_sc.dots), double(_sc.veil), double(_ring.on), double(_body),
                                      double(_bevel), double(_bevelSoft), double(_loops), double(_loopsSoft), double(_lip), double(_box), double(_gm[0].on), double(_bs.on), double(_gm[1].on)};
      bool live[kElements];
      for (int e = 0; e < kElements; ++e) {
        en(kElementOn[e], mode[e]); en(kElementSolo[e], mode[e]);
        live[e] = mode[e] && (val(kElementOn[e], dflt[e]) != 0 || val(kElementSolo[e], _solo[e]) != 0);
        for (const char* const* k = kElementKnobs[e]; *k; ++k) en(*k, live[e]);
      }
      const bool ghostLike = live[eGhosts] || live[eRings];                   // shared: the ghosts' pairs and ringing serve the rings too
      en("ringing", ghostLike); en("pairs_on", ghostLike); en("pairs_off", ghostLike);
      for (int i = 0; i < kPairs; ++i) en(_pairName[i].c_str(), ghostLike);
      const bool bev = live[eBevel] || live[eBevelSoft], loo = live[eLoops] || live[eLoopsSoft];
      for (const char* const* k = kSharedBevel; *k; ++k) en(*k, bev);
      for (const char* const* k = kSharedLoops; *k; ++k) en(*k, loo);
      for (const char* const* k = kSharedBarrel; *k; ++k) en(*k, bev || loo || live[eLip]);
      en("ir_cut", live[eBody] || bev || loo || live[eLip] || live[eBox] || live[eScratches]);    // (one filter for all)
      const bool fin = live[eBody] && val("finish", _finish) != bf::kFlocked;  // inside the body's section: as the finish allows
      const bool satin = live[eBody] && val("finish", _finish) == bf::kSatin, marks = satin && val("tool_marks", _marks) > 0;
      for (const char* k : {"texture", "cool_warm"}) en(k, fin);
      for (const char* k : {"roughness", "tool_marks"}) en(k, satin);
      for (const char* k : {"mark_pitch", "mark_angle", "mark_irregularity"}) en(k, marks);
      en("box_seed", live[eBox] && (val("box_streaks", _boxStreaks) > 0 || val("box_marks", _boxMarks) > 0));
      en("box_open", live[eBox] && int(val("box_kind", _boxKind)) == glw::kMatteBox);   // (doors and flags are swung in by the cut-in)
    }
    std::string g, c;
    const bool gpu = glc::gpuAvailable(g);
    glc::cpu::gpuAvailable(c);
    if (Knob* p = knob("device_info")) p->set_text((gpu ? std::string(glc::gpuBackend()) + ": " + g : "no GPU (" + g + "): the CPU renders, " + c).c_str());
  }

  void applyAperture(int k) {
    if (k == 0) return;
    struct P { float curve, wear, dust, scratches, smear, hairs, onion; };
    static const P t[] = {{0, 0, 0, 0, 0, 0, 0}, {0.12f, 0.35f, 0.35f, 0.25f, 0.10f, 0, 0}, {0, 0.1f, 1, 0, 0, 0, 0}, {0, 0.1f, 0.2f, 1, 0, 0, 0}, {0, 0.1f, 0.15f, 0.2f, 1, 0, 0},
                          {0, 0.1f, 0.25f, 0, 0, 1, 0}, {0.15f, 1, 0.1f, 0, 0, 0, 0}, {0.6f, 0.1f, 0, 0, 0, 0, 0}, {0, 0.1f, 0.15f, 0, 0, 0, 1}};
    const P& p = t[k - 1];
    setv("blade_curve", p.curve); setv("blade_wear", p.wear); setv("dust", p.dust); setv("scratches", p.scratches); setv("smear", p.smear); setv("hairs", p.hairs); setv("onion", p.onion);
    setv("ringing", 1);
  }

  void applyBox(int k) {
    if (k < 1 || k > glw::kNumPresets) return;
    const glw::Shape& b = glw::kPresets[k - 1].s;
    setv("box_kind", b.kind); setv("box_reach", b.reach); setv("box_depth", b.depth); setv("box_open", b.open); setv("box_flags", b.flags); setv("box_finish", b.finish);
  }

  int knob_changed(Knob* k) override {
    if (_busy) return 1;                // our own edits below
    _busy = true;
    if (k->is("aperture_preset")) applyAperture(int(k->get_value()));
    if (k->is("box_preset")) applyBox(int(k->get_value()));
    else if (k->is("box_kind") || k->is("box_reach") || k->is("box_depth") || k->is("box_open") || k->is("box_flags") || k->is("box_finish")) setv("box_preset", 0);   // edited: custom
    refreshPanel(k->is("lens") || k->is("lens_data"));
    _busy = false;
    return 1;
  }

  void _validate(bool for_real) override {
    copy_info();
    ChannelSet c = info_.channels();
    c += Mask_RGB;
    static const int part[5] = {eBevel, eBevelSoft, eLoops, eLoopsSoft, eLip};      // layers 7-11
    if (_layers) for (int i = 0; i < kLayers; ++i) if (i < 5 || (i == 5 ? bodyOn() : i == 6 ? ringsOn() : i == 12 ? boxOn() : i == 13 || i == 15 ? marksOn(i == 15) : i == 14 ? scratchesOn() : partOn(part[i - 7]))) for (Channel z : _layerCh[i]) if (z != Chan_Black) c += z;
    info_.channels(c);
    const Format& f = info_.format();
    Box b(info_.x(), info_.y(), info_.r(), info_.t());
    b.merge(Box(f.x(), f.y(), f.r(), f.t()));
    info_.set(b);
    set_out_channels(Mask_All);
    _lensError.clear();
    if (!currentLens(_lensData, _lensError)) error("%s", _lensError.c_str());
    Hash h;                             // what the flare depends on (at this frame)
    h.append(f.width()); h.append(f.height());
    h.append(_lens); h.append(_data ? _data : ""); h.append(_coatPreset); h.append(_coatSeed);
    shutterPath();
    h.append(_motionBlur); for (const auto& p : _mbPath) { h.append(p[0]); h.append(p[1]); }
    h.append(_source); h.append(_light[0]); h.append(_light[1]); h.append(_tint[0]); h.append(_tint[1]); h.append(_tint[2]);   // (exposure and gains: in engine)
    h.append(_lightSize); h.append(_fstop); h.append(_focus); h.append(_blades); h.append(_rot); h.append(_clear); h.append(_backW);
    h.append(_hood); h.append(_hoodDepth); h.append(_hoodClear);
    h.append(want(eGhosts) && _ghostGain > 0);
    const glc::ScatterSettings& s = _sc;
    h.append(want(eStarburst)); h.append(s.spikeScale);
    h.append(_st.marks.dust); h.append(_st.marks.scratches); h.append(_st.marks.smear); h.append(_st.marks.hairs); h.append(_st.strokes); h.append(_st.crack);
    h.append(_stSeed); h.append(_st.rotDeg); h.append(_st.fnoOpen); h.append(_st.glow); h.append(_st.fringe);
    h.append(want(eDots)); h.append(s.pitchUm); h.append(s.pitchYUm); h.append(s.depthWaves); h.append(s.fill); h.append(s.rPd); h.append(s.rMetal);
    h.append(s.maxOrder); h.append(s.reflector); h.append(s.reflectorMm); h.append(s.oval);
    h.append(want(eVeil)); h.append(s.veilSpread); h.append(s.veilFalloff);
    h.append(_curve); h.append(_wear); h.append(_ap.dust); h.append(_ap.scratches); h.append(_ap.smear); h.append(_ap.hairs); h.append(_ap.onion); h.append(_bladeSeed); for (int v : {_ap.seedDust, _ap.seedScratches, _ap.seedSmear, _ap.seedHairs, _ap.seedOnion}) h.append(v); h.append(_ap.ringing);
    h.append(ringsOn());
    if (ringsOn()) { h.append(_ring.finish); h.append(_ring.wear); h.append(_ring.seed); }                  // (gain: in engine)
    for (bool p : _pair) h.append(p);
    h.append(_device); h.append(_preview); h.append(_ghosts); h.append(_rays); h.append(_wave); h.append(_space);
    if (_source == 1) {                 // per pixel: the source's pixels matter
      Iop& in = sourceInput();
      if (&in != &input0()) in.validate(for_real);
      h.append(in.hash()); h.append(int(_mask)); h.append(_threshold); h.append(_maxSources); h.append(_reference); h.append(_perPixel); h.append(_anchors);
    }
    _wantHash = h;
    Hash bh;                             // what the body flare depends on (its own cache: a ghost knob doesn't re-render it)
    if (bodyOn()) {
      bh.append(f.width()); bh.append(f.height());
      bh.append(_lens); bh.append(_data ? _data : ""); bh.append(_coatPreset); bh.append(_coatSeed);
      bh.append(_motionBlur); for (const auto& p : _mbPath) { bh.append(p[0]); bh.append(p[1]); }
      bh.append(_light[0]); bh.append(_light[1]); bh.append(_tint[0]); bh.append(_tint[1]); bh.append(_tint[2]); bh.append(_lightSize);
      bh.append(_fstop); bh.append(_blades); bh.append(_rot); bh.append(_clear); bh.append(_backW); bh.append(_curve); bh.append(_wear); bh.append(_bladeSeed);
      bh.append(_sensorH); bh.append(_finish); bh.append(_texture); bh.append(_texSeed); bh.append(_roughness); bh.append(_cast);
      bh.append(_marks); bh.append(_markPitch); bh.append(_markAngle); bh.append(_markIrregular);
      bh.append(_ir); bh.append(_shutter); bh.append(_mount); bh.append(_throatW); bh.append(_throatH);
      bh.append(_hood); bh.append(_hoodDepth); bh.append(_hoodClear);
      bh.append(_bodyRays); bh.append(_bodyBounces); bh.append(_bodySmooth); bh.append(_preview); bh.append(_wave); bh.append(_space);
    }
    _bodyHash = bh;
    for (int i = 0; i < 3; ++i) {        // ... and the barrel's three renders, the bevel's, the metal's and the lip's (not their gains, nor which of their images show)
      Hash lh;
      if (barrelOn(i)) {
        lh.append(i); lh.append(f.width()); lh.append(f.height());
        lh.append(_lens); lh.append(_data ? _data : ""); lh.append(_coatPreset); lh.append(_coatSeed);
        lh.append(_motionBlur); for (const auto& p : _mbPath) { lh.append(p[0]); lh.append(p[1]); }
        lh.append(_light[0]); lh.append(_light[1]); lh.append(_tint[0]); lh.append(_tint[1]); lh.append(_tint[2]); lh.append(_lightSize);
        lh.append(_fstop); lh.append(_focus); lh.append(_blades); lh.append(_rot); lh.append(_clear); lh.append(_backW); lh.append(_curve); lh.append(_wear); lh.append(_bladeSeed);
        lh.append(_ir); lh.append(_hood); lh.append(_hoodDepth); lh.append(_hoodClear);
        if (i == 1) { lh.append(_loopMetal); lh.append(_loopSatin); lh.append(_loopMarks); lh.append(_loopStreaks); lh.append(_loopSeed); lh.append(_loopsSoftMarks > 0.0f); }
        else if (i == 0) { lh.append(_bevelMarks); lh.append(_bevelDeg); lh.append(_bevelSoftMarks > 0.0f); }
        else lh.append(_lipSize);
        lh.append(_barrelRays); lh.append(_barrelSmooth); lh.append(_preview); lh.append(_wave); lh.append(_space);
      }
      barrelHash(i) = lh;
    }
    Hash xh;                             // ... and the matte box flare's
    if (boxOn()) {
      xh.append(f.width()); xh.append(f.height());
      xh.append(_lens); xh.append(_data ? _data : ""); xh.append(_coatPreset); xh.append(_coatSeed);
      xh.append(_motionBlur); for (const auto& p : _mbPath) { xh.append(p[0]); xh.append(p[1]); }
      xh.append(_light[0]); xh.append(_light[1]); xh.append(_tint[0]); xh.append(_tint[1]); xh.append(_tint[2]); xh.append(_lightSize);
      xh.append(_fstop); xh.append(_focus); xh.append(_blades); xh.append(_rot); xh.append(_clear); xh.append(_backW); xh.append(_curve); xh.append(_wear); xh.append(_bladeSeed);
      xh.append(_ir); xh.append(_boxKind); xh.append(_boxReach); xh.append(_boxDepth); xh.append(_boxOpen); xh.append(_boxFlags); xh.append(_boxFinish); xh.append(_boxStreaks); xh.append(_boxMarks); if (_boxStreaks > 0 || _boxMarks > 0) xh.append(_boxSeed);
      xh.append(_boxRays); xh.append(_boxSmooth); xh.append(_preview); xh.append(_wave); xh.append(_space);
    }
    _boxHash = xh;
    for (int i = 0; i < 2; ++i) {         // ... and the glass marks' (nothing of the lens but how large the light looks), front and rear
    Hash mh; const GlassMarks& m = _gm[i];
    if (marksOn(i)) {
      mh.append(i); mh.append(f.width()); mh.append(f.height());
      mh.append(_motionBlur); for (const auto& p : _mbPath) { mh.append(p[0]); mh.append(p[1]); }
      mh.append(_light[0]); mh.append(_light[1]); mh.append(_tint[0]); mh.append(_tint[1]); mh.append(_tint[2]);
      mh.append(_lightSize); if (_lightSize > 0) { mh.append(_lens); mh.append(_data ? _data : ""); mh.append(_backW); }
      mh.append(_fstop); mh.append(_blades); mh.append(_rot); mh.append(_clear); mh.append(_curve); mh.append(_wear); mh.append(_bladeSeed); mh.append(_st.fnoOpen);
      mh.append(m.count); if (!i) mh.append(m.length); mh.append(m.width); mh.append(m.curve); mh.append(m.wipe); mh.append(m.rot); mh.append(m.seed); mh.append(_space);
    }
    _gm[i].hash = mh;
    }
    Hash ch; const GlassScratches& q = _bs;         // ... and the scratches'
    if (scratchesOn()) {
      ch.append(f.width()); ch.append(f.height());
      ch.append(_lens); ch.append(_data ? _data : ""); ch.append(_coatPreset); ch.append(_coatSeed);
      ch.append(_motionBlur); for (const auto& p : _mbPath) { ch.append(p[0]); ch.append(p[1]); }
      ch.append(_light[0]); ch.append(_light[1]); ch.append(_tint[0]); ch.append(_tint[1]); ch.append(_tint[2]); ch.append(_lightSize);
      ch.append(_fstop); ch.append(_focus); ch.append(_blades); ch.append(_rot); ch.append(_clear); ch.append(_backW); ch.append(_curve); ch.append(_wear); ch.append(_bladeSeed);
      ch.append(_ir); ch.append(q.amount); ch.append(q.cluster); ch.append(q.size); ch.append(q.irregular); ch.append(q.depth); ch.append(q.seed); ch.append(_wave); ch.append(_space);
    }
    _bs.hash = ch;
  }
  // an element's checkbox; rendered while it or its solo is on; shown: the soloed ones while any is, else the checked ones
  bool checked(int e) const {
    switch (e) {
      case eGhosts: return _ghostsOn; case eStarburst: return _sc.spikes; case eDots: return _sc.dots; case eVeil: return _sc.veil;
      case eRings: return _ring.on; case eBody: return _body; case eBevel: return _bevel; case eBevelSoft: return _bevelSoft;
      case eLoops: return _loops; case eLoopsSoft: return _loopsSoft; case eLip: return _lip; case eBox: return _box; case eMarks: return _gm[0].on; case eScratches: return _bs.on; case eMarksRear: return _gm[1].on; default: return false;
    }
  }
  bool anySolo() const { for (bool s : _solo) if (s) return true; return false; }
  bool want(int e) const { return checked(e) || _solo[e]; }
  bool shown(int e) const { return anySolo() ? _solo[e] : checked(e); }
  // the barrel's two renders, the bevel's and the metal's, each give a sharp image and a soft white: one render serves both
  float elementGain(int e) const { return e == eBevel ? _bevelGain : e == eBevelSoft ? _bevelSoftGain : e == eLoops ? _loopGain : e == eLip ? _lipGain : _loopsSoftGain; }
  bool partOn(int e) const { return _source == 0 && want(e) && elementGain(e) > 0; }
  bool bevelOn() const { return partOn(eBevel) || partOn(eBevelSoft); }
  bool loopsOn() const { return partOn(eLoops) || partOn(eLoopsSoft); }
  bool lipOn() const { return partOn(eLip); }
  bool barrelOn(int i) const { return i == 0 ? bevelOn() : i == 1 ? loopsOn() : lipOn(); }
  bool bodyOn() const { return _source == 0 && want(eBody) && _bodyGain > 0; }
  bool boxOn() const { return _source == 0 && want(eBox) && _boxGain > 0; }
  bool marksOn(int i) const { return _source == 0 && want(i ? eMarksRear : eMarks) && _gm[i].gain > 0; }
  bool scratchesOn() const { return _source == 0 && want(eScratches) && _bs.gain > 0 && _bs.amount >= 0.5f; }
  bool ringsOn() const { return want(eRings) && _ring.gain > 0 && !(_source == 1 && _perPixel == 1); }

  // motion blur: the light's position over the shutter (half a frame, centred on this frame), sampled so the ghosts
  // (which travel up to about 1.3x the light) move about 3 px between samples; a light that hardly moves gets one render
  // the light at time t (motion blur reads it across the shutter: it may be animated or linked to a track)
  void lightAt(double t, double p[2]) {
#ifdef GL_TEST
    const double u = (t - outputContext().frame()) / 0.5;
    const Format& f = info_.format();
    const double cx = f.x() + 0.5 * f.width(), cy = f.y() + 0.5 * f.height(), a = u * _mbRot * M_PI / 180;
    const double rx = _light[0] - cx, ry = _light[1] - cy;
    p[0] = cx + rx * std::cos(a) - ry * std::sin(a) + u * _mbTest[0];
    p[1] = cy + rx * std::sin(a) + ry * std::cos(a) + u * _mbTest[1];
#else
    Knob* k = knob("light");
    if (!k) { p[0] = _light[0]; p[1] = _light[1]; return; }
    OutputContext oc = outputContext(); oc.setFrame(t);
    p[0] = k->get_value_at(oc, 0); p[1] = k->get_value_at(oc, 1);
#endif
  }
  // motion blur: the light's path over the shutter (half a frame, centred on this frame), any shape (a track, an arc, a
  // light swinging round the centre, or running in toward it). The renders sit at the middles of equal slices of the
  // shutter, as many as keep the fastest ghosts (about 1.3x the light) within ~6 px of each other; each carries its
  // slice's own direction and length, which the ghosts' fill between renders follows, and the light's positions along
  // the slice (0.5 px apart, on the curve), where the starburst, dots and veil are drawn.
  void shutterPath() {
    _mbPath.clear(); _mbStep.clear(); _mbSub.clear();
    if (!_motionBlur || _source != 0) return;
    const double t0 = outputContext().frame();
    const int M = 64;                                   // the path, finely: its length, and each slice's
    std::vector<std::array<double, 2>> q(M + 1);
    for (int i = 0; i <= M; ++i) { double p[2]; lightAt(t0 - 0.25 + 0.5 * i / M, p); q[i] = {p[0], p[1]}; }
    double len = 0;
    for (int i = 0; i < M; ++i) len += std::hypot(q[i + 1][0] - q[i][0], q[i + 1][1] - q[i][1]);
    if (len < 0.5) return;
    const int n = std::max(1, std::min(32, int(std::ceil(len * 1.3 / 6.0))));
    for (int i = 0; i < n; ++i) {
      double p[2]; lightAt(t0 - 0.25 + 0.5 * (i + 0.5) / n, p);
      _mbPath.push_back({p[0], p[1]});
      double a[2], b[2]; lightAt(t0 - 0.25 + 0.5 * i / n, a); lightAt(t0 - 0.25 + 0.5 * (i + 1) / n, b);
      double seg = 0;                                   // the slice's length along the path (not its chord)
      const int sub = std::max(2, M / n);
      double c[2] = {a[0], a[1]};
      for (int j = 1; j <= sub; ++j) { double e[2]; lightAt(t0 - 0.25 + 0.5 * (i + double(j) / sub) / n, e); seg += std::hypot(e[0] - c[0], e[1] - c[1]); c[0] = e[0]; c[1] = e[1]; }
      const double d = std::hypot(b[0] - a[0], b[1] - a[1]);
      _mbStep.push_back({d > 1e-9 ? (b[0] - a[0]) / d : 1.0, d > 1e-9 ? (b[1] - a[1]) / d : 0.0, seg});
      // the scatter (starburst, dots, veil) rides with the light: drawn at the light all along the slice, on its curve
      const int P = std::max(1, int(std::ceil(seg / 0.5)));
      std::vector<std::array<double, 2>> along(P);
      for (int k = 0; k < P; ++k) { double e[2]; lightAt(t0 - 0.25 + 0.5 * (i + (k + 0.5) / P) / n, e); along[k] = {e[0], e[1]}; }
      _mbSub.push_back(std::move(along));
    }
  }
  // Nuke keys its cache on the knobs at this frame: with motion blur the light across the shutter matters too (a key
  // edited at the next frame moves it)
  void append(Hash& h) override {
    if (!_motionBlur || _source != 0) return;
    const double t0 = outputContext().frame();
    for (int i = 0; i <= 16; ++i) { double p[2]; lightAt(t0 - 0.25 + 0.5 * i / 16, p); h.append(p[0]); h.append(p[1]); }
  }

  // the renders are a step apart: a centred line blur one step long along the motion fills the gaps between them, so
  // bright focused ghosts streak instead of beading. Ghosts in a lens of revolution move along the same line as the
  // light, so for straight motion this is the continuous shutter (exactly so for what rides with the light).
  static void fillSteps(std::vector<float>& a, int W, int H, double ux, double uy, double L) {
    if (a.size() != size_t(W) * H * 3 || L < 0.5) return;
    const int K = std::max(2, int(std::ceil(L)) + 1);
    std::vector<float> o(a.size(), 0.0f);
    const float w = 1.0f / float(K);
    glc::parallelFor(H, std::max(1u, std::thread::hardware_concurrency()), [&](int y) {
      for (int k = 0; k < K; ++k) {
        const double t = -0.5 * L + L * (k + 0.5) / K;
        const double ox = t * ux, oy = t * uy;
        const int ix = int(std::floor(ox)), iy = int(std::floor(oy));
        const float fx = float(ox - ix), fy = float(oy - iy);
        for (int x = 0; x < W; ++x) {
          float* d = &o[(size_t(y) * W + x) * 3];
          for (int j = 0; j < 4; ++j) {
            const int sx = x + ix + (j & 1), sy = y + iy + (j >> 1);
            if (sx < 0 || sy < 0 || sx >= W || sy >= H) continue;
            const float wj = w * ((j & 1) ? fx : 1 - fx) * ((j >> 1) ? fy : 1 - fy);
            const float* s = &a[(size_t(sy) * W + sx) * 3];
            d[0] += wj * s[0]; d[1] += wj * s[1]; d[2] += wj * s[2];
          }
        }
      }
    });
    a.swap(o);
  }

  ChannelSet sourceChannels() const { ChannelSet c(Mask_RGB); if (_mask != Chan_Black) c += _mask; return c; }

  void _request(int x, int y, int r, int t, ChannelMask channels, int count) override {
    ChannelSet c(channels);
    for (auto& l : _layerCh) for (Channel z : l) if (z != Chan_Black) c -= z;
    input0().request(x, y, r, t, c, count);
    if (_source == 1) {
      const Format& f = info_.format();
      sourceInput().request(f.x(), f.y(), f.r(), f.t(), sourceChannels(), count);
    }
  }

  // the masked source image at the format (per pixel)
  bool readSource(std::vector<float>& img, int W, int H) {
    const Format& f = info_.format();
    Iop& in = sourceInput();
    const ChannelSet ch = sourceChannels();
    img.assign(size_t(W) * H * 3, 0.0f);
    Row row(f.x(), f.r());
    for (int y = 0; y < H; ++y) {
      if (aborted() || Op::aborted()) return false;
      in.get(y + f.y(), f.x(), f.r(), ch, row);
      const float* m = _mask == Chan_Black ? nullptr : row[_mask] + f.x();
      for (int c = 0; c < 3; ++c) {
        const float* p = row[Channel(Chan_Red + c)] + f.x();
        float* o = &img[size_t(y) * W * 3 + c];
        for (int x = 0; x < W; ++x) o[size_t(x) * 3] = m ? p[x] * std::max(0.0f, m[x]) : p[x];
      }
    }
    return true;
  }

  glc::FrameSettings frameSettings() const {
    const Format& f = info_.format();
    glc::FrameSettings F;
    glc::Settings& S = F.S;
    S.W = f.width(); S.H = f.height();
    S.halfX = 0.5f * _backW;
    S.lightX = float(_light[0] - f.x()); S.lightY = float(_light[1] - f.y());
    S.focusMm = 1000.0f * std::max(0.0f, _focus);
    S.fno = _fstop; S.blades = _blades; S.irisRotDeg = _rot; S.clearStop = _clear ? 1 : 0;
    S.hood = std::max(0, std::min(2, _hood)); S.hoodDepth = std::max(0.0f, _hoodDepth); S.hoodClearDeg = std::max(0.0f, _hoodClear);
    S.nL = kWaveN[std::max(0, std::min(_wave, 10))]; S.space = _space;
    S.coat.preset = std::max(0, std::min(8, _coatPreset)); S.coat.seed = std::max(0, std::min(10, _coatSeed));
    S.maxGhosts = std::max(1, std::min(_ghosts, glc::MG));
    S.lightSizeDeg = _source == 0 ? std::max(0.0f, _lightSize) : 0.0f;
    F.mode = _source;
    F.energy = 1e5f; F.sourceGain = 1.0f;                // exposure and the gains are applied in engine()
    for (int c = 0; c < 3; ++c) F.tint[c] = _tint[c];
    F.reference = _reference;
    F.anchors = _perPixel == 1 ? std::max(2, std::min(64, _anchors)) : 0;
    F.threshold = _threshold; F.maxSources = std::max(1, std::min(_maxSources, 1024));
    F.ghosts = want(eGhosts) && _ghostGain > 0; F.ghostGain = 1.0f;
    F.pairOn.assign(_pair, _pair + kPairs);
    F.scatter = _sc; F.scatter.spikeGain = F.scatter.dotGain = F.scatter.veilGain = 1.0f;
    F.scatter.spikes = want(eStarburst); F.scatter.dots = want(eDots); F.scatter.veil = want(eVeil);
    S.bladeCurve = std::max(0.0f, std::min(1.0f, _curve)); S.bladeWear = std::max(0.0f, std::min(1.0f, _wear)); S.bladeSeed = std::max(0, std::min(10, _bladeSeed));
    F.aperture = _ap;
    F.rings = _ring; F.rings.on = ringsOn(); F.rings.gain = 1.0f;        // (the gain: in engine)
    F.rings.finish = std::max(0, std::min(glc::kRingFinishCount - 1, _ring.finish));
    F.rings.wear = std::max(0.0f, std::min(1.5f, _ring.wear)); F.rings.seed = std::max(0, std::min(10, _ring.seed));
    F.star.marks.dust = _st.marks.dust; F.star.marks.scratches = _st.marks.scratches; F.star.marks.smear = _st.marks.smear; F.star.marks.hairs = _st.marks.hairs;
    F.star.marks.seedDust = F.star.marks.seedScratches = F.star.marks.seedSmear = F.star.marks.seedHairs = std::max(0, std::min(10, _stSeed));
    F.star.strokes = std::max(0.0f, std::min(1.0f, _st.strokes)); F.star.crack = std::max(0.0f, std::min(1.0f, _st.crack));
    F.star.seed = std::max(0, std::min(10, _stSeed)); F.star.rotDeg = _st.rotDeg;
    F.star.fnoOpen = std::max(0.7f, _st.fnoOpen); F.star.glow = std::max(0.0f, _st.glow); F.star.fringe = std::max(0.0f, _st.fringe);
    for (int* v : {&F.aperture.seedDust, &F.aperture.seedScratches, &F.aperture.seedSmear, &F.aperture.seedHairs, &F.aperture.seedOnion}) *v = std::max(0, std::min(10, *v));
    F.scatter.pitchUm = std::max(0.2f, _sc.pitchUm);
    F.gpu = _device == 0; F.preview = _preview; F.rays = std::max(16, _rays); F.split = true;   // the parts apart, for their gains
    return F;
  }

  // the body flare's settings (bf_core.h): the same lens, light, iris, coatings, hood and units as the ghosts
  bf::Settings bodySettings() const {
    const Format& f = info_.format();
    bf::Settings S;
    S.W = f.width(); S.H = f.height();
    S.halfX = 0.5f * std::max(1.0f, _backW);
    S.sensorH = std::max(1.0f, _sensorH);
    S.lightX = float(_light[0] - f.x()); S.lightY = float(_light[1] - f.y());
    S.fno = _fstop; S.blades = _blades; S.rotDeg = _rot; S.clearStop = _clear ? 1 : 0;
    S.bladeCurve = _curve; S.bladeWear = _wear; S.bladeSeed = _bladeSeed;
    S.lightSizeDeg = std::max(0.0f, _lightSize);
    for (int c = 0; c < 3; ++c) S.light[c] = 1e5f * _tint[c];
    S.nL = kWaveN[std::max(0, std::min(_wave, 10))]; S.space = _space;
    S.coatPreset = _coatPreset; S.coatSeed = _coatSeed;
    S.finish = _finish; S.textureDeg = std::max(0.0f, _texture); S.textureSeed = std::max(0, std::min(10, _texSeed));
    S.microUm = std::max(0.01f, _roughness); S.dyeCast = std::max(-1.0f, std::min(1.0f, _cast));
    S.markDepthUm = std::max(0.0f, _marks); S.markPitchUm = std::max(2.0f, _markPitch);
    S.markAngleDeg = std::max(-90.0f, std::min(90.0f, _markAngle)); S.markJitter = std::max(0.0f, std::min(5.0f, _markIrregular));
    S.ircut = _ir; S.shutter = _shutter;
    S.mountToSensor = std::max(2.0f, _mount); S.throatW = std::max(5.0f, _throatW); S.throatH = std::max(5.0f, _throatH);
    S.hood = std::max(0, std::min(2, _hood)); S.hoodDepth = std::max(0.0f, _hoodDepth); S.hoodMarginDeg = std::max(0.0f, _hoodClear);
    // preview: fewer rays (time grows with their square), a wider denoise for the grain that leaves
    const float pr = _preview == 2 ? 0.4f : _preview == 1 ? 0.6f : 1.0f;
    S.rays = std::max(64, std::min(int(_bodyRays * pr), 8192)); S.bounces = std::max(1, std::min(_bodyBounces, 16));
    S.smoothPx = std::max(0.0f, _bodySmooth) / std::sqrt(pr);
    return S;
  }

  // this frame's body flare (H x W x 3, GhostLight's units, gain 1): rendered once, cached apart from the ghosts. With
  // motion blur, the average along the light's path, each position with fewer rays (the total, and the time, stay the same)
  std::shared_ptr<const std::vector<float>> findBody() const {
    Shared& sh = shared();
    std::lock_guard<std::mutex> lk(sh.lock);
    for (auto& d : sh.bodyDone) if (d.first == _bodyHash) return d.second;
    return nullptr;
  }
  std::shared_ptr<const std::vector<float>> body() {
    Shared& sh = shared();
    if (auto r = findBody()) return r;
    std::lock_guard<std::mutex> rl(sh.bodyRender);
    if (auto r = findBody()) return r;
    if (!_lensError.empty() || aborted()) return nullptr;
    const bf::Settings S0 = bodySettings();
    const Format& fm = info_.format();
    std::vector<std::array<double, 2>> at;
    if (_mbPath.size() > 1) for (const auto& q : _mbPath) at.push_back({q[0] - fm.x(), q[1] - fm.y()});
    else at.push_back({S0.lightX, S0.lightY});
    auto out = std::make_shared<std::vector<float>>(size_t(S0.W) * S0.H * 3, 0.0f);
    const float w = 1.0f / float(at.size());
    for (const auto& q : at) {
      bf::Settings S = S0;
      S.lightX = float(q[0]); S.lightY = float(q[1]);
      if (at.size() > 1) S.rays = std::max(64, int(S0.rays / std::sqrt(double(at.size()))));
      bf::Result R; std::string err;
      if (!bf::render(_lensData, S, R, err, [this]() { return aborted(); })) {
        if (!aborted()) error("GhostLight edge flare: %s", err.c_str());
        return nullptr;
      }
      if (R.rgb.size() != out->size()) continue;
      for (size_t k = 0; k < out->size(); ++k) (*out)[k] += w * R.rgb[k];
    }
    std::lock_guard<std::mutex> lk(sh.lock);
    sh.bodyDone.insert(sh.bodyDone.begin(), {_bodyHash, out});
    if (sh.bodyDone.size() > 2) sh.bodyDone.resize(2);
    return out;
  }

  // the barrel's settings (gl_loops.h), for render i (0 the bevel's ring, 1 the metal's loops, 2 the Lip Ring): the same lens, light,
  // focus, iris, coatings, hood, IR-cut filter and units as the rest
  gll::Settings loopSettings(int i) const {
    gll::Settings S; S.loops = i == 1; S.bevel = i == 0; S.lip = i == 2; S.lipFrac = std::max(0.3f, std::min(1.0f, _lipSize));
    S.bevelMarks = std::max(0, std::min(1, _bevelMarks)); S.bevelDeg = std::max(10.0f, std::min(75.0f, _bevelDeg));
    S.b = bodySettings(); S.focusMm = 1000.0f * std::max(0.0f, _focus);
    S.metal = std::max(0, std::min(2, _loopMetal)); S.satinUm = std::max(0.01f, _loopSatin); S.markDepthUm = std::max(0.0f, std::min(10.0f, _loopMarks));
    S.streakDeg = std::max(0.0f, std::min(20.0f, _loopStreaks)); S.seed = std::max(0, std::min(10, _loopSeed));
    if (i == 2) S.seed = 0;               // the lip has its own finish (gl_loops.h lipFinish), not the loops' knobs
    S.glints = i == 0 ? _bevelSoftMarks > 0.0f : i == 1 ? _loopsSoftMarks > 0.0f : false;   // the tool marks traced too (the dissolve, 2026-12-17)
    const float pr = _preview == 2 ? 0.15f : _preview == 1 ? 0.35f : 1.0f;
    S.raysM = std::max(0.05f, std::min(200.0f, _barrelRays * pr)); S.smoothPx = std::max(0.0f, _barrelSmooth) / std::sqrt(std::sqrt(pr));
    return S;
  }
  std::shared_ptr<const LoopImages> findLoops(int i) const {
    Shared& sh = shared();
    std::lock_guard<std::mutex> lk(sh.lock);
    for (auto& d : sh.loopDone) if (d.first == barrelHash(i)) return d.second;
    return nullptr;
  }
  // this frame's ring, loops or Lip Ring, and the soft white that comes with it: as body() (one render a frame, its own cache;
  // motion blur: the average along the path). The Lip Ring is one image: its sharp and soft parts added up
  std::shared_ptr<const LoopImages> loops(int i) {
    Shared& sh = shared();
    if (auto r = findLoops(i)) return r;
    std::lock_guard<std::mutex> rl(sh.loopRender);
    if (auto r = findLoops(i)) return r;
    if (!_lensError.empty() || aborted()) return nullptr;
    const gll::Settings S0 = loopSettings(i);
    const Format& fm = info_.format();
    std::vector<std::array<double, 2>> at;
    if (_mbPath.size() > 1) for (const auto& q : _mbPath) at.push_back({q[0] - fm.x(), q[1] - fm.y()});
    else at.push_back({S0.b.lightX, S0.b.lightY});
    auto out = std::make_shared<LoopImages>();
    const size_t n = size_t(S0.b.W) * S0.b.H * 3; out->loops.assign(n, 0.0f); out->glow.assign(n, 0.0f);
    const float w = 1.0f / float(at.size());
    for (const auto& q : at) {
      gll::Settings S = S0;
      S.b.lightX = float(q[0]); S.b.lightY = float(q[1]);
      if (at.size() > 1) S.raysM = std::max(0.05f, S0.raysM / float(at.size()));
      gll::Result R; std::string err;
      if (!gll::render(_lensData, S, R, err, [this]() { return aborted(); })) {
        if (!aborted()) error("GhostLight %s: %s", i == 0 ? "Soviet ring" : i == 1 ? "barrel loops" : "Lip Ring", err.c_str());
        return nullptr;
      }
      for (size_t k = 0; k < n; ++k) { out->loops[k] += w * R.loops[k]; out->glow[k] += w * R.glow[k]; }
      if (!R.marks.empty()) { if (out->marks.empty()) out->marks.assign(n, 0.0f); for (size_t k = 0; k < n; ++k) out->marks[k] += w * R.marks[k]; }
    }
    if (i == 2) { for (size_t k = 0; k < n; ++k) out->loops[k] += out->glow[k]; out->glow.clear(); out->glow.shrink_to_fit(); }
    std::lock_guard<std::mutex> lk(sh.lock);
    sh.loopDone.insert(sh.loopDone.begin(), {barrelHash(i), out});
    if (sh.loopDone.size() > 6) sh.loopDone.resize(6);
    return out;
  }

  // the matte box flare's settings (gl_walls.h): the same lens, light, focus, iris, coatings, IR-cut filter and units as the rest
  glw::Settings boxSettings() const {
    glw::Settings S; S.b = bodySettings(); S.focusMm = 1000.0f * std::max(0.0f, _focus);
    S.shape.kind = std::max(0, std::min(2, _boxKind)); S.shape.reach = std::max(0.0f, std::min(0.8f, _boxReach));
    S.shape.depth = std::max(10.0f, std::min(1000.0f, _boxDepth)); S.shape.flags = std::max(0.0f, std::min(1000.0f, _boxFlags));
    S.shape.finish = std::max(0, std::min(4, _boxFinish)); S.shape.open = std::max(-20.0f, std::min(45.0f, _boxOpen));
    const float pr = _preview == 2 ? 0.15f : _preview == 1 ? 0.35f : 1.0f;
    S.raysM = std::max(0.25f, std::min(256.0f, _boxRays * pr)); S.smoothPx = std::max(0.0f, _boxSmooth) / std::sqrt(std::sqrt(pr));
    S.streaks = std::max(0.0f, std::min(1.0f, _boxStreaks)); S.marks = std::max(0.0f, std::min(1.0f, _boxMarks)); S.markSeed = _boxSeed;
    return S;
  }
  std::shared_ptr<const std::vector<float>> findBox() const {
    Shared& sh = shared();
    std::lock_guard<std::mutex> lk(sh.lock);
    for (auto& d : sh.boxDone) if (d.first == _boxHash) return d.second;
    return nullptr;
  }
  // this frame's matte box flare: as body() (one render a frame, its own cache; motion blur: the average along the path)
  std::shared_ptr<const std::vector<float>> box() {
    Shared& sh = shared();
    if (auto r = findBox()) return r;
    std::lock_guard<std::mutex> rl(sh.boxRender);
    if (auto r = findBox()) return r;
    if (!_lensError.empty() || aborted()) return nullptr;
    const glw::Settings S0 = boxSettings();
    const Format& fm = info_.format();
    std::vector<std::array<double, 2>> at;
    if (_mbPath.size() > 1) for (const auto& q : _mbPath) at.push_back({q[0] - fm.x(), q[1] - fm.y()});
    else at.push_back({S0.b.lightX, S0.b.lightY});
    auto out = std::make_shared<std::vector<float>>(size_t(S0.b.W) * S0.b.H * 3, 0.0f);
    const float w = 1.0f / float(at.size());
    for (const auto& q : at) {
      glw::Settings S = S0;
      S.b.lightX = float(q[0]); S.b.lightY = float(q[1]);
      if (at.size() > 1) S.raysM = std::max(0.25f, S0.raysM / float(at.size()));
      glw::Result R; std::string err;
      if (!glw::render(_lensData, S, R, err, [this]() { return aborted(); })) {
        if (!aborted()) error("GhostLight matte box flare: %s", err.c_str());
        return nullptr;
      }
      if (R.rgb.size() != out->size()) continue;
      for (size_t k = 0; k < out->size(); ++k) (*out)[k] += w * R.rgb[k];
    }
    std::lock_guard<std::mutex> lk(sh.lock);
    sh.boxDone.insert(sh.boxDone.begin(), {_boxHash, out});
    if (sh.boxDone.size() > 2) sh.boxDone.resize(2);
    return out;
  }

  // the glass marks' settings (gl_marks.h): the frame's light, f-stop, blades and colour space; open at the starburst's f/2
  glg::Settings marksSettings(int side) const {
    glg::Settings S; const GlassMarks& m = _gm[side]; S.rear = side == 1; const glc::FrameSettings F = frameSettings(); const Format& fm = info_.format();
    S.g = F.S; S.star = F.star;
    for (int c = 0; c < 3; ++c) S.light[c] = 1e5f * _tint[c];
    S.lightPx = float(std::tan(0.5 * std::max(0.0f, _lightSize) * M_PI / 180) * _lensData.efl * S.g.W / std::max(1.0f, _backW));   // (as wide as the other types see it)
    S.count = std::max(0, std::min(20000, m.count)); S.length = std::max(0.2f, std::min(60.0f, m.length)); S.width = std::max(0.1f, std::min(50.0f, m.width));
    S.curve = std::max(0.0f, std::min(10.0f, m.curve)); S.wipe = m.wipe; S.rotDeg = m.rot; S.seed = std::max(0, std::min(10, m.seed));
    // motion blur: along the light's path, closer together than the streaks are soft; each slice of the shutter counts the same
    if (_mbPath.size() > 1 || (_mbPath.size() == 1 && _mbSub[0].size() > 1)) for (const auto& sub : _mbSub) {
      const int n = std::max(1, int(std::ceil(sub.size() * 0.5 / (1.3 * glg::softness(S.g.W)))));
      for (int i = 0; i < n; ++i) { const auto& q = sub[std::min(sub.size() - 1, size_t((i + 0.5) * double(sub.size()) / n))]; S.at.push_back({q[0] - fm.x(), q[1] - fm.y(), 1.0 / (double(n) * double(_mbSub.size()))}); }
    }
    return S;
  }
  std::shared_ptr<const std::vector<float>> findMarks(int side) const {
    Shared& sh = shared();
    std::lock_guard<std::mutex> lk(sh.lock);
    for (auto& d : sh.marksDone) if (d.first == _gm[side].hash) return d.second;
    return nullptr;
  }
  std::shared_ptr<const std::vector<float>> marks(int side) {
    Shared& sh = shared();
    if (auto r = findMarks(side)) return r;
    std::lock_guard<std::mutex> rl(sh.marksRender);
    if (auto r = findMarks(side)) return r;
    if (!_lensError.empty() || aborted()) return nullptr;
    auto out = std::make_shared<std::vector<float>>();
    if (!glg::render(marksSettings(side), *out, [this]() { return aborted(); })) return nullptr;
    std::lock_guard<std::mutex> lk(sh.lock);
    sh.marksDone.insert(sh.marksDone.begin(), {_gm[side].hash, out});
    if (sh.marksDone.size() > 4) sh.marksDone.resize(4);
    return out;
  }

  // the bokeh scratches (gl_scratches.h): as box() (one render a frame, its own cache; motion blur: the average along the path)
  gls::Settings scratchesSettings() const {
    gls::Settings S; const GlassScratches& s = _bs; S.w.b = bodySettings(); S.w.focusMm = 1000.0f * std::max(0.0f, _focus);
    S.amount = std::max(0.0f, std::min(2000.0f, s.amount)); S.cluster = std::max(0.0f, std::min(1.0f, s.cluster)); S.size = std::max(0.1f, std::min(8.0f, s.size)); S.irregular = std::max(0.0f, std::min(1.0f, s.irregular));
    S.depth = std::max(0.0f, std::min(1.0f, s.depth)); S.seed = s.seed;
    return S;
  }
  std::shared_ptr<const std::vector<float>> findScratches() const {
    Shared& sh = shared();
    std::lock_guard<std::mutex> lk(sh.lock);
    for (auto& d : sh.scratchesDone) if (d.first == _bs.hash) return d.second;
    return nullptr;
  }
  std::shared_ptr<const std::vector<float>> scratches() {
    Shared& sh = shared();
    if (auto r = findScratches()) return r;
    std::lock_guard<std::mutex> rl(sh.scratchesRender);
    if (auto r = findScratches()) return r;
    if (!_lensError.empty() || aborted()) return nullptr;
    gls::Settings S = scratchesSettings(); const Format& fm = info_.format();
    std::vector<std::array<double, 2>> at;
    if (_mbPath.size() > 1) for (const auto& q : _mbPath) at.push_back({q[0] - fm.x(), q[1] - fm.y()});
    else at.push_back({S.w.b.lightX, S.w.b.lightY});
    auto out = std::make_shared<std::vector<float>>(size_t(S.w.b.W) * S.w.b.H * 3, 0.0f);
    const float w = 1.0f / float(at.size());
    for (const auto& q : at) {
      S.w.b.lightX = float(q[0]); S.w.b.lightY = float(q[1]); gls::Result R; std::string err;
      if (!gls::render(_lensData, S, R, err, [this]() { return aborted(); })) { if (!aborted()) error("GhostLight glass scratches: %s", err.c_str()); return nullptr; }
      if (R.rgb.size() == out->size()) for (size_t k = 0; k < out->size(); ++k) (*out)[k] += w * R.rgb[k];
    }
    std::lock_guard<std::mutex> lk(sh.lock);
    sh.scratchesDone.insert(sh.scratchesDone.begin(), {_bs.hash, out});
    if (sh.scratchesDone.size() > 2) sh.scratchesDone.resize(2);
    return out;
  }

  // this frame's flare: rendered once (the first row to arrive does it; the others wait), shared by the node's Ops
  std::shared_ptr<const glc::FrameLayers> flare() {
    Shared& sh = shared();
    auto find = [&]() -> std::shared_ptr<const glc::FrameLayers> {
      std::lock_guard<std::mutex> lk(sh.lock);
      for (auto& d : sh.done) if (d.first == _wantHash) return d.second;
      return nullptr;
    };
    if (auto r = find()) return r;
    std::lock_guard<std::mutex> rl(sh.render);
    if (auto r = find()) return r;                     // another Op (or row) has just rendered it
    if (!_lensError.empty() || aborted()) return nullptr;
    const glc::FrameSettings F = frameSettings();
    std::vector<float> img;
    if (F.mode == 1 && !readSource(img, F.S.W, F.S.H)) return nullptr;
    std::string err;
    auto out = std::make_shared<glc::FrameLayers>();
    if (F.mode == 0 && _mbPath.size() > 1) {           // motion blur: the average of the light's positions over the shutter
      const Format& fm = info_.format();
      const float w = 1.0f / float(_mbPath.size());
      for (size_t i = 0; i < _mbPath.size(); ++i) {
        glc::FrameSettings G = F;
        G.S.lightX = float(_mbPath[i][0] - fm.x()); G.S.lightY = float(_mbPath[i][1] - fm.y());
        G.rings.facets = std::max(24, int(F.rings.facets / std::sqrt(double(_mbPath.size()))));    // (the steps blur together)
        for (const auto& q : _mbSub[i]) G.scatterAt.push_back({q[0] - fm.x(), q[1] - fm.y()});
        glc::FrameLayers one;
        if (!sh.frame.render(_lensData, G, nullptr, one, err, [this]() { return aborted(); })) {
          if (err != "aborted") error("GhostLight: %s", err.c_str());
          return nullptr;
        }
        if (i == 0) { out->W = one.W; out->H = one.H; out->used = one.used; }
        // (layers and light share Nuke's coordinates.) The starburst, grid and veil were drawn all along the slice
        // (scatterAt). Ghosts move up to ~1.3x as fast as the light: a fill a step x1.3 long, so the fastest still join up.
        fillSteps(one.ghosts, one.W, one.H, _mbStep[i][0], _mbStep[i][1], 1.3 * _mbStep[i][2]);
        fillSteps(one.rings, one.W, one.H, _mbStep[i][0], _mbStep[i][1], 1.3 * _mbStep[i][2]);
        out->nLights = std::max(out->nLights, one.nLights);
        auto acc = [&](std::vector<float>& d, const std::vector<float>& s) {
          if (s.empty()) return;
          if (d.empty()) d.assign(s.size(), 0.0f);
          if (d.size() != s.size()) return;
          for (size_t k = 0; k < s.size(); ++k) d[k] += w * s[k];
        };
        acc(out->ghosts, one.ghosts); acc(out->spikes, one.spikes); acc(out->dots, one.dots); acc(out->veil, one.veil); acc(out->source, one.source); acc(out->rings, one.rings);
      }
    } else if (!sh.frame.render(_lensData, F, F.mode == 1 ? &img : nullptr, *out, err, [this]() { return aborted(); })) {
      if (err != "aborted") error("GhostLight: %s", err.c_str());
      return nullptr;
    }
    if (F.gpu && !glc::gpuAvailable(err)) {
      static bool said = false;
      if (!said) { said = true; warning("GhostLight renders on the CPU: %s", err.c_str()); }
    }
    std::lock_guard<std::mutex> lk(sh.lock);
    sh.done.insert(sh.done.begin(), {_wantHash, out});
    if (sh.done.size() > 2) sh.done.resize(2);         // the viewer's frame and one more
    return out;
  }

  void engine(int y, int x, int r, ChannelMask channels, Row& row) override {
    ChannelSet in(channels);
    for (auto& l : _layerCh) for (Channel z : l) if (z != Chan_Black) in -= z;
    // the body flare renders on the CPU while the ghosts render (on the GPU); both before this row is fetched
    std::shared_ptr<const std::vector<float>> bd;
    std::future<std::shared_ptr<const std::vector<float>>> bodyJob;
    if (bodyOn() && !(bd = findBody())) bodyJob = std::async(std::launch::async, [this]() { return body(); });
    std::shared_ptr<const std::vector<float>> bx;                   // ... and the matte box flare
    std::future<std::shared_ptr<const std::vector<float>>> boxJob;
    if (boxOn() && !(bx = findBox())) boxJob = std::async(std::launch::async, [this]() { return box(); });
    std::shared_ptr<const std::vector<float>> gm[2], bs;            // ... and the glass marks (front, rear) and scratches
    std::future<std::shared_ptr<const std::vector<float>>> marksJob, scratchesJob;
    for (int i = 0; i < 2; ++i) if (marksOn(i)) gm[i] = findMarks(i);
    if (scratchesOn() && !(bs = findScratches())) scratchesJob = std::async(std::launch::async, [this]() { return scratches(); });
    if ((marksOn(0) && !gm[0]) || (marksOn(1) && !gm[1])) marksJob = std::async(std::launch::async, [this, &gm]() { for (int i = 0; i < 2; ++i) if (marksOn(i) && !gm[i]) gm[i] = marks(i); return gm[0]; });
    std::shared_ptr<const LoopImages> lp[3];                        // ... and so do the bevel's ring, the metal's loops and the Lip Ring
    std::future<void> loopJob;
    const bool need[3] = {bevelOn(), loopsOn(), lipOn()};
    bool missing = false;
    for (int i = 0; i < 3; ++i) if (need[i] && !(lp[i] = findLoops(i))) missing = true;
    if (missing) loopJob = std::async(std::launch::async, [&]() { for (int i = 0; i < 3; ++i) if (need[i] && !lp[i]) lp[i] = loops(i); });
    const std::shared_ptr<const glc::FrameLayers> fl = flare();     // before this row is fetched: it may read the whole source
    if (bodyJob.valid()) bd = bodyJob.get();
    if (boxJob.valid()) bx = boxJob.get();
    if (marksJob.valid()) marksJob.wait();
    if (scratchesJob.valid()) bs = scratchesJob.get();
    if (loopJob.valid()) loopJob.get();
    const bool ok = bool(fl);
    row.get(input0(), y, x, r, in);
    if (aborted()) return;
    static const glc::FrameLayers none;
    const glc::FrameLayers& O = ok ? *fl : none;
    const Format& f = info_.format();
    const int fy = y - f.y(), W = O.W, H = O.H;
    static const std::vector<float> noBody;
    const std::vector<float>* L[kLayers] = {&O.ghosts, &O.spikes, &O.dots, &O.veil, &O.source, bd ? bd.get() : &noBody, &O.rings,
                                            lp[0] ? &lp[0]->loops : &noBody, lp[0] ? &lp[0]->glow : &noBody, lp[1] ? &lp[1]->loops : &noBody, lp[1] ? &lp[1]->glow : &noBody,
                                            lp[2] ? &lp[2]->loops : &noBody, bx ? bx.get() : &noBody, gm[0] ? gm[0].get() : &noBody, bs ? bs.get() : &noBody,
                                            gm[1] ? gm[1].get() : &noBody};
    const float ex = float(std::pow(2.0, double(_exposure)));
    auto sg = [&](int e, float g) { return shown(e) ? ex * g : 0.0f; };          // the soloed elements, or else the checked ones
    const float gain[kLayers] = {sg(eGhosts, _ghostGain), sg(eStarburst, _sc.spikeGain), sg(eDots, _sc.dotGain), sg(eVeil, _sc.veilGain), ex,
                                 sg(eBody, _bodyGain), sg(eRings, _ring.gain), sg(eBevel, _bevelGain), sg(eBevelSoft, _bevelSoftGain),
                                 sg(eLoops, _loopGain), sg(eLoopsSoft, _loopsSoftGain), sg(eLip, _lipGain), sg(eBox, _boxGain), sg(eMarks, _gm[0].gain), sg(eScratches, _bs.gain),
                                 sg(eMarksRear, _gm[1].gain)};
    // the soft whites' tool marks, dissolved in (glow + m x marks): a change of m renders nothing
    const std::vector<float>* Mk[kLayers] = {}; float mk[kLayers] = {};
    if (lp[0]) { Mk[8] = &lp[0]->marks; mk[8] = std::min(1.0f, std::max(0.0f, _bevelSoftMarks)); }
    if (lp[1]) { Mk[10] = &lp[1]->marks; mk[10] = std::min(1.0f, std::max(0.0f, _loopsSoftMarks)); }
    foreach (z, channels) {
      int layer = -1, ci = -1;
      for (int i = 0; i < kLayers; ++i) for (int c = 0; c < 3; ++c) if (_layerCh[i][c] == z && z != Chan_Black) { layer = i; ci = c; }
      if (layer < 0) {
        ci = z == Chan_Red ? 0 : z == Chan_Green ? 1 : z == Chan_Blue ? 2 : -1;
        if (ci < 0 && !(z == Chan_Alpha && _output != 0)) continue;
      }
      // writable() may hand out a NEW buffer (the input's row can be a cached, shared one): copy what is kept
      const float* plate = _output == 0 && layer < 0 ? row[z] + x : nullptr;
      float* o = row.writable(z) + x;
      if (!plate) std::fill(o, o + (r - x), 0.0f);      // flare only / sources (alpha 0), and the layers
      else if (plate != o) std::memmove(o, plate, size_t(r - x) * sizeof(float));
      if (ci < 0 || !ok || fy < 0 || fy >= H) continue;
      const int x0 = std::max(x, f.x()), x1 = std::min(r, f.x() + W);
      auto add = [&](int i) {
        const std::vector<float>& a = *L[i];
        if (a.size() != size_t(W) * H * 3 || gain[i] == 0) return;
        const float* src = &a[(size_t(fy) * W + (x0 - f.x())) * 3 + ci]; const float g = gain[i];
        for (int X = x0; X < x1; ++X, src += 3) o[X - x] += g * *src;
        if (Mk[i] && mk[i] > 0.0f && Mk[i]->size() == a.size()) {
          const float* m2 = &(*Mk[i])[(size_t(fy) * W + (x0 - f.x())) * 3 + ci]; const float g2 = g * mk[i];
          for (int X = x0; X < x1; ++X, m2 += 3) o[X - x] += g2 * *m2;
        }
      };
      if (x0 >= x1) continue;
      if (layer >= 0) add(layer);
      else if (_output == 2) add(4);
      else { for (int i = 0; i < 4; ++i) add(i); for (int i = 5; i < kLayers; ++i) add(i); }
    }
  }

  static const Description d;
  std::string _pairName[kPairs];

#ifdef GL_TEST
  // tests/ndk_test.cpp only (a test build): without a Nuke node there are no knob objects
  bool setGlass(const std::string& n, double v) {        // the Scratches tab's knobs
    const float x = float(v);
    for (int i = 0; i < 2; ++i) {
      GlassMarks& m = _gm[i]; GlassScratches& s = _bs; const std::string a = i ? "rear_marks" : "marks", b = "bokeh";
      if (n == (i ? "rear_marks" : "glass_marks")) { m.on = v != 0; return true; }
      if (n == "bokeh_scratches") { s.on = v != 0; return true; }
      const std::pair<std::string, float*> F[] = {{a + "_gain", &m.gain}, {a + "_length", &m.length}, {a + "_width", &m.width}, {a + "_curve", &m.curve}, {a + "_wipe", &m.wipe}, {a + "_rotate", &m.rot},
                                                  {b + "_gain", &s.gain}, {b + "_amount", &s.amount}, {b + "_cluster", &s.cluster}, {b + "_size", &s.size}, {b + "_irregular", &s.irregular}, {b + "_depth", &s.depth}};
      for (const auto& q : F) if (n == q.first) { *q.second = x; return true; }
      const std::pair<std::string, int*> I[] = {{a + "_count", &m.count}, {a + "_seed", &m.seed}, {b + "_seed", &s.seed}};
      for (const auto& q : I) if (n == q.first) { *q.second = int(v); return true; }
    }
    return false;
  }
  void setForTest(const char* k, double v) {
    const std::string n = k;
    for (int i = 0; i < 3 * kLayers; ++i) _layerCh[i / 3][i % 3] = Channel(20 + i);      // no layer names outside Nuke
    if (n == "lens") _lens = int(v); else if (n == "fstop") _fstop = float(v); else if (n == "focus_distance") _focus = float(v);
    else if (n == "hood") _hood = int(v); else if (n == "hood_depth") _hoodDepth = float(v); else if (n == "hood_clearance") _hoodClear = float(v);
    else if (n == "blades") _blades = int(v);
    else if (n == "lightX") _light[0] = v; else if (n == "lightY") _light[1] = v; else if (n == "output") _output = int(v);
    else if (n == "motion_blur") _motionBlur = v != 0; else if (n == "mb_dx") _mbTest[0] = v; else if (n == "mb_dy") _mbTest[1] = v;
    else if (n == "mb_rot") _mbRot = v;
    else if (n == "light_size") _lightSize = float(v); else if (n == "wavelengths") _wave = int(v); else if (n == "rays") _rays = int(v);
    else if (n == "coating") _coatPreset = int(v); else if (n == "coating_seed") _coatSeed = int(v);
    else if (n == "exposure") _exposure = float(v); else if (n == "ghost_gain") _ghostGain = float(v); else if (n == "spike_gain") _sc.spikeGain = float(v);
    else if (n == "dot_gain") _sc.dotGain = float(v); else if (n == "veil_gain_x") _sc.veilGain *= float(v); else if (n == "source") _source = int(v); else if (n == "threshold") _threshold = float(v);
    else if (n == "per_pixel") _perPixel = int(v); else if (n == "anchors") _anchors = int(v);
    else if (n == "max_sources") _maxSources = int(v); else if (n == "spikes") _sc.spikes = v != 0; else if (n == "dots") _sc.dots = v != 0;
    else if (n == "veil") _sc.veil = v != 0; else if (n == "ghosts_on") _ghostsOn = v != 0; else if (n == "layers") _layers = v != 0;
    else if (n == "sb_dust") _st.marks.dust = float(v); else if (n == "sb_scratches") _st.marks.scratches = float(v); else if (n == "sb_smear") _st.marks.smear = float(v);
    else if (n == "sb_hairs") _st.marks.hairs = float(v); else if (n == "sb_seed") _stSeed = int(v); else if (n == "sb_strokes") _st.strokes = float(v);
    else if (n == "sb_crack") _st.crack = float(v); else if (n == "sb_rotate") _st.rotDeg = float(v);
    else if (n == "spike_size") _sc.spikeScale = float(v);
    else if (n == "aperture_rings") _ring.on = v != 0; else if (n == "ring_gain") _ring.gain = float(v); else if (n == "ring_metal") _ring.finish = int(v);
    else if (n == "ring_wear") _ring.wear = float(v); else if (n == "ring_seed") _ring.seed = int(v);
    else if (n == "body_flare") _body = v != 0; else if (n == "body_gain") _bodyGain = float(v); else if (n == "sensor_height") _sensorH = float(v);
    else if (n == "finish") _finish = int(v); else if (n == "texture") _texture = float(v); else if (n == "roughness") _roughness = float(v); else if (n == "cool_warm") _cast = float(v);
    else if (n == "tool_marks") _marks = float(v); else if (n == "mark_pitch") _markPitch = float(v); else if (n == "mark_angle") _markAngle = float(v);
    else if (n == "mark_irregularity") _markIrregular = float(v); else if (n == "ir_cut") _ir = int(v); else if (n == "shutter_frame") _shutter = v != 0;
    else if (n == "bevel_ring") _bevel = v != 0; else if (n == "bevel_gain") _bevelGain = float(v); else if (n == "bevel_marks") _bevelMarks = int(v); else if (n == "bevel_angle") _bevelDeg = float(v);
    else if (n == "metal_loops") _loops = v != 0; else if (n == "loops_gain") _loopGain = float(v); else if (n == "loops_metal") _loopMetal = int(v);
    else if (n == "loops_satin") _loopSatin = float(v); else if (n == "loops_marks") _loopMarks = float(v); else if (n == "loops_streaks") _loopStreaks = float(v); else if (n == "loops_seed") _loopSeed = int(v);
    else if (n.size() > 5 && n.compare(n.size() - 5, 5, "_solo") == 0) { for (int e = 0; e < kElements; ++e) if (n == kElementSolo[e]) _solo[e] = v != 0; }
    else if (n == "bevel_soft") _bevelSoft = v != 0; else if (n == "bevel_soft_gain") _bevelSoftGain = float(v);
    else if (n == "bevel_soft_marks") _bevelSoftMarks = float(v); else if (n == "loops_soft_marks") _loopsSoftMarks = float(v);
    else if (n == "box_flare") _box = v != 0; else if (n == "box_gain") _boxGain = float(v); else if (n == "box_kind") _boxKind = int(v);
    else if (n == "box_reach") _boxReach = float(v); else if (n == "box_depth") _boxDepth = float(v); else if (n == "box_flags") _boxFlags = float(v); else if (n == "box_open") _boxOpen = float(v);
    else if (n == "box_finish") _boxFinish = int(v); else if (n == "box_rays") _boxRays = float(v); else if (n == "box_denoise") _boxSmooth = float(v);
    else if (n == "box_marks") _boxMarks = float(v); else if (n == "box_streaks") _boxStreaks = float(v); else if (n == "box_seed") _boxSeed = int(v);
    else if (setGlass(n, v)) {}
    else if (n == "lip_ring") _lip = v != 0; else if (n == "lip_gain") _lipGain = float(v); else if (n == "lip_size") _lipSize = float(v);
    else if (n == "loops_soft") _loopsSoft = v != 0; else if (n == "loops_soft_gain") _loopsSoftGain = float(v); else if (n == "barrel_rays") _barrelRays = float(v); else if (n == "barrel_denoise") _barrelSmooth = float(v);
    else if (n == "body_rays") _bodyRays = int(v); else if (n == "body_denoise") _bodySmooth = float(v);
    else if (n == "hood") _hood = int(v); else if (n == "hood_depth") _hoodDepth = float(v); else if (n == "hood_clearance") _hoodClear = float(v);
    else if (n == "device") _device = int(v); else if (n == "curve") _curve = float(v); else if (n == "wear") _wear = float(v); else if (n == "dust") _ap.dust = float(v); else if (n == "onion") _ap.onion = float(v); else if (n == "ringing") _ap.ringing = float(v); else if (n == "preview") _preview = int(v); else if (n.rfind("pair_", 0) == 0) _pair[std::atoi(k + 5)] = v != 0;
  }
  // every knob by name (the knob review reel, tests/knob_reel.cpp, 2026-12-17): knobs() run as Nuke runs it to store values,
  // with a closure that only notes where the named knob keeps its value
  struct KnobFinder : Knob_Closure {
    std::string want; void* p = nullptr; StoreType t = Custom;
    KnobFinder() : Knob_Closure(false) {}
    Knob* call(int, StoreType dt, void* ptr, const char* name, const char*, const void*) override {
      if (!p && name && ptr && want == name) { p = ptr; t = dt; }
      return nullptr;
    }
  };
  int setAnyForTest(const char* k, int i, double v) {
    for (int c = 0; c < 3 * kLayers; ++c) _layerCh[c / 3][c % 3] = Channel(20 + c);      // no layer names outside Nuke
    KnobFinder f; f.want = k; knobs(f);
    if (!f.p) return 0;
    switch (f.t) {
      case FloatPtr: static_cast<float*>(f.p)[i] = float(v); break;
      case DoublePtr: static_cast<double*>(f.p)[i] = v; break;
      case IntPtr: static_cast<int*>(f.p)[i] = int(v); break;
      case BoolPtr: static_cast<bool*>(f.p)[i] = v != 0; break;
      default: return -1;
    }
    return 1;
  }
  int getAnyForTest(const char* k, int i, double* v) {
    KnobFinder f; f.want = k; knobs(f);
    if (!f.p) return 0;
    switch (f.t) {
      case FloatPtr: *v = static_cast<float*>(f.p)[i]; break;
      case DoublePtr: *v = static_cast<double*>(f.p)[i]; break;
      case IntPtr: *v = static_cast<int*>(f.p)[i]; break;
      case BoolPtr: *v = static_cast<bool*>(f.p)[i] ? 1 : 0; break;
      default: return -1;
    }
    return 1;
  }
  glc::FrameSettings settingsForTest() const { return frameSettings(); }
  bf::Settings bodySettingsForTest() const { return bodySettings(); }
  gll::Settings loopSettingsForTest(int i) const { return loopSettings(i); }
  int pathForTest(double* xy, int max) const {
    int n = 0;
    for (const auto& p : _mbPath) if (n < max) { xy[2 * n] = p[0]; xy[2 * n + 1] = p[1]; ++n; }
    return n;
  }
#endif
};

#ifdef GL_TEST
extern "C" void ghostlight_test_set(Op* op, const char* k, double v) { static_cast<GhostLight*>(op)->setForTest(k, v); }
extern "C" int ghostlight_test_set_any(Op* op, const char* k, int i, double v) { return static_cast<GhostLight*>(op)->setAnyForTest(k, i, v); }
extern "C" int ghostlight_test_get_any(Op* op, const char* k, int i, double* v) { return static_cast<GhostLight*>(op)->getAnyForTest(k, i, v); }
extern "C" void ghostlight_test_settings(Op* op, glc::FrameSettings* out) { *out = static_cast<GhostLight*>(op)->settingsForTest(); }
// kind: 1 the bevel's (Soviet ring), 0 the metal's (loops), 2 the Lip Ring
extern "C" void ghostlight_test_loop_settings(Op* op, int kind, gll::Settings* out) { *out = static_cast<GhostLight*>(op)->loopSettingsForTest(kind == 1 ? 0 : kind == 2 ? 2 : 1); }
extern "C" void ghostlight_test_body_settings(Op* op, bf::Settings* out) { *out = static_cast<GhostLight*>(op)->bodySettingsForTest(); }
extern "C" int ghostlight_test_path(Op* op, double* xy, int max) { return static_cast<GhostLight*>(op)->pathForTest(xy, max); }
#endif

static Iop* build(Node* node) { return new GhostLight(node); }
const Op::Description GhostLight::d(CLASS, "Filter/GhostLight", build);
