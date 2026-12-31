// Viewer commands: which layer is shown, the extra passes, exposure, Solo and
// Off, the light's shape, System Properties' settings, and frame.dump for the
// Python parity check. They go through the command registry, so the toolbar,
// the panels and --script reach the same code.
#include "app_window.h"

#include <algorithm>
#include <cmath>

namespace gl {

namespace {

constexpr float kGainMin = -20.0f;  // the old Designer's exposure range
constexpr float kGainMax = 90.0f;

std::optional<design::FlareLayer> layerFromName(const std::string& s) {
    using design::FlareLayer;
    if (s == "all" || s == "rgba") return FlareLayer::All;
    if (s == "ghosts") return FlareLayer::Ghosts;
    if (s == "starburst") return FlareLayer::Starburst;
    if (s == "veil") return FlareLayer::Veil;
    if (s == "gate") return FlareLayer::Gate;
    return std::nullopt;
}

std::optional<design::SourceShape> shapeFromName(const std::string& s) {
    using design::SourceShape;
    if (s == "point") return SourceShape::Point;
    if (s == "circle") return SourceShape::Circle;
    if (s == "rect" || s == "rectangle") return SourceShape::Rect;
    if (s == "square") return SourceShape::Square;
    if (s == "polygon") return SourceShape::Polygon;
    return std::nullopt;
}

// Adds or removes `g`: {"on": bool} sets it, no "on" toggles it.
void setMember(std::vector<design::GhostId>& list, const design::GhostId& g,
               const nlohmann::json& args) {
    const auto it = std::find(list.begin(), list.end(), g);
    const bool has = it != list.end();
    const bool want = args.contains("on") ? args["on"].get<bool>() : !has;
    if (want && !has) list.push_back(g);
    if (!want && has) list.erase(it);
}

std::filesystem::path pathArg(const nlohmann::json& args) {
    const std::string s = args.value("path", std::string());
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

}  // namespace

std::optional<design::GhostId> AppWindow::ghostFromArgs(const nlohmann::json& args) const {
    const LensPtr lens = this->lens();
    if (!lens) return std::nullopt;
    const auto& ids = lens->system->surface_ids;
    if (args.contains("a") && args.contains("b")) {
        const std::string a = args["a"], b = args["b"];
        const auto ia = std::find(ids.begin(), ids.end(), a);
        const auto ib = std::find(ids.begin(), ids.end(), b);
        if (ia == ids.end() || ib == ids.end() || ia == ib) return std::nullopt;
        return ia < ib ? design::GhostId{a, b} : design::GhostId{b, a};
    }
    if (args.contains("rank")) {
        const auto ctx = flare_->context();
        const size_t k = args["rank"].get<size_t>();
        if (!ctx || k >= ctx->ghosts.size()) return std::nullopt;
        return design::GhostId{ctx->ghosts[k].idA, ctx->ghosts[k].idB};
    }
    const std::string label = args.value("label", std::string());
    const auto dash = label.find('-');
    if (dash == std::string::npos) return std::nullopt;
    const int a = std::stoi(label.substr(0, dash)) - 1;
    const int b = std::stoi(label.substr(dash + 1)) - 1;
    if (a < 0 || b <= a || b >= static_cast<int>(ids.size())) return std::nullopt;
    return design::GhostId{ids[a], ids[b]};
}

void AppWindow::registerViewerCommands() {
    commands_.add({"view.layer",
                   "Show layer",
                   "",
                   [this](const nlohmann::json& a) {
                       if (auto l = layerFromName(a.value("layer", std::string())))
                           session_.view.layer = *l;
                   },
                   {}});
    // {"pass": "starburst" | "veil" | "gate", "on": bool}; no "on" toggles.
    commands_.add({"view.pass",
                   "Switch a pass on or off",
                   "",
                   [this](const nlohmann::json& a) {
                       const std::string p = a.value("pass", std::string());
                       bool* flag = p == "starburst" ? &session_.system.render.starburst.on
                                    : p == "veil"    ? &session_.system.render.veil.on
                                    : p == "gate"    ? &session_.system.render.edge.on
                                                     : nullptr;
                       if (!flag) return;
                       *flag = a.contains("on") ? a["on"].get<bool>() : !*flag;
                   },
                   {}});
    commands_.add({"view.autoExpose", "Auto exposure", "",
                   [this](const nlohmann::json&) {
                       session_.gainStops = 0.0f;
                       flare_->autoExpose();
                   },
                   [this] { return flare_->lastFrame() != nullptr; }});
    commands_.add({"view.resetExposure",
                   "Reset exposure",
                   "",
                   [this](const nlohmann::json&) { session_.gainStops = 0.0f; },
                   {}});
    commands_.add({"view.gain",
                   "Set gain",
                   "",
                   [this](const nlohmann::json& a) {
                       session_.gainStops =
                           std::clamp(a.value("stops", session_.gainStops), kGainMin, kGainMax);
                   },
                   {}});

    // {"on": bool}; no "on" toggles. "peak": a fixed peak in nits instead of
    // the display's own, for scripts (then a display without HDR will do).
    commands_.add({"view.hdr", "HDR", "",
                   [this](const nlohmann::json& a) {
                       settings_.hdr = a.contains("on") ? a["on"].get<bool>() : !settings_.hdr;
                       hdrFixedPeak_ = a.value("peak", 0.0f);
                   },
                   [this] { return hdr_ != nullptr; }});

    commands_.add({"ghost.solo",
                   "Solo ghost",
                   "",
                   [this](const nlohmann::json& a) {
                       if (auto g = ghostFromArgs(a)) setMember(session_.soloGhosts, *g, a);
                   },
                   {}});
    commands_.add({"ghost.off",
                   "Turn ghost off",
                   "",
                   [this](const nlohmann::json& a) {
                       if (auto g = ghostFromArgs(a)) setMember(session_.offGhosts, *g, a);
                   },
                   {}});
    // Solo every visible ghost that bounces off a surface, or off any surface
    // of a lens: {"surface": uuid} or {"element": uuid}. Replaces the Solo set.
    commands_.add({"ghost.soloOn", "Solo ghosts on", "",
                   [this](const nlohmann::json& a) {
                       const LensPtr lens = this->lens();
                       const auto ctx = flare_->context();
                       if (!lens || !ctx) return;
                       std::vector<std::string> ids;
                       if (a.contains("surface")) ids.push_back(a["surface"].get<std::string>());
                       if (a.contains("element")) {
                           const int e = lens->elementIndex(a["element"].get<std::string>());
                           if (e >= 0) ids = (*lens->elements)[e].surfaceIds;
                       }
                       const auto touches = [&](const std::string& id) {
                           return std::find(ids.begin(), ids.end(), id) != ids.end();
                       };
                       session_.soloGhosts.clear();
                       for (const auto& g : ctx->ghosts)
                           if (touches(g.idA) || touches(g.idB))
                               session_.soloGhosts.push_back({g.idA, g.idB});
                   },
                   [this] { return flare_->context() != nullptr; }});
    commands_.add({"ghost.showAll", "Show all ghosts", "",
                   [this](const nlohmann::json&) {
                       session_.soloGhosts.clear();
                       session_.offGhosts.clear();
                   },
                   [this] { return !session_.soloGhosts.empty() || !session_.offGhosts.empty(); }});

    // Any of {"shape", "width", "height", "rotation", "sides", "samples",
    // "stops"}; sizes in degrees, clamped to the old panel's ranges.
    commands_.add({"source.set",
                   "Set light source",
                   "",
                   [this](const nlohmann::json& a) {
                       auto& s = session_.system.render.source;
                       if (auto sh = shapeFromName(a.value("shape", std::string()))) s.shape = *sh;
                       s.widthDeg =
                           std::clamp(a.value("width", s.widthDeg), design::kSourceSizeMinDeg,
                                      design::kSourceSizeMaxDeg);
                       s.heightDeg =
                           std::clamp(a.value("height", s.heightDeg), design::kSourceSizeMinDeg,
                                      design::kSourceSizeMaxDeg);
                       s.rotationDeg = std::fmod(a.value("rotation", s.rotationDeg), 360.0f);
                       s.sides = std::clamp(a.value("sides", s.sides), design::kSourceSidesMin,
                                            design::kSourceSidesMax);
                       s.samples = std::clamp(a.value("samples", s.samples),
                                              design::kSourceSamplesMin, design::kSourceSamplesMax);
                       session_.system.render.sourceStops =
                           a.value("stops", session_.system.render.sourceStops);
                   },
                   {}});

    // System Properties. {"setting": "render.matte_box.depth_mm", "value": 90};
    // values are clamped to their ranges, and a bad path or type changes
    // nothing and says why.
    commands_.add({"system.set",
                   "Set a system setting",
                   "",
                   [this](const nlohmann::json& a) {
                       std::string why;
                       if (!design::setSetting(session_.system, a.value("setting", std::string()),
                                               a.value("value", nlohmann::json()), &why))
                           notify("Setting not changed: " + why);
                   },
                   {}});
    // Brings a System Properties tab to the front: {"name": "Matte box"}.
    commands_.add({"system.tab",
                   "Show a System Properties tab",
                   "",
                   [this](const nlohmann::json& a) {
                       session_.view.systemTab = a.value("name", std::string());
                       focusPanels_.push_back("System Properties");
                   },
                   {}});
    commands_.add({"system.reset",
                   "Reset System Properties",
                   "",
                   [this](const nlohmann::json&) { session_.system = {}; },
                   {}});
    // {"kind": "sensor", "name": "Super 35"} or {"kind": "quality", "name": "high"}.
    commands_.add({"system.preset",
                   "Apply a preset",
                   "",
                   [this](const nlohmann::json& a) {
                       const std::string kind = a.value("kind", std::string());
                       const std::string name = a.value("name", std::string());
                       bool ok = false;
                       if (kind == "sensor")
                           ok = design::applySensorPreset(session_.system.sensor, name);
                       if (kind == "quality")
                           ok = design::setSetting(session_.system, "render.quality.preset", name);
                       if (!ok) notify("No " + kind + " preset \"" + name + "\"");
                   },
                   {}});

    // Writes the last settled frame for tools/compare_frame.py.
    commands_.add({"frame.dump", "Dump frame", "",
                   [this](const nlohmann::json& a) {
                       std::string why;
                       if (flare_->dumpFrame(pathArg(a), why))
                           ++framesDumped_;
                       else
                           notify("Frame not written: " + why);
                   },
                   [this] { return flare_ != nullptr; }});
}

}  // namespace gl
