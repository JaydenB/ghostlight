#include "gl/design/lens_document.h"

#include "nlohmann/json.hpp"
#include "optical_system.h"

#include <fstream>

namespace gl::design {

namespace {

constexpr size_t kMaxUndo = 200;

std::optional<std::vector<ElementInfo>> readElements(const nlohmann::json& doc,
                                                     const OpticalSystem& system) {
    std::vector<ElementInfo> out;
    int next = 0;
    for (const auto& el : doc.value("optical_system", nlohmann::json::array())) {
        if (el.value("type", std::string()) != "element") continue;
        ElementInfo info;
        info.id = el.value("id", std::string());
        info.name = el.value("name", std::string());
        info.firstSurface = next;
        for (const auto& s : el.value("surfaces", nlohmann::json::array())) {
            info.surfaceIds.push_back(s.value("id", std::string()));
            if (s.value("is_stop", false)) info.isStop = true;
        }
        for (const auto& m : el.value("materials", nlohmann::json::array()))
            if (m.contains("glass")) info.hasGlass = true;
        next += static_cast<int>(info.surfaceIds.size());
        out.push_back(std::move(info));
    }
    // The loader emits surfaces in authored order; check that we agree.
    if (next != static_cast<int>(system.surfaces.size())) return std::nullopt;
    for (const auto& e : out)
        for (size_t k = 0; k < e.surfaceIds.size(); ++k)
            if (system.surface_ids[e.firstSurface + k] != e.surfaceIds[k]) return std::nullopt;
    return out;
}

}  // namespace

std::optional<LensDocument> LensDocument::open(const std::filesystem::path& path) {
    auto system = std::make_shared<OpticalSystem>();
    if (!system->load(path.string().c_str()) || system->surfaces.empty()) return std::nullopt;

    nlohmann::json doc;
    try {
        std::ifstream in(path);
        in >> doc;
    } catch (const std::exception&) {
        return std::nullopt;
    }
    auto elements = readElements(doc, *system);
    if (!elements) return std::nullopt;

    auto snap = std::make_shared<LensSnapshot>();
    snap->revision = 1;
    snap->path = path;
    snap->name = doc.value("metadata", nlohmann::json::object()).value("name", system->name);
    if (snap->name.empty()) snap->name = path.stem().string();
    snap->original = system;
    snap->system = std::move(system);
    snap->elements = std::make_shared<const std::vector<ElementInfo>>(std::move(*elements));

    LensDocument d;
    d.snapshot_ = std::move(snap);
    return d;
}

void LensDocument::publish(SystemPtr system) {
    auto snap = std::make_shared<LensSnapshot>(*snapshot_);
    snap->revision = snapshot_->revision + 1;
    snap->system = std::move(system);
    snapshot_ = std::move(snap);
}

void LensDocument::pushUndo(std::string label, SystemPtr before) {
    undo_.push_back({std::move(label), std::move(before)});
    if (undo_.size() > kMaxUndo) undo_.erase(undo_.begin());
    redo_.clear();
}

bool LensDocument::apply(const std::string& label, const LensDelta& delta) {
    if (gesture_) return false;
    auto next = std::make_shared<OpticalSystem>(*snapshot_->system);
    if (!applyDelta(*next, *snapshot_->elements, delta)) return false;
    pushUndo(label, snapshot_->system);
    publish(std::move(next));
    return true;
}

void LensDocument::beginGesture(std::string label) {
    gesture_ = Gesture{std::move(label), snapshot_->system, false};
}

bool LensDocument::updateGesture(const LensDelta& delta) {
    if (!gesture_) return false;
    auto next = std::make_shared<OpticalSystem>(*gesture_->base);
    if (!applyDelta(*next, *snapshot_->elements, delta)) return false;
    gesture_->changed = true;
    publish(std::move(next));
    return true;
}

void LensDocument::endGesture(bool commit) {
    if (!gesture_) return;
    Gesture g = std::move(*gesture_);
    gesture_.reset();
    if (!g.changed) return;
    if (commit) {
        pushUndo(std::move(g.label), std::move(g.base));
    } else {
        publish(std::move(g.base));
    }
}

bool LensDocument::undo() {
    if (gesture_ || undo_.empty()) return false;
    Step step = std::move(undo_.back());
    undo_.pop_back();
    redo_.push_back({step.label, snapshot_->system});
    publish(std::move(step.system));
    return true;
}

bool LensDocument::redo() {
    if (gesture_ || redo_.empty()) return false;
    Step step = std::move(redo_.back());
    redo_.pop_back();
    undo_.push_back({step.label, snapshot_->system});
    publish(std::move(step.system));
    return true;
}

const std::string& LensDocument::undoLabel() const {
    static const std::string none;
    return undo_.empty() ? none : undo_.back().label;
}

}  // namespace gl::design
