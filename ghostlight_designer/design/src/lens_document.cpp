#include "gl/design/lens_document.h"

#include "optical_system.h"

namespace gl::design {

namespace {

constexpr size_t kMaxUndo = 200;

std::string lensName(const Json& doc, const std::filesystem::path& path) {
    std::string name;
    const auto meta = doc.find("metadata");
    if (meta != doc.end() && meta->is_object()) name = meta->value("name", std::string());
    if (name.empty() && !path.empty()) name = path.stem().string();
    if (name.empty()) name = "Untitled lens";
    return name;
}

}  // namespace

std::optional<LensDocument::State> LensDocument::commit(Json doc, std::string* error) {
    auto system = loadSystem(doc, error);
    if (!system) return std::nullopt;
    auto layout = readLayout(doc, *system);
    if (!layout) {
        if (error) *error = "The lens's elements don't match its surfaces";
        return std::nullopt;
    }
    State s;
    s.json = std::make_shared<const Json>(std::move(doc));
    s.system = std::make_shared<const OpticalSystem>(std::move(*system));
    s.layout = std::make_shared<const LensLayout>(std::move(*layout));
    return s;
}

std::optional<LensDocument> LensDocument::fromJson(Json doc, std::filesystem::path path,
                                                   std::string* error) {
    auto state = commit(std::move(doc), error);
    if (!state) return std::nullopt;
    LensDocument d;
    d.state_ = *state;
    d.saved_ = state->json;  // nothing to lose yet, saved or not

    auto snap = std::make_shared<LensSnapshot>();
    snap->revision = 0;
    snap->path = std::move(path);
    snap->original = state->system;
    d.snapshot_ = std::move(snap);
    d.publish(*state);
    return d;
}

std::optional<LensDocument> LensDocument::open(const std::filesystem::path& path,
                                               std::string* error) {
    auto doc = readLensFile(path, error);
    if (!doc) return std::nullopt;
    return fromJson(std::move(*doc), path, error);
}

LensDocument LensDocument::create(const std::string& name) {
    std::string error;
    auto d = fromJson(newLens(name), {}, &error);
    // The template always loads; a failure here is a bug, not user input.
    if (!d) throw std::runtime_error("New lens template failed to load: " + error);
    return std::move(*d);
}

bool LensDocument::save(const std::filesystem::path& path, std::string* error) {
    if (!writeLensFile(*state_.json, path, error)) return false;
    saved_ = state_.json;
    auto snap = std::make_shared<LensSnapshot>(*snapshot_);
    snap->path = path;
    snap->name = lensName(*state_.json, path);
    snapshot_ = std::move(snap);  // same revision: nothing about the lens changed
    return true;
}

void LensDocument::publish(const State& state, bool jsonCurrent) {
    auto snap = std::make_shared<LensSnapshot>(*snapshot_);
    snap->revision = nextRevision();  // never shared with another document's
    snap->system = state.system;
    snap->layout = state.layout;
    snap->elements =
        std::shared_ptr<const std::vector<ElementInfo>>(state.layout, &state.layout->elements);
    if (jsonCurrent) {
        snap->json = state.json;
        snap->name = lensName(*state.json, snap->path);
    }
    snapshot_ = std::move(snap);
}

void LensDocument::pushUndo(std::string label, State before) {
    undo_.push_back({std::move(label), std::move(before)});
    if (undo_.size() > kMaxUndo) undo_.erase(undo_.begin());
    redo_.clear();
}

bool LensDocument::apply(const std::string& label, const LensDelta& delta) {
    return applyJson(label, [&](Json& doc) { return applyDelta(doc, delta); });
}

bool LensDocument::apply(const std::string& label, const StructuralEdit& edit, std::string* error) {
    return applyJson(
        label, [&](Json& doc) { return applyStructural(doc, edit, error); }, error);
}

bool LensDocument::applyJson(const std::string& label, const std::function<bool(Json&)>& change,
                             std::string* error) {
    if (gesture_) return false;
    Json doc = *state_.json;
    if (!change(doc)) return false;
    auto next = commit(std::move(doc), error);
    if (!next) return false;
    pushUndo(label, state_);
    state_ = *next;
    publish(state_);
    return true;
}

void LensDocument::beginGesture(std::string label) {
    gesture_ = Gesture{std::move(label), state_, {}, false};
}

bool LensDocument::updateGesture(const LensDelta& delta) {
    if (!gesture_) return false;
    OpticalSystem system = *gesture_->base.system;
    LensLayout layout = *gesture_->base.layout;
    if (!applyDelta(system, layout, delta)) return false;
    gesture_->delta = delta;
    gesture_->changed = true;
    State dragged;
    dragged.json = gesture_->base.json;
    dragged.system = std::make_shared<const OpticalSystem>(std::move(system));
    dragged.layout = std::make_shared<const LensLayout>(std::move(layout));
    publish(dragged, false);
    return true;
}

void LensDocument::endGesture(bool commitIt) {
    if (!gesture_) return;
    Gesture g = std::move(*gesture_);
    gesture_.reset();
    if (!g.changed) return;
    std::optional<State> next;
    if (commitIt) {
        Json doc = *g.base.json;
        if (applyDelta(doc, g.delta)) next = commit(std::move(doc), nullptr);
    }
    if (!next) {
        publish(g.base);  // cancelled, or the commit path refused it
        return;
    }
    pushUndo(std::move(g.label), g.base);
    state_ = *next;
    publish(state_);
}

bool LensDocument::undo() {
    if (gesture_ || undo_.empty()) return false;
    Step step = std::move(undo_.back());
    undo_.pop_back();
    redo_.push_back({step.label, state_});
    state_ = std::move(step.state);
    publish(state_);
    return true;
}

bool LensDocument::redo() {
    if (gesture_ || redo_.empty()) return false;
    Step step = std::move(redo_.back());
    redo_.pop_back();
    undo_.push_back({step.label, state_});
    state_ = std::move(step.state);
    publish(state_);
    return true;
}

const std::string& LensDocument::undoLabel() const {
    static const std::string none;
    return undo_.empty() ? none : undo_.back().label;
}

const std::string& LensDocument::redoLabel() const {
    static const std::string none;
    return redo_.empty() ? none : redo_.back().label;
}

}  // namespace gl::design
