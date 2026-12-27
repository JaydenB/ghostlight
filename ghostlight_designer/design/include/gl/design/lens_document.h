#pragma once

#include "gl/design/lens_edit.h"
#include "gl/design/lens_snapshot.h"
#include "gl/design/lens_structure.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gl::design {

// The lens being edited. UI thread only; workers read snapshot().
//
// The .lens JSON is the source of truth. Every committed change is made to the
// JSON and loaded through the core (the commit path). While dragging, the
// loaded system is changed directly and its surfaces placed again (the drag
// path); the JSON catches up when the drag ends. Tests check both give the
// same lens.
class LensDocument {
public:
    static std::optional<LensDocument> open(const std::filesystem::path& path,
                                            std::string* error = nullptr);
    static std::optional<LensDocument> fromJson(Json doc, std::filesystem::path path = {},
                                                std::string* error = nullptr);
    // A new lens holding only an iris.
    static LensDocument create(const std::string& name = "Untitled lens");

    // Writes the JSON. On success the document takes this path and is clean.
    bool save(const std::filesystem::path& path, std::string* error = nullptr);
    const std::filesystem::path& path() const { return snapshot_->path; }
    bool dirty() const { return state_.json != saved_; }

    // One undo step. False (and no change) if any edit is invalid.
    bool apply(const std::string& label, const LensDelta& delta);
    bool apply(const std::string& label, const StructuralEdit& edit, std::string* error = nullptr);
    // Any other change to the JSON, as one undo step. `change` returns false
    // to refuse. Refused too if the core can't load the result.
    bool applyJson(const std::string& label, const std::function<bool(Json&)>& change,
                   std::string* error = nullptr);

    // A drag is one undo step. Each update replaces the last one: the delta is
    // always applied to the lens as it was when the gesture began.
    void beginGesture(std::string label);
    bool updateGesture(const LensDelta& delta);
    void endGesture(bool commit);
    bool inGesture() const { return gesture_.has_value(); }

    bool undo();
    bool redo();
    bool canUndo() const { return !undo_.empty(); }
    bool canRedo() const { return !redo_.empty(); }
    std::size_t undoCount() const { return undo_.size(); }
    const std::string& undoLabel() const;
    const std::string& redoLabel() const;

    std::shared_ptr<const LensSnapshot> snapshot() const { return snapshot_; }
    const Json& json() const { return *state_.json; }

private:
    struct State {
        std::shared_ptr<const Json> json;
        std::shared_ptr<const OpticalSystem> system;
        std::shared_ptr<const LensLayout> layout;
    };
    struct Step {
        std::string label;
        State state;
    };
    struct Gesture {
        std::string label;
        State base;
        LensDelta delta;
        bool changed = false;
    };

    static std::optional<State> commit(Json doc, std::string* error);
    void publish(const State& state, bool jsonCurrent = true);
    void pushUndo(std::string label, State before);

    State state_;
    std::shared_ptr<const Json> saved_;  // the JSON as last opened or saved
    std::shared_ptr<const LensSnapshot> snapshot_;
    std::vector<Step> undo_;
    std::vector<Step> redo_;
    std::optional<Gesture> gesture_;
};

}  // namespace gl::design
