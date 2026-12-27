#pragma once

#include "gl/design/lens_edit.h"
#include "gl/design/lens_snapshot.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gl::design {

// The lens being edited. UI thread only; workers read snapshot().
//
// Milestone 1 keeps the loaded OpticalSystem as the state and copies it for
// undo. Milestone 2 puts the .lens JSON underneath without changing callers.
class LensDocument {
public:
    static std::optional<LensDocument> open(const std::filesystem::path& path);

    // One undo step. False (and no change) if any edit is invalid.
    bool apply(const std::string& label, const LensDelta& delta);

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

    std::shared_ptr<const LensSnapshot> snapshot() const { return snapshot_; }

private:
    using SystemPtr = std::shared_ptr<const OpticalSystem>;
    struct Step {
        std::string label;
        SystemPtr system;
    };
    struct Gesture {
        std::string label;
        SystemPtr base;
        bool changed = false;
    };

    void publish(SystemPtr system);
    void pushUndo(std::string label, SystemPtr before);

    std::shared_ptr<const LensSnapshot> snapshot_;
    std::vector<Step> undo_;
    std::vector<Step> redo_;
    std::optional<Gesture> gesture_;
};

}  // namespace gl::design
