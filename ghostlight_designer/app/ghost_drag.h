#pragma once

#include "gl/design/flare_context.h"
#include "gl/design/ghost_solver.h"
#include "gl/design/latest_worker.h"
#include "gl/design/session.h"
#include "gl/ui/services.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace gl {

// Runs the ghost solver on its own thread while a ghost is dragged. The UI
// thread feeds pointer positions and applies the deltas that come back.
class GhostDragService {
public:
    explicit GhostDragService(std::function<void()> wake);
    ~GhostDragService();

    // UI thread. The pointer is in mm on the sensor (+y down).
    void begin(const LensPtr& lens, std::shared_ptr<const design::FlareContext> flare,
               const design::Session& session, const design::GhostId& ghost, GhostDragMode mode,
               float pointerX, float pointerY);
    void move(float pointerX, float pointerY);
    void end();

    // UI thread, once per frame: the newest lens change to show, if any.
    std::optional<design::LensDelta> poll();
    const GhostDragState& state() const { return state_; }
    // Solver time of every update applied, ms (for --bench).
    const std::vector<double>& solveTimes() const { return solveTimes_; }
    void clearSolveTimes() { solveTimes_.clear(); }
    bool active() const { return state_.active; }

private:
    struct Shared;
    struct Update;

    void submit();

    std::shared_ptr<Shared> shared_;  // owned by the solver thread once a drag starts
    std::shared_ptr<design::ResultSlot<std::shared_ptr<Update>>> results_;
    design::LatestWorker worker_;
    GhostDragState state_;
    std::vector<double> solveTimes_;
    std::uint64_t dragId_ = 0;
    std::uint64_t serial_ = 0;
    float pointerX_ = 0.0f;
    float pointerY_ = 0.0f;
};

}  // namespace gl
