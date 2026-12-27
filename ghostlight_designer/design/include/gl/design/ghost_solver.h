#pragma once

#include "gl/design/ghost_geometry.h"
#include "gl/design/lens_edit.h"
#include "gl/design/lens_snapshot.h"
#include "gl/design/session.h"

#include "lens_calibration.h"

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

struct OpticalSystem;

namespace gl::design {

// Everything a ghost drag needs, copied at the moment the drag starts.
struct SolverInputs {
    LensPtr lens;  // the lens when the drag began; results are deltas from it
    LensCalibration calibration;
    LightPlacement light;
    GhostId dragged;
    std::vector<GhostId> pins;
    std::set<std::string> lockedElements;
    bool keepFocalLength = true;
    bool keepSharp = true;
    float primaryNm = 587.56f;  // System Properties' primary: the focal length kept
};

// Where a ghost is, in the solver's terms: position as a fraction of the
// light's (1 = at the light, -1 = opposite) and log of its mean radius in mm.
struct GhostMeasure {
    bool ok = false;
    double fraction = 0.0;
    double logSize = 0.0;
    GhostFootprint footprint;
};

// Drag a ghost and the glass moves to follow (SPEC section 6). One instance
// per drag, used from one thread.
class GhostSolver {
public:
    struct Result {
        LensDelta delta;        // from the lens at drag start
        double fraction = 0.0;  // where the ghost now is
        double logSize = 0.0;
        // The ghost with `delta` applied, measured as the viewer measures it
        // (bundle grid kGhostBundleGrid), so a drag can draw it without
        // waiting for the overlay. Invalid if it couldn't be measured.
        GhostFootprint footprint;
        double targetFraction = 0.0;
        double targetLogSize = 0.0;
        bool outOfReach = false;  // stopped at the closest point it could reach
        double cost = 0.0;
        int acceptedSteps = 0;
        double ms = 0.0;
    };

    // Empty, with `why` set, if the ghost can't be dragged: unknown ghost, it
    // can't be measured, or the light is too close to the centre.
    static std::optional<GhostSolver> start(const SolverInputs& in, std::string* why = nullptr);

    ~GhostSolver();
    GhostSolver(GhostSolver&&) noexcept;
    GhostSolver& operator=(GhostSolver&&) noexcept;

    // Up to five damped least-squares steps toward the target, from the last result.
    Result step(double targetFraction, double targetLogSize);

    const GhostMeasure& startMeasure() const;
    int variableCount() const;

private:
    struct Impl;
    explicit GhostSolver(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace gl::design
