#pragma once

#include "gl/design/catalogues.h"
#include "gl/design/flare_context.h"
#include "gl/design/ghost_geometry.h"
#include "gl/design/session.h"

#include <memory>
#include <string>

namespace gl {

// The flare picture as the viewer should show it.
struct FlareImage {
    unsigned texture = 0;  // RGBA8 GL texture after the OCIO view; 0 = nothing to show
    int width = 0;         // rendered pixels
    int height = 0;
    float displayAspect = 1.5f;  // width / height on screen, after desqueeze
    float sensorHalfW = 0.0f;    // mm
    float sensorHalfH = 0.0f;
    float squeeze = 1.0f;  // anamorphic desqueeze applied on screen
    bool preview = false;  // a quick frame while dragging
    double renderMs = 0.0;
    float exposureStops = 0.0f;  // auto exposure plus the user's gain
    float autoStops = 0.0f;      // the automatic part
    int chunk = 1;               // source samples rendered so far, in chunks of `chunks`
    int chunks = 1;
    design::FlarePasses passes;  // passes that have a layer to show
    std::string message;         // why the picture is empty, or a render error
    std::string viewName;        // OCIO config / display / view
    bool hdrAvailable = false;   // the display can go brighter than SDR white
    bool hdr = false;            // and the picture uses it
    float hdrPeakNits = 0.0f;    // the brightest the view goes, with SDR white at 100
};

enum class GhostDragMode { Move, Size };

// How the current ghost drag is going.
struct GhostDragState {
    bool active = false;
    bool outOfReach = false;  // the solver stopped at the closest point it could reach
    std::string message;      // why the drag can't run, if it can't
    double solveMs = 0.0;     // last solver update
    int updates = 0;
    double fraction = 0.0;  // ghost position as a fraction of the light's
    double logSize = 0.0;
    double targetFraction = 0.0;
    double targetLogSize = 0.0;
    // The dragged ghost as of the last update, measured as the overlay
    // measures it. Newer than the overlay, which trails by a few frames.
    design::GhostFootprint footprint;
};

// Long-running app services panels can reach (render thread, solver thread).
// Defined here so panels never include app headers; app/ implements them.
class AppServices {
public:
    virtual ~AppServices() = default;

    virtual const FlareImage& flare() const = 0;
    // The viewer's picture size in screen pixels, so settled frames match it.
    virtual void setViewerPixels(int width, int height) = 0;
    // Calibration and ghost ranking from the render thread, or null.
    virtual std::shared_ptr<const design::FlareContext> flareContext() const = 0;

    // Drag a ghost: the solver moves the glass to follow. One undo step.
    // Pointer positions are mm on the sensor (+y down).
    virtual void beginGhostDrag(const design::GhostId& ghost, GhostDragMode mode, float pointerX,
                                float pointerY) = 0;
    virtual void moveGhostDrag(float pointerX, float pointerY) = 0;
    virtual void endGhostDrag() = 0;
    virtual const GhostDragState& ghostDrag() const = 0;

    // The glass and coating catalogues (bundled plus the user's files).
    virtual const design::MaterialCatalogue& materials() const = 0;
    virtual const design::CoatingCatalogue& coatings() const = 0;

    // A short message for the user, e.g. why an edit was refused. Shown in
    // the menu bar until the next one or a few seconds pass.
    virtual void notify(const std::string& message) = 0;
};

}  // namespace gl
