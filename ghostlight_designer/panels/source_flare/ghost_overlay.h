#pragma once

#include "gl/design/flare_context.h"
#include "gl/design/ghost_geometry.h"
#include "gl/design/session.h"
#include "gl/ui/panel.h"

#include <array>
#include <string>
#include <vector>

namespace gl::panels {

// A ghost as the viewer overlay draws and picks it.
struct OverlayGhost {
    design::GhostId id;
    std::string label;  // "3-8"
    design::GhostFootprint footprint;
    float brightness = 0.0f;
};

// The viewer job's result: where the light and the visible ghosts are, in mm
// on the sensor (+y down), for one light position.
struct GhostOverlay {
    bool ok = false;
    float frameX = 0.0f;  // light position the overlay was computed for
    float frameY = 0.0f;
    float halfW = 0.0f;  // format half-sizes, mm
    float halfH = 0.0f;
    float lightX = 0.0f;  // where the light lands, mm
    float lightY = 0.0f;
    std::vector<OverlayGhost> ghosts;  // brightest first; the picked one always included
    // An extended light's outline, as fractions of the frame (0..1, +y down),
    // placed through the same angle-to-screen map the renderer uses. Empty
    // for a point light.
    std::vector<std::array<float, 2>> outline;
};

inline constexpr int kOverlayGhosts = 12;

// Runs on a worker: aims the probe rays and measures the brightest ghosts.
GhostOverlay computeGhostOverlay(const JobInputs& in);

}  // namespace gl::panels
