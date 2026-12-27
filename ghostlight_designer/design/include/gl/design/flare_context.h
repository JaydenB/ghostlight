#pragma once

#include "lens_calibration.h"

#include <cstdint>
#include <string>
#include <vector>

namespace gl::design {

// One ghost and how bright it is relative to the brightest (0..1].
struct GhostRank {
    int surfA = 0;  // surface indices, surfA < surfB
    int surfB = 0;
    std::string idA;  // their UUIDs, which survive edits
    std::string idB;
    float brightness = 0.0f;
};

// What the render thread knows about the lens that other work needs: its
// calibration and which ghosts are visible. Immutable once published.
struct FlareContext {
    std::uint64_t calibratedRevision = 0;
    std::string lensPath;
    LensCalibration calibration;
    float halfW = 0.0f;  // picture format half-sizes, mm
    float halfH = 0.0f;

    // Brightest first, from a rough per-ghost render. Empty until the first
    // settled frame.
    std::vector<GhostRank> ghosts;
    std::uint64_t surveyRevision = 0;
    float surveyLightX = 0.0f;
    float surveyLightY = 0.0f;
};

// "3-8": the two surfaces a ghost bounces between, numbered from 1.
inline std::string ghostLabel(int surfA, int surfB) {
    return std::to_string(surfA + 1) + "-" + std::to_string(surfB + 1);
}

}  // namespace gl::design
