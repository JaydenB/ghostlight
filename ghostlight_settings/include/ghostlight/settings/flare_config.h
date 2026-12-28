#pragma once

#include "ghostlight/settings/quality.h"
#include "ghostlight/settings/source_sampling.h"
#include "ghostlight/settings/types.h"

#include "render_config.h"

#include <array>
#include <vector>

struct OpticalSystem;
struct LensCalibration;

namespace ghostlight::settings {

// The old Designer's render constants (render_common/constants.py).
inline constexpr float kFlareGain = 5000.0f;
inline constexpr float kSourceLevel = 10.0f;
inline constexpr int kPupilJitter = 2;

// Survey settings: the old Designer's rough per-ghost render.
inline constexpr FlareQuality kSurvey{96, 192, 4};

// Everything one frame's config depends on, copied on the host's UI thread so
// the render thread never reads live settings.
struct FlareRequest {
    float lightX = 0.5f;
    float lightY = 0.5f;
    RenderSettings render;  // the light, passes and their tuning
    bool preview = false;   // ghosts only (and the matte box, which blocks them)
    GhostFilter filter;     // surface indices
    float halfW = 18.0f;    // picture format half-sizes, mm
    float halfH = 10.125f;
    FlareQuality quality{};
    bool collectStats = false;
};

// The one place a PointFlareConfig is built from settings: the Designer's
// viewer, its ghost survey and frame.dump all use it, so the Python parity
// check rebuilds exactly this. Passes that are off (and every pass in a
// preview) are left off, so the core never renders them. The quality comes
// from `quality`, not from render.quality, which the caller has already
// turned into numbers.
PointFlareConfig buildFlareConfig(const FlareRequest& request);

// The survey's config: rough quality, one layer per ghost, every ghost, no
// extra passes.
PointFlareConfig buildSurveyConfig(float lightX, float lightY, float halfW, float halfH);

// An extended light's outline on screen, as fractions of the frame (0..1,
// +y down): each corner of sourceOutline mapped through the core's solved
// source map, as the renderer places the samples. Empty for a point.
std::vector<std::array<float, 2>> sourceOutlineOnScreen(const OpticalSystem& system,
                                                        const LensCalibration& calibration,
                                                        const SourceSpec& source, float lightX,
                                                        float lightY, float halfW, float halfH);

// The source samples for a frame: the shape when settled, one point while
// dragging.
SourceOffsets frameOffsets(const SourceSpec& source, bool preview);

}  // namespace ghostlight::settings
