#pragma once

#include "ghostlight/settings/types.h"

namespace ghostlight::settings {

// One render quality.
struct FlareQuality {
    int width;  // pixels; height follows the sensor's aspect
    int rayGrid;
    int spectralSamples;
};

// The settled frame (after the light stops moving). The width is replaced by
// the viewer's size, up to kSettledMaxWidth, and the ray grid by
// settledRayGrid(width).
inline constexpr FlareQuality kSettled{1920, 384, 10};
inline constexpr int kSettledMaxWidth = lim::render_quality_width_max;
inline constexpr int kSettledMaxRayGrid = 1536;

// Ray grid for a settled frame: rays across the pupil grow with the pixels
// across, so a wide frame isn't noisier than a small one.
int settledRayGrid(int width);

// The settled frame's quality for a view `viewerWidth` pixels wide.
FlareQuality settledQuality(const QualitySettings& q, int viewerWidth);

}  // namespace ghostlight::settings
