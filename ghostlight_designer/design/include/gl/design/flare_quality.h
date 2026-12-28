#pragma once

#include "ghostlight/settings/quality.h"

#include <array>
#include <cstddef>

namespace gl::design {

// One render quality, and the settled frame's rule: ghostlight_settings.
using ghostlight::settings::FlareQuality;
using ghostlight::settings::kSettled;
using ghostlight::settings::kSettledMaxRayGrid;
using ghostlight::settings::kSettledMaxWidth;
using ghostlight::settings::settledQuality;
using ghostlight::settings::settledRayGrid;

// Preview presets while dragging, best first. The app never goes below the
// last one; it lets the frame rate fall instead (SPEC section 8).
inline constexpr std::array<FlareQuality, 4> kPreviewLadder{{
    {640, 256, 4},
    {480, 192, 4},
    {384, 160, 4},
    {256, 96, 3},
}};
inline constexpr int kPreviewStart = 1;

// Picks the next preview level from how long the last preview took.
int nextPreviewLevel(int level, double renderMs, double budgetMs);

// Height for a frame `width` pixels wide on a sensor of these half sizes.
int frameHeight(int width, float sensorHalfW, float sensorHalfH);

// Exposure in stops that puts the 99th percentile of the brightest channel at
// 0.9, rounded to half stops (the old Designer's meter).
float meterAutoStops(const float* r, const float* g, const float* b, std::size_t n);

}  // namespace gl::design
