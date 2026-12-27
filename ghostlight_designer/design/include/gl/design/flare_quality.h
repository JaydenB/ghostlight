#pragma once

#include <array>
#include <cstddef>

namespace gl::design {

// One render quality for the flare viewer.
struct FlareQuality {
    int width;  // pixels; height follows the sensor's aspect
    int rayGrid;
    int spectralSamples;
};

// Preview presets while dragging, best first. The app never goes below the
// last one; it lets the frame rate fall instead (SPEC section 8).
inline constexpr std::array<FlareQuality, 4> kPreviewLadder{{
    {640, 256, 4},
    {480, 192, 4},
    {384, 160, 4},
    {256, 96, 3},
}};
inline constexpr int kPreviewStart = 1;

// After release. The width is replaced by the viewer's size, up to
// kSettledMaxWidth, and the ray grid by settledRayGrid(width).
inline constexpr FlareQuality kSettled{1920, 384, 10};
inline constexpr int kSettledMaxWidth = 1920;
inline constexpr int kSettledMaxRayGrid = 1536;

// Ray grid for a settled frame: rays across the pupil grow with the pixels
// across, so a wide frame isn't noisier than a small one.
int settledRayGrid(int width);

// Picks the next preview level from how long the last preview took.
int nextPreviewLevel(int level, double renderMs, double budgetMs);

// Height for a frame `width` pixels wide on a sensor of these half sizes.
int frameHeight(int width, float sensorHalfW, float sensorHalfH);

// Exposure in stops that puts the 99th percentile of the brightest channel at
// 0.9, rounded to half stops (the old Designer's meter).
float meterAutoStops(const float* r, const float* g, const float* b, std::size_t n);

}  // namespace gl::design
