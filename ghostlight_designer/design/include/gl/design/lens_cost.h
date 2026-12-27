#pragma once

#include "gl/design/lens_snapshot.h"

struct OpticalSystem;

namespace gl::design {

// The numbers the "What it cost" card shows for one lens.
struct LensNumbers {
    bool ok = false;
    double focalX = 0.0;  // mm
    double focalY = 0.0;
    double blurCentreUm = 0.0;  // RMS spot at best focus, centre of the picture
    double blurSideUm = 0.0;    // RMS spot on the sensor, 10 degrees to the side
    double lengthMm = 0.0;      // first vertex to the sensor
};
LensNumbers lensNumbers(const OpticalSystem& lens);

// The lens now against the lens as it was opened.
struct CostCard {
    LensNumbers was;
    LensNumbers now;
    bool changed = false;
    bool touching = false;           // two surfaces are at or past touching
    bool focalWarning = false;       // focal length moved more than 3%
    bool blurCentreWarning = false;  // blur grew past 1.5x was + 2 um
    bool blurSideWarning = false;
};
CostCard costCard(const LensSnapshot& lens);

// Blur this large means the rays don't get through: show "blocked".
inline constexpr double kBlurBlockedUm = 900.0;

}  // namespace gl::design
