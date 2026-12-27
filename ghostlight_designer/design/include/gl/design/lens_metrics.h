#pragma once

#include "gl/design/ghost_geometry.h"

struct OpticalSystem;

namespace gl::design {

// Effective focal lengths from paraxial rays, per axis (anamorphic lenses
// differ), mm.
struct FocalLengths {
    bool ok = false;
    double x = 0.0;
    double y = 0.0;
};
FocalLengths paraxialFocalLength(const OpticalSystem& lens);

// RMS spot radius from the probe's rays through the stop (nine rays along the
// stop's X and Y diameters), mm. Cheap enough for every solver step.
// `refocus` measures at best focus instead of on the sensor.
double probeBlur(const OpticalSystem& lens, const GhostProbe& probe, bool refocus);

// RMS spot radius from a dense grid over the spawn disc at three
// wavelengths, mm: the number shown to the user.
struct Blur {
    bool ok = false;
    double rmsMm = 0.0;
    int raysPassed = 0;
    int raysTotal = 0;
};
Blur denseBlur(const OpticalSystem& lens, float angleX, float angleY, bool refocus);

// Smallest axial gap between neighbouring surfaces, at the axis and at the
// edge of the smaller clear aperture, mm. Negative when surfaces cross, or
// when a face is too curved for its clear radius.
double minClearance(const OpticalSystem& lens);

// First vertex to the sensor, mm.
double lensLength(const OpticalSystem& lens);

}  // namespace gl::design
