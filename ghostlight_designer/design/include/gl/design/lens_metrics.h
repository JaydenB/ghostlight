#pragma once

#include "gl/design/ghost_geometry.h"

#include <vector>

struct OpticalSystem;

namespace gl::design {

// Effective focal lengths from paraxial rays, per axis (anamorphic lenses
// differ), mm, at `lambdaNm` (System Properties' primary wavelength).
struct FocalLengths {
    bool ok = false;
    double x = 0.0;
    double y = 0.0;
};
FocalLengths paraxialFocalLength(const OpticalSystem& lens, float lambdaNm = 587.56f);

// RMS spot radius from the probe's rays through the stop (nine rays along the
// stop's X and Y diameters), mm. Cheap enough for every solver step.
// `refocus` measures at best focus instead of on the sensor.
double probeBlur(const OpticalSystem& lens, const GhostProbe& probe, bool refocus);

// RMS spot radius from a dense grid over the spawn disc at each of
// `wavelengthsNm` (F, d, C unless System Properties says otherwise), mm: the
// number shown to the user.
struct Blur {
    bool ok = false;
    double rmsMm = 0.0;
    int raysPassed = 0;
    int raysTotal = 0;
};
Blur denseBlur(const OpticalSystem& lens, float angleX, float angleY, bool refocus,
               const std::vector<float>& wavelengthsNm = {486.13f, 587.56f, 656.27f});

// Smallest axial gap between neighbouring surfaces, at the axis and at the
// edge of the smaller clear aperture, mm. Negative when surfaces cross, or
// when a face is too curved for its clear radius.
double minClearance(const OpticalSystem& lens);

// First vertex to the sensor, mm.
double lensLength(const OpticalSystem& lens);

// Last vertex to the sensor, mm.
double backFocus(const OpticalSystem& lens);

// Entrance pupil radius in Y, mm: a paraxial ray parallel to the axis, scaled
// so it meets the edge of the stop. 0 when there is no stop or the ray is cut.
double entrancePupilRadius(const OpticalSystem& lens);

// Vertical focal length over the entrance pupil diameter; 0 when unknown.
double fNumber(const OpticalSystem& lens);

}  // namespace gl::design
