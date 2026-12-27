#pragma once

#include "gl/design/lens_shape.h"
#include "gl/design/system_settings.h"

#include <vector>

struct OpticalSystem;

namespace gl::design {

// Rays for the viewport, traced through the core's CPU tracer. World mm, as
// lens_shape.
struct ViewRay {
    std::vector<Point3> pts;  // launch point, each surface hit, then the sensor if reached
    float wavelengthNm = 587.56f;
    bool reached = false;  // false: stopped at the last point (cut off or missed)
};

struct ViewportRays {
    std::vector<ViewRay> rays;
};

// A field's angle in the section plane, radians: its distance off the axis,
// on the side its larger component points to.
double fieldInPlane(const Field& field);

// Imaging rays: a fan across the spawn disc in the section plane for each
// field angle (radians, in the plane) and each wavelength, fields first.
// The app passes System Properties' fields and wavelengths.
ViewportRays imagingRays(const OpticalSystem& system, SectionPlane plane,
                         const std::vector<double>& fieldsRad,
                         const std::vector<float>& wavelengthsNm, int perFan = 7);

// The ghost bouncing between surfaces a < b, from a light at this field
// angle: a fan across the spawn disc in the section plane, at `lambdaNm`.
ViewportRays ghostRays(const OpticalSystem& system, float angleX, float angleY, int surfA,
                       int surfB, SectionPlane plane, int perFan = 9, float lambdaNm = 587.56f);

}  // namespace gl::design
