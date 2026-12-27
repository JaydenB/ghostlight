#pragma once

#include "gl/design/lens_snapshot.h"

struct OpticalSystem;

namespace gl::design {

// Places every surface the way the core's loader does, from the layout and the
// thicknesses already on the surfaces: element transforms, then the pivot rig,
// then the gaps between elements, then the sensor at z = 0. Sets each surface's
// z, decenter and rotation, and the thickness of each element's last surface.
//
// The maths mirrors `flatten_optical_system` in ghostlight/src/optical_system.cpp
// step for step, in float, so a dragged lens lands where the loader would put it.
// Returns false, touching nothing, if the layout doesn't fit the system.
bool bakePoses(OpticalSystem& system, const LensLayout& layout);

}  // namespace gl::design
