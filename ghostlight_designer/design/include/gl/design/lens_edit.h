#pragma once

#include "gl/design/lens_snapshot.h"

#include <string>
#include <vector>

namespace gl::design {

// One change to the lens, addressed by UUID so it survives other edits.
struct LensEdit {
    enum class Kind {
        Radius,  // surface id: set radius of curvature, mm (0 = flat)
        Gap,     // surface id: set the gap after it, mm. Surfaces in front move; the sensor stays
        Bend,    // element id: add value/1000 to the curvature of every face, value in 1/m
    };
    Kind kind = Kind::Radius;
    std::string id;
    double value = 0.0;
};
using LensDelta = std::vector<LensEdit>;

// Applies `delta` to `system` in order. Returns false and leaves `system`
// untouched if any edit names an unknown id or an invalid value.
bool applyDelta(OpticalSystem& system, const std::vector<ElementInfo>& elements,
                const LensDelta& delta);

}  // namespace gl::design
