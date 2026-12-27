#pragma once

#include "gl/design/lens_snapshot.h"

#include <string>
#include <vector>

namespace gl::design {

// One change to a number on the lens, addressed by UUID so it survives other
// edits. These are the edits that can be dragged.
struct LensEdit {
    enum class Kind {
        Radius,       // surface id: radius of curvature, mm (0 = flat)
        Gap,          // surface id: gap after it, mm. Everything behind it moves back
        Bend,         // element id: add value/1000 to the curvature of every face, value in 1/m
        ClearRadius,  // surface id: clear radius (semi-aperture), mm
        Conic,        // surface id: conic constant of an asphere
        AsphereTerm,  // surface id: asphere term `index` (0 = A4)
    };
    Kind kind = Kind::Radius;
    std::string id;
    double value = 0.0;
    int index = 0;
};
using LensDelta = std::vector<LensEdit>;

// The drag path: applies `delta` to a loaded system and its layout, then
// places the surfaces again. Returns false and changes nothing if any edit
// names an unknown id or an invalid value.
bool applyDelta(OpticalSystem& system, LensLayout& layout, const LensDelta& delta);

// The commit path: the same edits on the .lens JSON. Loading the result must
// give what applyDelta gives (tested for every library lens).
bool applyDelta(Json& doc, const LensDelta& delta);

// The authored gap after a surface: thickness inside an element, the space to
// the next element after its last surface, or the back focal distance after
// the lens's last surface. -1 if the id is unknown.
double gapAfter(const OpticalSystem& system, const LensLayout& layout,
                const std::string& surfaceId);

}  // namespace gl::design
