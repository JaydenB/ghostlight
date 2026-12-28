#include "gl/design/lens_overrides.h"

#include "gl/design/lens_metrics.h"

#include "optical_system.h"

namespace gl::design {

double widestFNumber(const OpticalSystem& system) {
    return fNumber(system);
}

OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& o,
                                 const ApertureImage* texture) {
    return ghostlight::settings::applyLensOverrides(system, o, widestFNumber(system), texture);
}

LensPtr withOverrides(const LensPtr& lens, const LensOverrides& o,
                      std::shared_ptr<const ApertureImage> texture) {
    if (!lens || !lens->system || !o.any()) return lens;
    auto snap = std::make_shared<LensSnapshot>(*lens);
    snap->revision = nextRevision();
    snap->authored = lens->system;
    snap->system =
        std::make_shared<const OpticalSystem>(applyLensOverrides(*lens->system, o, texture.get()));
    if (lens->original == lens->system)
        snap->original = snap->system;  // not edited since opening: still "unchanged"
    else if (lens->original)
        snap->original = std::make_shared<const OpticalSystem>(
            applyLensOverrides(*lens->original, o, texture.get()));
    return snap;
}

}  // namespace gl::design
