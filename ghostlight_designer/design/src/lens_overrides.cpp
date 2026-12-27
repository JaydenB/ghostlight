#include "gl/design/lens_overrides.h"

#include "gl/design/lens_metrics.h"

#include "optical_system.h"

#include <algorithm>

namespace gl::design {

namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

double widestFNumber(const OpticalSystem& system) {
    return fNumber(system);
}

OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& o,
                                 const ApertureImage* texture) {
    OpticalSystem out = system;
    const auto stop = std::find_if(out.surfaces.begin(), out.surfaces.end(),
                                   [](const Surface& s) { return s.is_stop; });
    if (stop != out.surfaces.end()) {
        // The entrance pupil, and so the f-number, scale with the stop's
        // radius (paraxially exact). Only ever smaller than the lens's own.
        if (o.fStop.on) {
            const double widest = fNumber(system);
            if (widest > 0.0 && o.fStop.value > 0.0f) {
                const float k = static_cast<float>(std::min(1.0, widest / o.fStop.value));
                stop->semi_aperture *= k;
                stop->aperture_semi_diameter *= k;
            }
        }
        if (o.blades.on) {
            stop->aperture_shape = o.blades.value >= 3 ? APERTURE_POLYGON : APERTURE_CIRCLE;
            stop->aperture_blades = o.blades.value >= 3 ? o.blades.value : 0;
        }
        if (o.rotationDeg.on)
            stop->aperture_rotation_rad = static_cast<float>(o.rotationDeg.value * kPi / 180.0);
        if (o.curvature.on) stop->aperture_curvature = o.curvature.value;
        stop->refresh_aperture_profile();
    }
    // A texture on the front glass: the core masks the trace with it and
    // folds it into the starburst's pupil.
    if (o.texture && texture && !texture->pixels.empty() && !out.surfaces.empty()) {
        Surface& front = out.surfaces.front();
        out.aperture_images.resize(out.surfaces.size());
        ApertureImage img = *texture;
        img.semi_diameter =
            o.textureSemiDiameterMm > 0.0f ? o.textureSemiDiameterMm : front.semi_aperture;
        front.aperture_shape = APERTURE_IMAGE;
        front.aperture_semi_diameter = img.semi_diameter;
        out.aperture_images.front() = std::move(img);
        front.refresh_aperture_profile();
    }
    return out;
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
