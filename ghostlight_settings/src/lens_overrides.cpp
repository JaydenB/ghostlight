#include "ghostlight/settings/lens_overrides.h"

#include "optical_system.h"

#include <algorithm>

namespace ghostlight::settings {

namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& o,
                                 double widestFNumber, const ApertureImage* texture) {
    OpticalSystem out = system;
    const auto stop = std::find_if(out.surfaces.begin(), out.surfaces.end(),
                                   [](const Surface& s) { return s.is_stop; });
    if (stop != out.surfaces.end()) {
        // The entrance pupil, and so the f-number, scale with the stop's
        // radius (paraxially exact). Only ever smaller than the lens's own.
        if (o.fStop.on) {
            if (widestFNumber > 0.0 && o.fStop.value > 0.0f) {
                const float k = static_cast<float>(std::min(1.0, widestFNumber / o.fStop.value));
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

}  // namespace ghostlight::settings
