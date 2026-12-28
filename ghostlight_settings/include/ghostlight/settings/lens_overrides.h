#pragma once

#include "ghostlight/settings/types.h"

struct OpticalSystem;
struct ApertureImage;

namespace ghostlight::settings {

// What the lens overrides mean for a lens: `system` with them applied, for
// every host to render (the Designer, the Nuke and OpenFX plugins). The
// settings themselves know nothing about any lens; this decides.
//
// - f-stop scales the stop's clear radius (and an image stop's size) by
//   widestFNumber / f-stop, so the iris reaches the asked f-number. It only
//   stops down, never past the lens's widest. `widestFNumber` is the lens's
//   own, set by its iris alone (paraxial); the host works it out, as this
//   package does no optics. 0 or less leaves the size alone.
// - shape, when on, sets the stop's blades (3 or more = polygon, 0 = round),
//   rotation and blade curvature together.
// - with a texture path set, `texture` (the host loads the image from that
//   path its own way) goes on the front surface as an image aperture. No path
//   leaves the lens's own front glass.
OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& overrides,
                                 double widestFNumber, const ApertureImage* texture = nullptr);

}  // namespace ghostlight::settings
