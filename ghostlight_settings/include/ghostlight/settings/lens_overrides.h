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
// - blades (3 or more = polygon, 0 = round), rotation and blade curvature
//   set the stop's shape.
// - `texture`, if given, goes on the front surface as an image aperture; the
//   host loads the image from the texture path its own way.
OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& overrides,
                                 double widestFNumber, const ApertureImage* texture = nullptr);

}  // namespace ghostlight::settings
