#pragma once

#include "gl/design/lens_snapshot.h"
#include "gl/design/system_settings.h"

#include <memory>

struct ApertureImage;

namespace gl::design {

// Lens overrides (System Properties) applied to a copy of the lens. Every
// panel reads the copy, so the render, the Section view, the spot diagram,
// the cost card and the solver all see the same f-stop and blades; the .lens
// file and the editors keep the lens's own values.

// The f-number the lens has as authored (its widest).
double widestFNumber(const OpticalSystem& system);

// `system` with the overrides applied:
// - f-stop scales the stop's clear radius (and an image stop's size) by the
//   f-number ratio; it only stops down, never past the lens's widest.
// - blades (3 or more = polygon, 0 = round), rotation and blade curvature
//   set the stop's shape.
// - `texture`, if given, goes on the front surface as an image aperture.
OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& overrides,
                                 const ApertureImage* texture = nullptr);

// The snapshot every panel uses: `lens` itself when no override is on;
// otherwise a copy whose system (and "before" system) have the overrides
// applied, `authored` pointing at the lens's own system, and a revision of
// its own so anything keyed on revision sees the change.
LensPtr withOverrides(const LensPtr& lens, const LensOverrides& overrides,
                      std::shared_ptr<const ApertureImage> texture = nullptr);

}  // namespace gl::design
