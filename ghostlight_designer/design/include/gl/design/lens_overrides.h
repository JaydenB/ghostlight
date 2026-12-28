#pragma once

#include "gl/design/lens_snapshot.h"
#include "gl/design/system_settings.h"

#include "ghostlight/settings/lens_overrides.h"

#include <memory>

struct ApertureImage;

namespace gl::design {

// Lens overrides (System Properties) applied to a copy of the lens. Every
// panel reads the copy, so the render, the Section view, the spot diagram,
// the cost card and the solver all see the same f-stop and blades; the .lens
// file and the editors keep the lens's own values.

// The f-number the lens has as authored (its widest), set by its iris alone:
// the scale the f-stop override works from.
double widestFNumber(const OpticalSystem& system);

// `system` with the overrides applied, by ghostlight_settings' shared
// applyLensOverrides (what each override means is described there), from
// this lens's widestFNumber.
OpticalSystem applyLensOverrides(const OpticalSystem& system, const LensOverrides& overrides,
                                 const ApertureImage* texture = nullptr);

// The snapshot every panel uses: `lens` itself when no override is on;
// otherwise a copy whose system (and "before" system) have the overrides
// applied, `authored` pointing at the lens's own system, and a revision of
// its own so anything keyed on revision sees the change.
LensPtr withOverrides(const LensPtr& lens, const LensOverrides& overrides,
                      std::shared_ptr<const ApertureImage> texture = nullptr);

}  // namespace gl::design
