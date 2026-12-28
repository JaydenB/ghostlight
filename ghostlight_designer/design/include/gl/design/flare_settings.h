#pragma once

#include "gl/design/flare_quality.h"
#include "gl/design/session.h"
#include "gl/design/source_sampling.h"

#include "ghostlight/settings/flare_config.h"

#include <vector>

struct OpticalSystem;

namespace gl::design {

// The flare config is built by ghostlight_settings (flare_config.h), shared
// with the plugins; the Designer adds only how its Solo and Off lists become
// the core's ghost filter.
using ghostlight::settings::buildFlareConfig;
using ghostlight::settings::buildSurveyConfig;
using ghostlight::settings::FlareRequest;
using ghostlight::settings::frameOffsets;
using ghostlight::settings::kFlareGain;
using ghostlight::settings::kPupilJitter;
using ghostlight::settings::kSourceLevel;
using ghostlight::settings::kSurvey;
using ghostlight::settings::sourceOutlineOnScreen;

// Solo and Off, by surface UUID pairs, as the core's filter on surface
// indices. Any Solo: INCLUDE the solo pairs not also Off. Otherwise any Off:
// EXCLUDE them. Pairs whose surfaces no longer exist are dropped; if every
// Solo pair is gone, the Off rule applies.
GhostFilter ghostFilterFor(const std::vector<GhostId>& solo, const std::vector<GhostId>& off,
                           const OpticalSystem& system);

}  // namespace gl::design
