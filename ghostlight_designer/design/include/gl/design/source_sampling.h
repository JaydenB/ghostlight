#pragma once

// Extended light sources now live in ghostlight_settings, shared with the
// plugins; these are the Designer's names for them.
#include "ghostlight/settings/source_sampling.h"

namespace gl::design {

using ghostlight::settings::buildSourceOffsets;
using ghostlight::settings::kSourceSamplesMax;
using ghostlight::settings::kSourceSamplesMin;
using ghostlight::settings::kSourceShapes;
using ghostlight::settings::kSourceSidesMax;
using ghostlight::settings::kSourceSidesMin;
using ghostlight::settings::kSourceSizeMaxDeg;
using ghostlight::settings::kSourceSizeMinDeg;
using ghostlight::settings::polygonVertices;
using ghostlight::settings::rotateOffsets;
using ghostlight::settings::sampleDisk;
using ghostlight::settings::samplePoint;
using ghostlight::settings::samplePolygon;
using ghostlight::settings::sampleRect;
using ghostlight::settings::sampleSquare;
using ghostlight::settings::SourceOffset;
using ghostlight::settings::SourceOffsets;
using ghostlight::settings::sourceOutline;
using ghostlight::settings::SourceShape;
using ghostlight::settings::sourceShapeHasHeight;
using ghostlight::settings::sourceShapeHasSides;
using ghostlight::settings::sourceShapeLabel;
using ghostlight::settings::sourceShapeRotates;
using ghostlight::settings::SourceSpec;

}  // namespace gl::design
