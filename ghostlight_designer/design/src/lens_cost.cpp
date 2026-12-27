#include "gl/design/lens_cost.h"

#include "gl/design/lens_metrics.h"

#include "optical_system.h"

#include <cmath>

namespace gl::design {

namespace {
constexpr float kDegToRad = 3.14159265f / 180.0f;
constexpr float kSideAngleDeg = 10.0f;  // "off to the side" when every field is on the axis
constexpr double kFocalWarn = 0.03;     // mockup: 3%
constexpr double kTouchMm = 0.01;
}  // namespace

LensNumbers lensNumbers(const OpticalSystem& lens, const AnalysisSettings& analysis) {
    LensNumbers n;
    const float sideDeg = analysis.maxFieldDeg() > 0.0f ? analysis.maxFieldDeg() : kSideAngleDeg;
    const auto& waves = analysis.wavelengthsNm;
    const FocalLengths f = paraxialFocalLength(lens, analysis.primaryNm());
    const Blur centre = denseBlur(lens, 0.0f, 0.0f, true, waves);
    const Blur side = denseBlur(lens, sideDeg * kDegToRad, 0.0f, false, waves);
    n.focalX = f.x;
    n.focalY = f.y;
    n.blurCentreUm = centre.rmsMm * 1000.0;
    n.blurSideUm = side.rmsMm * 1000.0;
    n.lengthMm = lensLength(lens);
    n.ok = f.ok && std::isfinite(n.blurCentreUm) && std::isfinite(n.blurSideUm);
    return n;
}

CostCard costCard(const LensSnapshot& lens, const AnalysisSettings& analysis) {
    CostCard c;
    if (!lens.system) return c;
    c.now = lensNumbers(*lens.system, analysis);
    const bool same = !lens.original || lens.original == lens.system;
    c.was = same ? c.now : lensNumbers(*lens.original, analysis);
    c.changed = !same;
    c.touching = minClearance(*lens.system) < kTouchMm;
    if (c.now.ok && c.was.ok) {
        c.focalWarning = std::abs(c.now.focalY / c.was.focalY - 1.0) > kFocalWarn ||
                         std::abs(c.now.focalX / c.was.focalX - 1.0) > kFocalWarn;
        c.blurCentreWarning = c.now.blurCentreUm > c.was.blurCentreUm * 1.5 + 2.0;
        c.blurSideWarning = c.now.blurSideUm > c.was.blurSideUm * 1.5 + 2.0;
    }
    return c;
}

}  // namespace gl::design
