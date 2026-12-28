#pragma once

#include "ghostlight/settings/parameters_defaults.h"

#include <array>
#include <vector>

namespace ghostlight::settings {

// Extended light sources, ported from the Python `ghostlight.source_sampling`
// and the old Designer's `build_shape_offsets`. A source is a patch of
// directions around the light: each sample is an angular offset in radians
// plus a weight, and the weights sum to 1, so brightness doesn't change with
// size or sample count. Points come from the Halton sequence (bases 2, 3), so
// any prefix is well spread and chunks can be shown as they finish.

struct SourceOffset {
    float dx = 0.0f;  // radians
    float dy = 0.0f;
    float weight = 1.0f;
    bool operator==(const SourceOffset& o) const {
        return dx == o.dx && dy == o.dy && weight == o.weight;
    }
    bool operator!=(const SourceOffset& o) const { return !(*this == o); }
};
using SourceOffsets = std::vector<SourceOffset>;

// In declaration order, the names parameters.jsonc saves them by.
enum class SourceShape { Point, Circle, Rect, Square, Polygon };
inline constexpr const char* kSourceShapeNames[] = {"point", "circle", "rect", "square", "polygon"};
inline constexpr std::array<SourceShape, 5> kSourceShapes{SourceShape::Point, SourceShape::Circle,
                                                          SourceShape::Rect, SourceShape::Square,
                                                          SourceShape::Polygon};
const char* sourceShapeLabel(SourceShape shape);
bool sourceShapeRotates(SourceShape shape);    // rect, square, polygon
bool sourceShapeHasHeight(SourceShape shape);  // rect only
bool sourceShapeHasSides(SourceShape shape);   // polygon only

namespace detail {
constexpr bool sameName(const char* a, const char* b) {
    while (*a && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}
// The enum value a saved name stands for. Used on parameters.jsonc's defaults
// in constant expressions, so a name the code doesn't know fails the build.
template <class E, std::size_t N>
constexpr E byName(const char* const (&names)[N], const char* name) {
    for (std::size_t i = 0; i < N; ++i)
        if (sameName(names[i], name)) return static_cast<E>(i);
    throw "parameters.jsonc names a choice the code doesn't have";
}
}  // namespace detail

namespace dflt = generated::defaults;
namespace lim = generated::limits;

inline constexpr SourceShape kDefaultSourceShape =
    detail::byName<SourceShape>(kSourceShapeNames, dflt::render_source_shape);

// The light's shape, in the old panel's terms. Sizes are full angular extents
// in degrees: circle diameter, rect width and height, square side, polygon
// across corners.
struct SourceSpec {
    SourceShape shape = kDefaultSourceShape;
    float widthDeg = dflt::render_source_width_deg;
    float heightDeg = dflt::render_source_height_deg;
    float rotationDeg = dflt::render_source_rotation_deg;
    int sides = dflt::render_source_sides;
    int samples = dflt::render_source_samples;
    bool operator==(const SourceSpec& o) const {
        return shape == o.shape && widthDeg == o.widthDeg && heightDeg == o.heightDeg &&
               rotationDeg == o.rotationDeg && sides == o.sides && samples == o.samples;
    }
    bool operator!=(const SourceSpec& o) const { return !(*this == o); }
};

// The ranges, from parameters.jsonc.
inline constexpr float kSourceSizeMinDeg = lim::render_source_width_deg_min;
inline constexpr float kSourceSizeMaxDeg = lim::render_source_width_deg_max;
inline constexpr int kSourceSamplesMin = lim::render_source_samples_min;
inline constexpr int kSourceSamplesMax = lim::render_source_samples_max;
inline constexpr int kSourceSidesMin = lim::render_source_sides_min;
inline constexpr int kSourceSidesMax = lim::render_source_sides_max;

// The samplers. n == 1 gives the centre point.
SourceOffsets samplePoint();
SourceOffsets sampleDisk(double radiusX, double radiusY, int n);
SourceOffsets sampleRect(double halfWidth, double halfHeight, int n);
SourceOffsets sampleSquare(double halfSize, int n);
SourceOffsets samplePolygon(double radius, int sides, int n);
// Corners of a regular polygon; vertex 0 points along -Y at rotation 0.
std::vector<std::array<double, 2>> polygonVertices(double radius, int sides, double rotation);
// Rotates the offsets counter-clockwise; weights are untouched.
SourceOffsets rotateOffsets(SourceOffsets offsets, double rotation);

// A shape spec as samples (build_shape_offsets), clamped to the ranges above.
SourceOffsets buildSourceOffsets(const SourceSpec& spec);

// The shape's outline as angular offsets in radians, for the viewer overlay
// (a 48-gon for circles, corners otherwise). Empty for a point.
std::vector<std::array<double, 2>> sourceOutline(const SourceSpec& spec);

}  // namespace ghostlight::settings
