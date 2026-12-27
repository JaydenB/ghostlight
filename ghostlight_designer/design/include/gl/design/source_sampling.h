#pragma once

#include <array>
#include <vector>

namespace gl::design {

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
    bool operator==(const SourceOffset&) const = default;
};
using SourceOffsets = std::vector<SourceOffset>;

enum class SourceShape { Point, Circle, Rect, Square, Polygon };
inline constexpr std::array<SourceShape, 5> kSourceShapes{SourceShape::Point, SourceShape::Circle,
                                                          SourceShape::Rect, SourceShape::Square,
                                                          SourceShape::Polygon};
const char* sourceShapeLabel(SourceShape shape);
bool sourceShapeRotates(SourceShape shape);    // rect, square, polygon
bool sourceShapeHasHeight(SourceShape shape);  // rect only
bool sourceShapeHasSides(SourceShape shape);   // polygon only

// The light's shape, in the old panel's terms. Sizes are full angular extents
// in degrees: circle diameter, rect width and height, square side, polygon
// across corners.
struct SourceSpec {
    SourceShape shape = SourceShape::Point;
    float widthDeg = 1.0f;
    float heightDeg = 1.0f;
    float rotationDeg = 0.0f;
    int sides = 6;
    int samples = 64;
    bool operator==(const SourceSpec&) const = default;
};

// The old panel's ranges.
inline constexpr float kSourceSizeMinDeg = 0.01f;
inline constexpr float kSourceSizeMaxDeg = 45.0f;
inline constexpr int kSourceSamplesMin = 1;
inline constexpr int kSourceSamplesMax = 1024;
inline constexpr int kSourceSidesMin = 3;
inline constexpr int kSourceSidesMax = 12;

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

}  // namespace gl::design
