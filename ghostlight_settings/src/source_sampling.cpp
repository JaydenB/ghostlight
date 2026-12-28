#include "ghostlight/settings/source_sampling.h"

#include <algorithm>
#include <cmath>

namespace ghostlight::settings {

namespace {

constexpr double kPi = 3.14159265358979323846;

double radicalInverse(long long index, int base) {
    double result = 0.0;
    double frac = 1.0 / base;
    while (index > 0) {
        result += static_cast<double>(index % base) * frac;
        index /= base;
        frac /= base;
    }
    return result;
}

// Halton point i (0-based), which is index i + 1 of the sequence.
std::array<double, 2> halton(int i) {
    return {radicalInverse(i + 1, 2), radicalInverse(i + 1, 3)};
}

SourceOffsets withWeights(const std::vector<double>& dx, const std::vector<double>& dy) {
    SourceOffsets out(dx.size());
    const float w = static_cast<float>(1.0 / static_cast<double>(dx.size()));
    for (std::size_t i = 0; i < dx.size(); ++i)
        out[i] = {static_cast<float>(dx[i]), static_cast<float>(dy[i]), w};
    return out;
}

}  // namespace

const char* sourceShapeLabel(SourceShape shape) {
    switch (shape) {
        case SourceShape::Point:
            return "Point";
        case SourceShape::Circle:
            return "Circle";
        case SourceShape::Rect:
            return "Rectangle";
        case SourceShape::Square:
            return "Square";
        case SourceShape::Polygon:
            return "Polygon";
    }
    return "?";
}

bool sourceShapeRotates(SourceShape s) {
    return s == SourceShape::Rect || s == SourceShape::Square || s == SourceShape::Polygon;
}
bool sourceShapeHasHeight(SourceShape s) {
    return s == SourceShape::Rect;
}
bool sourceShapeHasSides(SourceShape s) {
    return s == SourceShape::Polygon;
}

SourceOffsets samplePoint() {
    return {SourceOffset{0.0f, 0.0f, 1.0f}};
}

SourceOffsets sampleDisk(double radiusX, double radiusY, int n) {
    if (n <= 1) return samplePoint();
    std::vector<double> dx(n), dy(n);
    for (int i = 0; i < n; ++i) {
        const auto uv = halton(i);
        const double r = std::sqrt(uv[0]);
        const double theta = 2.0 * kPi * uv[1];
        dx[i] = radiusX * r * std::cos(theta);
        dy[i] = radiusY * r * std::sin(theta);
    }
    return withWeights(dx, dy);
}

SourceOffsets sampleRect(double halfWidth, double halfHeight, int n) {
    if (n <= 1) return samplePoint();
    std::vector<double> dx(n), dy(n);
    for (int i = 0; i < n; ++i) {
        const auto uv = halton(i);
        dx[i] = halfWidth * (uv[0] * 2.0 - 1.0);
        dy[i] = halfHeight * (uv[1] * 2.0 - 1.0);
    }
    return withWeights(dx, dy);
}

SourceOffsets sampleSquare(double halfSize, int n) {
    return sampleRect(halfSize, halfSize, n);
}

std::vector<std::array<double, 2>> polygonVertices(double radius, int sides, double rotation) {
    sides = std::max(3, sides);
    const double base = -kPi / 2.0 + rotation;
    std::vector<std::array<double, 2>> out(sides);
    for (int k = 0; k < sides; ++k) {
        const double a = base + 2.0 * kPi * k / sides;
        out[k] = {radius * std::cos(a), radius * std::sin(a)};
    }
    return out;
}

SourceOffsets samplePolygon(double radius, int sides, int n) {
    sides = std::max(3, sides);
    if (n <= 1) return samplePoint();
    const auto verts = polygonVertices(radius, sides, 0.0);
    std::vector<double> dx(n), dy(n);
    for (int i = 0; i < n; ++i) {
        const auto uv = halton(i);
        const int tri = i % sides;  // dealt round-robin so any prefix is balanced
        const double su = std::sqrt(uv[0]), v = uv[1];
        const auto& a = verts[tri];
        const auto& b = verts[(tri + 1) % sides];
        dx[i] = su * (1.0 - v) * a[0] + su * v * b[0];
        dy[i] = su * (1.0 - v) * a[1] + su * v * b[1];
    }
    return withWeights(dx, dy);
}

SourceOffsets rotateOffsets(SourceOffsets offsets, double rotation) {
    if (rotation == 0.0) return offsets;
    // numpy does this in float32 (the array is float32, the scalars are weak).
    const float c = static_cast<float>(std::cos(rotation));
    const float s = static_cast<float>(std::sin(rotation));
    for (auto& o : offsets) {
        const float dx = o.dx, dy = o.dy;
        const float xc = dx * c, ys = dy * s, xs = dx * s, yc = dy * c;
        o.dx = xc - ys;
        o.dy = xs + yc;
    }
    return offsets;
}

namespace {

double halfAngle(float sizeDeg) {
    const double deg =
        std::clamp(static_cast<double>(sizeDeg), static_cast<double>(kSourceSizeMinDeg),
                   static_cast<double>(kSourceSizeMaxDeg));
    return deg * kPi / 180.0 * 0.5;
}

}  // namespace

SourceOffsets buildSourceOffsets(const SourceSpec& spec) {
    if (spec.shape == SourceShape::Point) return samplePoint();
    const int n = std::clamp(spec.samples, kSourceSamplesMin, kSourceSamplesMax);
    const double halfW = halfAngle(spec.widthDeg);
    const double halfH = halfAngle(spec.heightDeg);
    const int sides = std::clamp(spec.sides, kSourceSidesMin, kSourceSidesMax);
    SourceOffsets offsets;
    switch (spec.shape) {
        case SourceShape::Circle:
            return sampleDisk(halfW, halfW, n);  // rotation-invariant
        case SourceShape::Square:
            offsets = sampleSquare(halfW, n);
            break;
        case SourceShape::Polygon:
            offsets = samplePolygon(halfW, sides, n);
            break;
        default:
            offsets = sampleRect(halfW, halfH, n);
            break;
    }
    return rotateOffsets(std::move(offsets), spec.rotationDeg * kPi / 180.0);
}

std::vector<std::array<double, 2>> sourceOutline(const SourceSpec& spec) {
    if (spec.shape == SourceShape::Point) return {};
    const double halfW = halfAngle(spec.widthDeg);
    const double halfH = halfAngle(spec.heightDeg);
    const double rot = spec.rotationDeg * kPi / 180.0;
    std::vector<std::array<double, 2>> pts;
    switch (spec.shape) {
        case SourceShape::Circle:
            for (int k = 0; k < 48; ++k) {
                const double a = 2.0 * kPi * k / 48;
                pts.push_back({halfW * std::cos(a), halfW * std::sin(a)});
            }
            return pts;
        case SourceShape::Polygon:
            return polygonVertices(halfW, std::clamp(spec.sides, kSourceSidesMin, kSourceSidesMax),
                                   rot);
        default: {
            const double hh = spec.shape == SourceShape::Square ? halfW : halfH;
            const double c = std::cos(rot), s = std::sin(rot);
            for (const auto& p :
                 {std::array<double, 2>{-halfW, -hh}, {halfW, -hh}, {halfW, hh}, {-halfW, hh}})
                pts.push_back({p[0] * c - p[1] * s, p[0] * s + p[1] * c});
            return pts;
        }
    }
}

}  // namespace ghostlight::settings
