// Extended sources must sample exactly as the Python module does
// (tests/golden/source_sampling.json, from tools/export_source_golden.py), so
// a settled frame matches the binding's render for the same shape.
// Rows agree to float rounding: both compute in double and store float32.
#include <doctest/doctest.h>

#include "gl/design/source_sampling.h"

#include "nlohmann/json.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>

using namespace gl::design;

namespace {

SourceShape shapeFromName(const std::string& s) {
    if (s == "circle") return SourceShape::Circle;
    if (s == "rect") return SourceShape::Rect;
    if (s == "square") return SourceShape::Square;
    if (s == "polygon") return SourceShape::Polygon;
    return SourceShape::Point;
}

}  // namespace

TEST_CASE("Source samples match the Python module") {
    nlohmann::json golden;
    {
        std::ifstream in(std::filesystem::path(GL_GOLDEN_DIR) / "source_sampling.json");
        REQUIRE(in.good());
        in >> golden;
    }
    REQUIRE(golden["cases"].size() >= 10);
    for (const auto& c : golden["cases"]) {
        CAPTURE(c["name"].get<std::string>());
        SourceSpec spec;
        spec.shape = shapeFromName(c["shape"]);
        spec.widthDeg = c["width_deg"];
        spec.heightDeg = c["height_deg"];
        spec.rotationDeg = c["rotation_deg"];
        spec.sides = c["sides"];
        spec.samples = c["samples"];
        const auto rows = buildSourceOffsets(spec);
        REQUIRE(rows.size() == c["rows"].size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            CAPTURE(i);
            const auto& g = c["rows"][i];
            const float gx = g[0], gy = g[1], gw = g[2];
            // One float32 step of the largest offset in the case.
            CHECK(std::abs(rows[i].dx - gx) <= 1e-7f * std::max(1.0f, std::abs(gx)) + 1e-9f);
            CHECK(std::abs(rows[i].dy - gy) <= 1e-7f * std::max(1.0f, std::abs(gy)) + 1e-9f);
            CHECK(rows[i].weight == gw);
        }
    }
}

TEST_CASE("Source weights sum to one and every sample is inside its shape") {
    for (const auto shape : kSourceShapes) {
        CAPTURE(sourceShapeLabel(shape));
        SourceSpec spec;
        spec.shape = shape;
        spec.widthDeg = 2.0f;
        spec.heightDeg = 1.0f;
        spec.samples = 100;
        const auto rows = buildSourceOffsets(spec);
        const double sum =
            std::accumulate(rows.begin(), rows.end(), 0.0,
                            [](double a, const SourceOffset& o) { return a + o.weight; });
        CHECK(sum == doctest::Approx(1.0).epsilon(1e-6));
        const double half = 1.0 * 3.14159265358979 / 180.0;  // half of 2 degrees
        for (const auto& o : rows) CHECK(std::hypot(o.dx, o.dy) <= half * std::sqrt(2.0) + 1e-9);
    }
}

TEST_CASE("A source outline matches its shape") {
    SourceSpec spec;
    CHECK(sourceOutline(spec).empty());  // a point has none
    spec.shape = SourceShape::Circle;
    spec.widthDeg = 2.0f;
    const auto circle = sourceOutline(spec);
    REQUIRE(circle.size() == 48);
    for (const auto& p : circle)
        CHECK(std::hypot(p[0], p[1]) == doctest::Approx(3.14159265358979 / 180.0));
    spec.shape = SourceShape::Polygon;
    spec.sides = 5;
    CHECK(sourceOutline(spec).size() == 5);
    spec.shape = SourceShape::Square;
    spec.rotationDeg = 45.0f;
    const auto sq = sourceOutline(spec);
    REQUIRE(sq.size() == 4);
    CHECK(std::abs(sq[0][0]) < 1e-12);  // a corner turned onto the y axis
}
