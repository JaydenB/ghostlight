// Proves design/ links the core's CPU tracer, with or without CUDA.
#include <doctest/doctest.h>

#include "gl/design/core_info.h"

#include <cmath>

namespace {
const std::filesystem::path kHelios = std::filesystem::path(GL_LENSES_DIR) / "Helios44.lens";
}

TEST_CASE("Helios 44 loads through the core") {
    const auto info = gl::design::probeLens(kHelios);
    REQUIRE(info.loaded);
    CHECK(info.surfaceCount > 0);
}

TEST_CASE("On-axis ray through Helios 44 lands at the sensor centre") {
    const auto info = gl::design::probeLens(kHelios);
    REQUIRE(info.loaded);
    REQUIRE(info.onAxisReached);
    CHECK(std::isfinite(info.onAxisX));
    CHECK(std::isfinite(info.onAxisY));
    // X and Y checked separately: half the library is anamorphic.
    CHECK(std::abs(info.onAxisX) < 1e-3);
    CHECK(std::abs(info.onAxisY) < 1e-3);
}

TEST_CASE("A missing lens file is reported, not crashed on") {
    const auto info = gl::design::probeLens(std::filesystem::path(GL_LENSES_DIR) / "no_such.lens");
    CHECK_FALSE(info.loaded);
    CHECK_FALSE(info.onAxisReached);
}
