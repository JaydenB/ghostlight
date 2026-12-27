#include <doctest/doctest.h>

#include "gl/design/flare_quality.h"

#include <cmath>
#include <vector>

using namespace gl::design;

TEST_CASE("Auto exposure puts the 99th percentile at 0.9 and rounds to half stops") {
    // 1000 pixels: 990 at 0.1, ten bright ones. p99 of the max channel = 0.1
    std::vector<float> r(1000, 0.1f), g(1000, 0.05f), b(1000, 0.02f);
    for (int i = 0; i < 10; ++i) r[i] = 50.0f;
    const float stops = meterAutoStops(r.data(), g.data(), b.data(), r.size());
    // log2(0.9/0.1) = 3.17 -> 3.0
    CHECK(stops == doctest::Approx(3.0f));
}

TEST_CASE("Auto exposure meters the visible part of a mostly dark frame") {
    // p99 is far below the peak (a few lit pixels in a black frame), so meter
    // p90 of the pixels brighter than peak * 1e-4.
    std::vector<float> r(10000, 0.0f), g(10000, 0.0f), b(10000, 0.0f);
    for (int i = 0; i < 50; ++i) r[i] = 0.004f;
    r[0] = 4.0f;
    const float stops = meterAutoStops(r.data(), g.data(), b.data(), r.size());
    // lit pixels: 49 at 0.004 and one at 4.0 -> p90 = 0.004 -> log2(225) = 7.81 -> 8.0
    CHECK(stops == doctest::Approx(8.0f));
}

TEST_CASE("Auto exposure of a black frame is zero, and stays within limits") {
    std::vector<float> z(100, 0.0f);
    CHECK(meterAutoStops(z.data(), z.data(), z.data(), z.size()) == 0.0f);
    std::vector<float> tiny(100, 1e-40f);
    const float s = meterAutoStops(tiny.data(), tiny.data(), tiny.data(), tiny.size());
    CHECK(s <= 90.0f);
    CHECK(s >= -20.0f);
}

TEST_CASE("Preview quality steps down when slow and up when fast, within the ladder") {
    const int top = static_cast<int>(kPreviewLadder.size()) - 1;
    CHECK(nextPreviewLevel(1, 40.0, 16.0) == 2);       // too slow -> cheaper
    CHECK(nextPreviewLevel(1, 5.0, 16.0) == 0);        // fast -> better
    CHECK(nextPreviewLevel(1, 12.0, 16.0) == 1);       // in budget -> stay
    CHECK(nextPreviewLevel(top, 400.0, 16.0) == top);  // never below the lowest preset
    CHECK(nextPreviewLevel(0, 1.0, 16.0) == 0);
}

TEST_CASE("The lowest preview preset is 256 px, grid 96, 3 spectral samples") {
    const auto& low = kPreviewLadder.back();
    CHECK(low.width == 256);
    CHECK(low.rayGrid == 96);
    CHECK(low.spectralSamples == 3);
    CHECK(kSettled.rayGrid == 384);
    CHECK(kSettled.spectralSamples == 10);
}

TEST_CASE("Frame height follows the sensor's aspect") {
    CHECK(frameHeight(480, 18.0f, 12.0f) == 320);
    CHECK(frameHeight(480, 0.0f, 12.0f) == 320);  // no sensor yet: assume 3:2
    CHECK(frameHeight(10, 18.0f, 1.0f) >= 8);
}

TEST_CASE("Settled ray grid grows with the frame width, within limits") {
    CHECK(settledRayGrid(224) == 384);   // never below the old Designer's MID grid
    CHECK(settledRayGrid(1152) == 864);  // 0.75 rays per pixel across
    CHECK(settledRayGrid(4000) == 1536);
}
