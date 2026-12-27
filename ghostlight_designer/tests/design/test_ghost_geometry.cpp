#include <doctest/doctest.h>

#include "gl/design/ghost_geometry.h"
#include "test_lenses.h"

#include "ghost.h"
#include "lens_calibration.h"
#include "optical_system.h"

#include <chrono>
#include <cmath>

using namespace gl::design;

namespace {

struct Loaded {
    OpticalSystem sys;
    LensCalibration cal;
};

Loaded load(const std::filesystem::path& p) {
    Loaded l;
    REQUIRE(l.sys.load(p.string().c_str()));
    l.cal = calibrate_lens(l.sys);
    return l;
}

constexpr float kHalfW = 18.0f;
constexpr float kHalfH = 10.125f;

// A ghost the viewer could show: inside the frame, smaller than it, and
// measured from enough rays to mean something.
bool visible(const GhostFootprint& g) {
    return g.valid && g.survivors >= 200 && g.halfX < kHalfH && g.halfY < kHalfH &&
           std::abs(g.cx) < kHalfW && std::abs(g.cy) < kHalfH;
}

bool finite(const GhostFootprint& g) {
    return std::isfinite(g.cx) && std::isfinite(g.cy) && std::isfinite(g.halfX) &&
           std::isfinite(g.halfY);
}

}  // namespace

TEST_CASE("The light's angle puts its image where it was placed in the frame") {
    auto l = load(gl::test::helios());
    for (auto [fx, fy] : {std::pair{0.75f, 0.25f}, {0.5f, 0.5f}, {0.2f, 0.7f}}) {
        CAPTURE(fx);
        CAPTURE(fy);
        auto probe = aimProbe(l.sys, l.cal, {fx, fy, kHalfW, kHalfH});
        REQUIRE(probe.has_value());
        CHECK(probe->lightX == doctest::Approx((fx - 0.5f) * 2 * kHalfW).epsilon(0.03).scale(1));
        CHECK(probe->lightY == doctest::Approx((fy - 0.5f) * 2 * kHalfH).epsilon(0.03).scale(1));
    }
}

TEST_CASE("Probe rays cross the stop where they were aimed") {
    auto l = load(gl::test::helios());
    auto probe = aimProbe(l.sys, l.cal, {0.75f, 0.25f, kHalfW, kHalfH});
    REQUIRE(probe.has_value());
    CHECK(probe->aimResidual < 0.01f);  // as a fraction of the stop radius
}

TEST_CASE("Ghosts of an on-axis light are centred and round on a spherical lens") {
    auto l = load(gl::test::helios());
    auto probe = aimProbe(l.sys, l.cal, {0.5f, 0.5f, kHalfW, kHalfH});
    REQUIRE(probe.has_value());
    int valid = 0;
    for (const auto& p : enumerate_ghost_pairs(l.sys)) {
        const auto g = measureGhost(l.sys, *probe, p.surf_a, p.surf_b);
        CHECK(finite(g));
        if (!g.valid) continue;
        ++valid;
        CAPTURE(p.surf_a);
        CAPTURE(p.surf_b);
        CHECK(std::abs(g.cx) < 0.05f);
        CHECK(std::abs(g.cy) < 0.05f);
        CHECK(g.halfX == doctest::Approx(g.halfY).epsilon(0.02));
    }
    CHECK(valid > 10);
}

TEST_CASE("Ghosts lie on the line through the centre and the light") {
    auto l = load(gl::test::helios());
    auto probe = aimProbe(l.sys, l.cal, {0.8f, 0.3f, kHalfW, kHalfH});
    REQUIRE(probe.has_value());
    for (const auto& p : enumerate_ghost_pairs(l.sys)) {
        const auto g = measureGhost(l.sys, *probe, p.surf_a, p.surf_b);
        if (!g.valid) continue;
        // Cross product of ghost centre and light position ~ 0 (rotational symmetry).
        const float cross = g.cx * probe->lightY - g.cy * probe->lightX;
        const float scale = std::hypot(probe->lightX, probe->lightY);
        CHECK(std::abs(cross) / scale < 0.15f + 0.02f * std::hypot(g.cx, g.cy));
    }
}

TEST_CASE("An anamorphic lens gives ghosts with different X and Y sizes") {
    auto l = load(gl::test::venus());
    auto probe = aimProbe(l.sys, l.cal, {0.5f, 0.5f, kHalfW, kHalfH});
    REQUIRE(probe.has_value());
    int stretched = 0;
    for (const auto& p : enumerate_ghost_pairs(l.sys)) {
        const auto g = measureGhost(l.sys, *probe, p.surf_a, p.surf_b);
        CHECK(finite(g));
        if (g.valid && std::abs(g.halfX / g.halfY - 1.0f) > 0.1f) ++stretched;
    }
    CHECK(stretched > 5);
}

TEST_CASE("Ghost measurements never return NaN across the field") {
    for (const auto& path : {gl::test::helios(), gl::test::venus()}) {
        auto l = load(path);
        const auto pairs = enumerate_ghost_pairs(l.sys);
        for (float fx = -0.3f; fx <= 1.31f; fx += 0.4f) {
            for (float fy = -0.3f; fy <= 1.31f; fy += 0.4f) {
                auto probe = aimProbe(l.sys, l.cal, {fx, fy, kHalfW, kHalfH});
                if (!probe) continue;  // light too far out for the lens: reported, not NaN
                CHECK(std::isfinite(probe->lightX));
                CHECK(std::isfinite(probe->lightY));
                for (const auto& p : pairs)
                    CHECK(finite(measureGhost(l.sys, *probe, p.surf_a, p.surf_b)));
            }
        }
    }
}

TEST_CASE("Ghost position as a fraction of the light") {
    GhostFootprint g;
    g.cx = -4.0f;
    g.cy = 2.0f;
    CHECK(fractionOfLight(g, 8.0f, -4.0f) == doctest::Approx(-0.5f));
    CHECK(fractionOfLight(g, 0.0f, 0.0f) == 0.0f);  // light on axis: no direction
}

TEST_CASE("Bundle measure: on-axis ghosts are centred and round on a spherical lens") {
    auto l = load(gl::test::helios());
    int valid = 0;
    for (const auto& p : enumerate_ghost_pairs(l.sys)) {
        const auto g = measureGhostBundle(l.sys, 0.0f, 0.0f, p.surf_a, p.surf_b);
        CHECK(finite(g));
        if (!visible(g)) continue;
        ++valid;
        CAPTURE(p.surf_a);
        CAPTURE(p.surf_b);
        CAPTURE(g.halfX);
        CAPTURE(g.survivors);
        CHECK(std::abs(g.cx) < 0.02f + 0.02f * g.halfX);
        CHECK(std::abs(g.cy) < 0.02f + 0.02f * g.halfY);
        CHECK(g.halfX == doctest::Approx(g.halfY).epsilon(0.03));
    }
    CHECK(valid >= 6);
}

TEST_CASE("Bundle measure: ghosts lie on the line through the centre and the light") {
    auto l = load(gl::test::helios());
    auto probe = aimProbe(l.sys, l.cal, {0.8f, 0.3f, kHalfW, kHalfH});
    REQUIRE(probe.has_value());
    for (const auto& p : enumerate_ghost_pairs(l.sys)) {
        const auto g = measureGhostBundle(l.sys, probe->angleX, probe->angleY, p.surf_a, p.surf_b);
        if (!visible(g)) continue;
        CAPTURE(p.surf_a);
        CAPTURE(p.surf_b);
        CAPTURE(g.cx);
        CAPTURE(g.cy);
        CAPTURE(g.halfX);
        CAPTURE(g.survivors);
        const float cross = g.cx * probe->lightY - g.cy * probe->lightX;
        CHECK(std::abs(cross) / std::hypot(probe->lightX, probe->lightY) <
              0.1f + 0.03f * std::hypot(g.cx, g.cy));
    }
}

TEST_CASE("Bundle measure: anamorphic ghosts differ in X and Y, and never NaN") {
    auto l = load(gl::test::venus());
    int stretched = 0;
    for (const auto& p : enumerate_ghost_pairs(l.sys)) {
        const auto g = measureGhostBundle(l.sys, 0.02f, -0.01f, p.surf_a, p.surf_b);
        CHECK(finite(g));
        if (g.valid && std::abs(g.halfX / g.halfY - 1.0f) > 0.1f) ++stretched;
    }
    CHECK(stretched > 20);
}

TEST_CASE("Bundle measure cost, for the record") {
    for (const auto& path : {gl::test::helios(), gl::test::venus()}) {
        auto l = load(path);
        const auto pairs = enumerate_ghost_pairs(l.sys);
        const auto t0 = std::chrono::steady_clock::now();
        int n = 0;
        for (const auto& p : pairs) {
            if (n++ >= 12) break;
            (void)measureGhostBundle(l.sys, 0.03f, 0.01f, p.surf_a, p.surf_b);
        }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        MESSAGE(path.stem().string() << ": " << ms / 12.0 << " ms per ghost");
    }
}

TEST_CASE("The probe aims far off axis on an anamorphic lens") {
    // The centre of the spawn disc is cut off before the stop here; the probe
    // must find its own way in (found by --bench).
    auto l = load(gl::test::venus());
    for (auto [fx, fy] : {std::pair{0.75f, 0.25f}, {0.8f, 0.5f}, {0.78f, 0.45f}}) {
        CAPTURE(fx);
        CAPTURE(fy);
        const auto probe = aimProbe(l.sys, l.cal, {fx, fy, kHalfW, kHalfH});
        REQUIRE(probe.has_value());
        CHECK(probe->aimResidual < 0.01f);
        CHECK(probe->lightX == doctest::Approx((fx - 0.5f) * 2 * kHalfW).epsilon(0.03).scale(1));
    }
}
