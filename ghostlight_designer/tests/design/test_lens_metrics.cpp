#include <doctest/doctest.h>

#include "gl/design/ghost_geometry.h"
#include "gl/design/lens_document.h"
#include "gl/design/lens_metrics.h"
#include "gl/design/lens_overrides.h"
#include "test_lenses.h"

#include "lens_calibration.h"
#include "optical_system.h"

#include <cmath>

using namespace gl::design;

namespace {
OpticalSystem load(const std::filesystem::path& p) {
    OpticalSystem s;
    REQUIRE(s.load(p.string().c_str()));
    return s;
}
}  // namespace

TEST_CASE("Paraxial focal length matches the lens and the core's calibration") {
    const auto helios = load(gl::test::helios());
    const auto f = paraxialFocalLength(helios);
    REQUIRE(f.ok);
    CHECK(f.y == doctest::Approx(58.0).epsilon(0.03));
    CHECK(f.x == doctest::Approx(f.y).epsilon(0.001));
    const auto cal = calibrate_lens(helios);
    CHECK(f.y == doctest::Approx(cal.focal_length_y).epsilon(0.02));
}

TEST_CASE("Anamorphic focal lengths differ in X and Y") {
    const auto venus = load(gl::test::venus());
    const auto f = paraxialFocalLength(venus);
    REQUIRE(f.ok);
    const auto cal = calibrate_lens(venus);
    CHECK(f.x == doctest::Approx(cal.focal_length_x).epsilon(0.03));
    CHECK(f.y == doctest::Approx(cal.focal_length_y).epsilon(0.03));
    CHECK(std::abs(f.y / f.x - 1.0) > 0.3);  // a 1.6x squeeze
}

TEST_CASE("Centre blur is small and refocusing never makes it worse") {
    const auto helios = load(gl::test::helios());
    const auto centre = aimProbeAtAngle(helios, 0.0f, 0.0f);
    REQUIRE(centre.has_value());
    const double refocused = probeBlur(helios, *centre, true);
    const double asIs = probeBlur(helios, *centre, false);
    CHECK(std::isfinite(refocused));
    CHECK(refocused > 0.0);
    CHECK(refocused < 0.1);  // mm
    CHECK(refocused <= asIs + 1e-9);
}

TEST_CASE("Dense blur agrees with the probe blur in size, and grows off axis") {
    const auto helios = load(gl::test::helios());
    const auto c = denseBlur(helios, 0.0f, 0.0f, true);
    const auto off = denseBlur(helios, 0.0f, 10.0f * 3.14159265f / 180.0f, false);
    REQUIRE(c.ok);
    REQUIRE(off.ok);
    CHECK(c.rmsMm > 0.0);
    CHECK(c.rmsMm < 0.1);
    CHECK(off.rmsMm > c.rmsMm);
    CHECK(c.raysPassed > 50);
    CHECK(c.raysPassed <= c.raysTotal);
}

TEST_CASE("Clearance is positive for a library lens and zero when surfaces touch") {
    auto doc = LensDocument::open(gl::test::helios());
    REQUIRE(doc.has_value());
    const auto& sys = *doc->snapshot()->system;
    CHECK(minClearance(sys) > 0.0);
    // Close the gap after the first element: the vertices meet.
    const auto& e0 = doc->snapshot()->elements->at(0);
    REQUIRE(doc->apply("close", {{LensEdit::Kind::Gap, e0.surfaceIds.back(), 0.0}}));
    CHECK(minClearance(*doc->snapshot()->system) < 1e-3);
}

TEST_CASE("A face too curved for its clear radius counts as crossing") {
    auto sys = load(gl::test::helios());
    sys.surfaces[0].radius = sys.surfaces[0].semi_aperture * 0.5f;
    CHECK(minClearance(sys) < 0.0);
}

TEST_CASE("Lens length runs from the first vertex to the sensor") {
    const auto helios = load(gl::test::helios());
    CHECK(lensLength(helios) == doctest::Approx(-helios.surfaces.front().z));
}

TEST_CASE("Helios 44 is f/2 with its back focus behind the last vertex") {
    OpticalSystem sys;
    REQUIRE(sys.load(gl::test::helios().string().c_str()));
    CHECK(fNumber(sys) == doctest::Approx(2.0).epsilon(0.05));
    CHECK(backFocus(sys) > 20.0);
    CHECK(backFocus(sys) < lensLength(sys));
    CHECK(entrancePupilRadius(sys) ==
          doctest::Approx(paraxialFocalLength(sys).y / 4.0).epsilon(0.05));
}

TEST_CASE("A front texture with a dark centre doesn't change focal length or f-number") {
    const auto helios = load(gl::test::helios());
    // White with a black pixel on the axis: the ray every probe starts with.
    ApertureImage dirt;
    dirt.width = dirt.height = 33;
    dirt.pixels.assign(33 * 33, 1.0f);
    dirt.pixels[16 * 33 + 16] = 0.0f;
    LensOverrides o;
    o.texturePath = "dirt.png";
    const OpticalSystem dirty = applyLensOverrides(helios, o, &dirt);
    REQUIRE(dirty.surfaces.front().aperture_shape == APERTURE_IMAGE);

    const auto clean = paraxialFocalLength(helios);
    const auto f = paraxialFocalLength(dirty);
    REQUIRE(f.ok);
    CHECK(f.x == clean.x);
    CHECK(f.y == clean.y);
    CHECK(entrancePupilRadius(dirty) == entrancePupilRadius(helios));
    CHECK(fNumber(dirty) == fNumber(helios));
    CHECK(fNumber(dirty) > 1.0);
}
