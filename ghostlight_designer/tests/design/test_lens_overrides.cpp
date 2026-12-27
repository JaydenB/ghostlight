// Lens overrides: the f-stop and blades every panel sees, applied to a copy of
// the lens. The lens itself (and so the editors and the saved file) keep
// their own values.
#include <doctest/doctest.h>

#include "gl/design/lens_document.h"
#include "gl/design/lens_metrics.h"
#include "gl/design/lens_overrides.h"
#include "test_lenses.h"

#include "optical_system.h"

#include <algorithm>
#include <cmath>

using namespace gl::design;
using gl::LensPtr;

namespace {

LensPtr open(const std::filesystem::path& p) {
    auto d = LensDocument::open(p);
    REQUIRE(d.has_value());
    return d->snapshot();
}

const Surface& stopOf(const OpticalSystem& s) {
    return *std::find_if(s.surfaces.begin(), s.surfaces.end(),
                         [](const Surface& x) { return x.is_stop; });
}

}  // namespace

TEST_CASE("No override: every panel gets the lens itself") {
    const LensPtr lens = open(gl::test::helios());
    CHECK(withOverrides(lens, LensOverrides{}) == lens);
}

TEST_CASE("The f-stop override reaches the asked f-number and never opens up") {
    for (const auto& path : {gl::test::helios(), gl::test::venus()}) {
        CAPTURE(path.filename().string());
        const LensPtr lens = open(path);
        const double widest = widestFNumber(*lens->system);
        REQUIRE(widest > 0.5);

        LensOverrides o;
        o.fStop = {true, static_cast<float>(widest * 2.0)};
        const OpticalSystem stopped = applyLensOverrides(*lens->system, o);
        CHECK(fNumber(stopped) == doctest::Approx(widest * 2.0).epsilon(0.01));

        o.fStop = {true, static_cast<float>(widest * 0.5)};  // wider than the lens can go
        const OpticalSystem wide = applyLensOverrides(*lens->system, o);
        CHECK(fNumber(wide) == doctest::Approx(widest).epsilon(1e-6));
    }
}

TEST_CASE("Blades, rotation and curvature set the stop's shape") {
    const LensPtr lens = open(gl::test::helios());
    LensOverrides o;
    o.blades = {true, 7};
    o.rotationDeg = {true, 30.0f};
    o.curvature = {true, 0.4f};
    const Surface& stop = stopOf(applyLensOverrides(*lens->system, o));
    CHECK(stop.aperture_shape == APERTURE_POLYGON);
    CHECK(stop.aperture_blades == 7);
    CHECK(stop.aperture_rotation_rad == doctest::Approx(30.0 * 3.14159265358979 / 180.0));
    CHECK(stop.aperture_curvature == doctest::Approx(0.4f));

    o.blades = {true, 0};  // round
    CHECK(stopOf(applyLensOverrides(*lens->system, o)).aperture_shape == APERTURE_CIRCLE);
}

TEST_CASE("The overridden snapshot is new to everything keyed on revision; the lens is untouched") {
    const LensPtr lens = open(gl::test::helios());
    const float ownStop = stopOf(*lens->system).semi_aperture;
    LensOverrides o;
    o.fStop = {true, 8.0f};
    const LensPtr a = withOverrides(lens, o);
    REQUIRE(a != lens);
    CHECK(a->revision != lens->revision);
    CHECK(stopOf(*a->system).semi_aperture < ownStop);
    CHECK(stopOf(a->authoredSystem()).semi_aperture == ownStop);  // the editors' numbers
    CHECK(stopOf(*lens->system).semi_aperture == ownStop);
    // "Before" numbers compare like with like: the lens as opened, overridden.
    CHECK(stopOf(*a->original).semi_aperture < stopOf(*lens->original).semi_aperture);
    CHECK(a->path == lens->path);
    CHECK(a->elements == lens->elements);

    const LensPtr b = withOverrides(lens, o);
    CHECK(b->revision != a->revision);
}
