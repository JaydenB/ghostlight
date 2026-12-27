#include <doctest/doctest.h>

#include "gl/design/lens_cost.h"
#include "gl/design/lens_document.h"
#include "test_lenses.h"

#include "optical_system.h"

#include <cmath>

using namespace gl::design;

TEST_CASE("An unedited lens costs nothing") {
    auto doc = LensDocument::open(gl::test::helios());
    REQUIRE(doc.has_value());
    const CostCard c = costCard(*doc->snapshot());
    REQUIRE(c.now.ok);
    REQUIRE(c.was.ok);
    CHECK_FALSE(c.changed);
    CHECK(c.now.focalY == doctest::Approx(c.was.focalY));
    CHECK(c.now.blurCentreUm == doctest::Approx(c.was.blurCentreUm));
    CHECK(c.now.blurCentreUm > 0.0);
    CHECK(c.now.blurSideUm > c.now.blurCentreUm);
    CHECK(c.now.lengthMm > 50.0);
    CHECK_FALSE(c.focalWarning);
    CHECK_FALSE(c.blurCentreWarning);
    CHECK_FALSE(c.touching);
}

TEST_CASE("A big change in power changes focal length enough to warn") {
    // (A bend changes a lens's shape, not its power, so it barely moves focal length.)
    auto doc = LensDocument::open(gl::test::helios());
    const auto before = doc->snapshot();
    const std::string id = before->system->surface_ids[0];
    const double r = before->system->surfaces[0].radius;
    REQUIRE(doc->apply("Radius", {{LensEdit::Kind::Radius, id, r * 0.7}}));
    const CostCard c = costCard(*doc->snapshot());
    CHECK(c.changed);
    CHECK(c.focalWarning);
    CHECK(std::abs(c.now.focalY / c.was.focalY - 1.0) > 0.03);
}

TEST_CASE("Closed gaps show as touching") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto& e = doc->snapshot()->elements->at(0);
    REQUIRE(doc->apply("Close", {{LensEdit::Kind::Gap, e.surfaceIds.back(), 0.0}}));
    CHECK(costCard(*doc->snapshot()).touching);
}
