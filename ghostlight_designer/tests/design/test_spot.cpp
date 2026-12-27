// Spot diagrams must match the old Designer's numbers (tests/golden/spot.json,
// exported by tools/export_spot_golden.py from the Python code on main).
// Tolerances: the same core tracer runs underneath, so ray counts are exact,
// centroids agree to 1e-6 mm and RMS to 1e-5 relative.
#include <doctest/doctest.h>

#include "gl/design/spot.h"
#include "test_lenses.h"

#include "nlohmann/json.hpp"
#include "optical_system.h"

#include <fstream>

using namespace gl::design;

TEST_CASE("Spot diagrams match the old Designer's golden numbers") {
    nlohmann::json golden;
    {
        std::ifstream in(std::filesystem::path(GL_GOLDEN_DIR) / "spot.json");
        REQUIRE(in.good());
        in >> golden;
    }
    for (const auto& [name, fields] : golden["lenses"].items()) {
        CAPTURE(name);
        OpticalSystem sys;
        REQUIRE(sys.load((gl::test::lensDir() / name).string().c_str()));
        const auto spot = computeSpot(sys);
        REQUIRE(spot.size() == fields.size());
        for (size_t i = 0; i < spot.size(); ++i) {
            CAPTURE(i);
            const auto& g = fields[i];
            CHECK(spot[i].fieldYDeg == doctest::Approx(g["field_deg"][1].get<double>()));
            CHECK(spot[i].raysTotal == g["rays_total"].get<int>());
            CHECK(spot[i].raysPassed() == g["rays_passed"].get<int>());
            if (!g.contains("rms_mm")) {
                CHECK_FALSE(spot[i].hasRms);
                continue;
            }
            REQUIRE(spot[i].hasRms);
            CHECK(std::abs(spot[i].centroidX - g["centroid_mm"][0].get<double>()) < 1e-6);
            CHECK(std::abs(spot[i].centroidY - g["centroid_mm"][1].get<double>()) < 1e-6);
            CHECK(spot[i].rmsMm == doctest::Approx(g["rms_mm"].get<double>()).epsilon(1e-5));
        }
    }
}

TEST_CASE("Spot points are tagged with their wavelength") {
    OpticalSystem sys;
    REQUIRE(sys.load(gl::test::helios().string().c_str()));
    const auto spot = computeSpot(sys);
    REQUIRE_FALSE(spot.empty());
    const auto& f = spot[0];
    CHECK(f.xs.size() == f.ys.size());
    CHECK(f.xs.size() == f.wavelength.size());
    for (int w : f.wavelength) {
        CHECK(w >= 0);
        CHECK(w < 3);
    }
}
