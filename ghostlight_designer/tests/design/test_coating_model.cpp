// Coating models as the editor offers them: the old Designer's seven choices,
// starting values, table rules and CSV layouts.
#include <doctest/doctest.h>

#include "gl/design/coating_model.h"
#include "gl/design/lens_structure.h"
#include "test_lenses.h"

#include "optical_system.h"

using namespace gl::design;

TEST_CASE("Every coating model starts from the old values and loads in the core") {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc.has_value());
    const std::string s0 = (*doc)["optical_system"][0]["surfaces"][0]["id"];
    const std::filesystem::path out = std::filesystem::path(GL_SCHEMA_OUT_DIR) / "coating_seeds";
    std::filesystem::create_directories(out);
    for (CoatingUi ui : kCoatingUis) {
        CAPTURE(coatingUiLabel(ui));
        const Json c = seedCoating(ui, 14.75);
        REQUIRE(c.is_object());
        CHECK(coatingUiOf(c) == ui);
        Json j = *doc;
        REQUIRE(applyStructural(j, SetCoating{s0, c}));
        REQUIRE(loadSystem(j).has_value());
        REQUIRE(writeLensFile(
            j, out / (std::string("seed_") + std::to_string(static_cast<int>(ui)) + ".lens")));
    }
    CHECK(seedCoating(CoatingUi::Simple, 1.0)["ar_layers"] == 1);
    CHECK(strengthOf(seedCoating(CoatingUi::Artist, 1.0)) == 0.04);
    CHECK(attenuatorOf(seedCoating(CoatingUi::Attenuator, 14.75)).sigma == doctest::Approx(7.375));
    CHECK(attenuatorOf(seedCoating(CoatingUi::Attenuator, 1.0)).sigma == 1.0);
    CHECK(layersOf(seedCoating(CoatingUi::LayerStack, 1.0))[0].thicknessNm ==
          doctest::Approx(99.6377).epsilon(1e-4));
}

TEST_CASE("No coating reads as Simple, and library coatings are recognised") {
    CHECK(coatingUiOf(nullptr) == CoatingUi::Simple);
    auto venus = readLensFile(gl::test::venus());
    bool artist = false;
    for (const auto& el : (*venus)["optical_system"])
        for (const auto& s : el["surfaces"])
            if (coatingUiOf(modifierOf(s, "coating")) == CoatingUi::Artist) artist = true;
    CHECK(artist);
    auto canon = readLensFile(gl::test::lensDir() / "spherical" / "Canon_100mm.lens");
    bool layers = false;
    for (const auto& el : (*canon)["optical_system"])
        for (const auto& s : el["surfaces"]) {
            const Json c = modifierOf(s, "coating");
            if (coatingUiOf(c) == CoatingUi::LayerStack) {
                layers = true;
                CHECK(!coatingSummary(c).empty());
                CHECK(layersCoating(layersOf(c)) == c);  // read and rebuilt unchanged
            }
        }
    CHECK(layers);
}

TEST_CASE("Tables are sorted and reflectance kept within 0 to 1") {
    const Json c = tableCoating(CoatingUi::Spectral, {{700, 0.5}, {400, 1.7}, {550, -0.2}}, true);
    REQUIRE(c.is_object());
    const auto rows = tableRows(c);
    REQUIRE(rows.size() == 3);
    CHECK(rows[0].key == 400);
    CHECK(rows[0].r == 1.0);
    CHECK(rows[1].r == 0.0);
    CHECK(c["out_of_range"] == "discard");
    CHECK(coatingSummary(c) == "3-pt \xCE\xBB table");
    CHECK(tableCoating(CoatingUi::Spectral, {}, false).is_null());
    const Json a = tableCoating(CoatingUi::Angular, {{95, 0.1}, {0, 0.02}}, false, 1.5);
    CHECK(a["angle_ref_ior"] == 1.5);
    CHECK(tableRows(a).back().key == 90.0);  // angles stay within 0..90
    CHECK_FALSE(a.contains("out_of_range"));
}

TEST_CASE("Grids sort both axes and fill gaps") {
    Grid g{{700, 400}, {60, 0}, {{0.3, 0.1}, {0.4}}};
    const Json c = gridCoating(g, false, 1.0);
    const Grid back = gridOf(c);
    CHECK(back.wavelengthsNm == std::vector<double>{400, 700});
    CHECK(back.anglesDeg == std::vector<double>{0, 60});
    CHECK(back.r[0] == std::vector<double>{0.0, 0.4});  // 400 nm row: angle 0 missing -> 0
    CHECK(back.r[1] == std::vector<double>{0.1, 0.3});
    CHECK(coatingSummary(c) == "2x2 table");
}

TEST_CASE("CSV import reads the old layouts") {
    const auto rows = parseTableCsv("lambda,r\n400, 0.02\n500,0.01\nbad,row\n\n700,0.03\n");
    REQUIRE(rows.size() == 3);
    CHECK(rows[2].key == 700);
    const auto grid = parseGridCsv(",0,30,60\n400,0.02,0.03,0.05\n700,0.01,0.02\n");
    REQUIRE(grid.has_value());
    CHECK(grid->anglesDeg.size() == 3);
    CHECK(grid->wavelengthsNm.size() == 2);
    CHECK(grid->r[1][2] == 0.0);
    CHECK_FALSE(parseGridCsv("just one row").has_value());
}

TEST_CASE("Layer stacks drop empty layers; artist and attenuator stay in range") {
    const auto& mats = thinFilmMaterials();
    CHECK(mats.size() == 6);
    CHECK(layersCoating({{"MgF2", 0.0, mats[0].second}}).is_null());
    const Json two = layersCoating({{"MgF2", 95.0, mats[0].second},
                                    {"ZrO2", 55.0, mats[3].second},
                                    {"x", -1.0, mats[0].second}});
    CHECK(layersOf(two).size() == 2);
    CHECK(coatingSummary(two) == "2 layers");
    const Json art = artistCoating({1.4, -0.1, 0.5}, 2.0);
    CHECK(tintOf(art) == std::array<double, 3>{1.0, 0.0, 0.5});
    CHECK(strengthOf(art) == 1.0);
    const Json att = attenuatorCoating({0.0, -1.0, 0.8, 1.0, 2.0});
    CHECK(att["sigma"] == 1.0);
    CHECK(att["attenuation_background"] == 0.0);
    CHECK(attenuatorOf(att).decenterY == 2.0);
}
