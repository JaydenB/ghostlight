// The glass and coating catalogues: same files and rules as the old Designer.
#include <doctest/doctest.h>

#include "gl/design/catalogues.h"
#include "gl/design/lens_structure.h"
#include "test_lenses.h"

#include "optical_system.h"

#include <fstream>

using namespace gl::design;

namespace {

std::filesystem::path resources() {
    return GL_RESOURCES_DIR;
}

std::filesystem::path writeTemp(const char* name, const Json& j) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream(p) << j.dump(2);
    return p;
}

}  // namespace

TEST_CASE("The bundled glass catalogue loads all six vendors") {
    std::vector<std::string> problems;
    const auto cat = MaterialCatalogue::load(resources() / "materials", {}, &problems);
    CHECK(problems.empty());
    CHECK(cat.size() == 1413);  // the count in resources/materials/README.md
    CHECK(cat.vendors() ==
          std::vector<std::string>{"CDGM", "Hikari", "Hoya", "LZOS", "Ohara", "Schott"});
    const auto* bk7 = cat.byKey("Schott_N-BK7");
    REQUIRE(bk7);
    CHECK(bk7->displayName == "N-BK7");
    CHECK(bk7->vendor == "Schott");
    REQUIRE(bk7->nd.has_value());
    CHECK(*bk7->nd == doctest::Approx(1.5168).epsilon(1e-4));
    CHECK(cat.byRef("Schott:N-BK7") == bk7);
}

TEST_CASE("Only name, reference and dispersion go into a lens") {
    const auto cat = MaterialCatalogue::load(resources() / "materials");
    const Json entry = cat.byKey("Schott_N-BK7")->lensEntry();
    std::vector<std::string> keys;
    for (auto it = entry.begin(); it != entry.end(); ++it) keys.push_back(it.key());
    CHECK(keys == std::vector<std::string>{"name", "catalogue_ref", "dispersion"});
}

TEST_CASE("nd and Vd come from either dispersion model") {
    const auto cat = MaterialCatalogue::load(resources() / "materials");
    for (const auto& m : cat.all()) {
        if (!m.nd || !m.vd) continue;
        CAPTURE(m.key);
        const auto [nd, vd] = dispersionNdVd(m.dispersion);
        REQUIRE(nd.has_value());
        REQUIRE(vd.has_value());
        CHECK(*nd == doctest::Approx(*m.nd).epsilon(2e-4));
        CHECK(*vd == doctest::Approx(*m.vd).epsilon(5e-3));
    }
    const auto [nd, vd] = dispersionNdVd(Json{{"model", "abbe"}, {"nd", 1.6}, {"vd", 40.0}});
    CHECK(*nd == 1.6);
    CHECK(*vd == 40.0);  // the old lower-case spelling still reads
}

TEST_CASE("Bare glass names resolve to a vendor glass, Schott first") {
    const auto cat = MaterialCatalogue::load(resources() / "materials");
    const auto* m = cat.resolve("N-BK7");
    REQUIRE(m);
    CHECK(m->key == "Schott_N-BK7");
    CHECK(cat.resolve("Custom_1234abcd") == nullptr);
    CHECK(cat.resolve("No such glass") == nullptr);
}

TEST_CASE("The user's glass file adds glasses and wins on a clash") {
    const Json user = {{"format", "ghostlight-material-catalogue"},
                       {"version", {{"major", 1}, {"minor", 0}}},
                       {"source", {{"vendor", "User"}}},
                       {"materials",
                        {{"Schott_N-BK7",
                          {{"display_name", "My BK7"},
                           {"dispersion", {{"model", "abbe"}, {"nd", 1.52}, {"Vd", 64.0}}}}},
                         {"User_Thing",
                          {{"display_name", "Thing"},
                           {"dispersion", {{"model", "abbe"}, {"nd", 1.7}, {"Vd", 30.0}}}}}}}};
    const auto path = writeTemp("gl_user_glass.json", user);
    const auto bundled = MaterialCatalogue::load(resources() / "materials");
    const auto cat = MaterialCatalogue::load(resources() / "materials", path);
    std::filesystem::remove(path);
    CHECK(cat.size() == bundled.size() + 1);
    CHECK(cat.byKey("Schott_N-BK7")->displayName == "My BK7");
    CHECK(cat.byKey("Schott_N-BK7")->vendor == "User");
    CHECK(cat.byKey("User_Thing"));
    // Replaced in place, so the picker order doesn't jump.
    size_t before = 0, after = 0;
    for (size_t i = 0; i < bundled.all().size(); ++i)
        if (bundled.all()[i].key == "Schott_N-BK7") before = i;
    for (size_t i = 0; i < cat.all().size(); ++i)
        if (cat.all()[i].key == "Schott_N-BK7") after = i;
    CHECK(before == after);
}

TEST_CASE("A broken catalogue file is reported and the rest still load") {
    const auto dir = std::filesystem::temp_directory_path() / "gl_broken_catalogue";
    std::filesystem::create_directories(dir);
    std::filesystem::copy_file(resources() / "materials" / "lzos.json", dir / "a_lzos.json",
                               std::filesystem::copy_options::overwrite_existing);
    std::ofstream(dir / "b_broken.json") << "{ not json";
    std::ofstream(dir / "c_wrong.json") << R"({"format": "something else"})";
    std::vector<std::string> problems;
    const auto cat = MaterialCatalogue::load(dir, {}, &problems);
    std::filesystem::remove_all(dir);
    CHECK(problems.size() == 2);
    CHECK(cat.size() == 51);
}

TEST_CASE("Glass search filters by text, vendor and tag") {
    const auto cat = MaterialCatalogue::load(resources() / "materials");
    const auto bk7 = cat.search("n-bk7");
    CHECK(std::any_of(bk7.begin(), bk7.end(), [](auto* m) { return m->key == "Schott_N-BK7"; }));
    for (auto* m : cat.search("", "ohara")) CHECK(m->vendor == "Ohara");
    CHECK(cat.search("", "Ohara").size() == 410);
    CHECK(cat.search("zzzz-no-match").empty());
    for (auto* m : cat.search("", "", "flint"))
        CHECK(std::find(m->tags.begin(), m->tags.end(), "flint") != m->tags.end());
}

TEST_CASE("Custom glass keys and entries") {
    const std::string key = newCustomGlassKey();
    CHECK(key.rfind("Custom_", 0) == 0);
    CHECK(key.size() == 15);
    const Json g = abbeGlass(key, 1.6, 42.0);
    CHECK(g["dispersion"]["model"] == "abbe");
    CHECK(g["dispersion"]["Vd"] == 42.0);
}

TEST_CASE("Every catalogue glass loads in the core when put in a lens") {
    const auto cat = MaterialCatalogue::load(resources() / "materials");
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc.has_value());
    const std::string el = (*doc)["optical_system"][0]["id"];
    size_t loaded = 0;
    for (const auto& m : cat.all()) {
        CAPTURE(m.key);
        Json j = *doc;
        REQUIRE(applyStructural(j, SetMaterial{el, 0, m.key, m.lensEntry()}));
        auto sys = loadSystem(j);
        REQUIRE(sys.has_value());
        if (m.nd) CHECK(sys->surfaces[0].ior == doctest::Approx(*m.nd).epsilon(2e-4));
        ++loaded;
    }
    CHECK(loaded == cat.size());
}

TEST_CASE("The bundled coating presets load and each one loads in a lens") {
    std::vector<std::string> problems;
    const auto cat = CoatingCatalogue::load(resources() / "coatings", {}, &problems);
    CHECK(problems.empty());
    CHECK(cat.size() == 8);
    REQUIRE(cat.byKey("uncoated"));
    CHECK(cat.byKey("uncoated")->vendor == "Built-in");
    CHECK(cat.byKey("uncoated")->payload ==
          Json({{"type", "coating"}, {"model", "simple"}, {"ar_layers", 0}}));

    auto doc = readLensFile(gl::test::helios());
    const std::string s0 = (*doc)["optical_system"][0]["surfaces"][0]["id"];
    for (const auto& c : cat.all()) {
        CAPTURE(c.key);
        Json j = *doc;
        REQUIRE(applyStructural(j, SetCoating{s0, c.payload}));
        REQUIRE(loadSystem(j).has_value());
    }
}

TEST_CASE("The user's coating file wins on a clash and bad entries are skipped") {
    const Json user = {
        {"format", "ghostlight-coating-catalogue"},
        {"version", {{"major", 1}, {"minor", 0}}},
        {"source", "User"},
        {"coatings",
         {{{"key", "uncoated"},
           {"display_name", "Mine"},
           {"payload", {{"type", "coating"}, {"model", "simple"}, {"ar_layers", 3}}}},
          {{"key", "no_payload"}},
          {{"key", "mine"},
           {"payload", {{"type", "coating"}, {"model", "simple"}, {"ar_layers", 1}}}}}}};
    const auto path = writeTemp("gl_user_coatings.json", user);
    const auto cat = CoatingCatalogue::load(resources() / "coatings", path);
    std::filesystem::remove(path);
    CHECK(cat.size() == 9);
    CHECK(cat.byKey("uncoated")->displayName == "Mine");
    CHECK(cat.byKey("uncoated")->vendor == "User");
    CHECK(cat.byKey("mine")->displayName == "mine");
    CHECK_FALSE(cat.byKey("no_payload"));
    CHECK(cat.search("", "user").size() == 2);
}

TEST_CASE("Glasses in a lens are described as the editor shows them") {
    const auto cat = MaterialCatalogue::load(resources() / "materials");
    auto helios = readLensFile(gl::test::helios());
    const std::string key = (*helios)["optical_system"][0]["materials"][0]["glass"];
    const GlassInfo custom =
        describeGlass(*helios, cat, key);  // Helios uses its own Custom_ glasses
    CHECK(custom.custom);
    CHECK(custom.vendor == "Custom");
    REQUIRE(custom.nd.has_value());
    CHECK(*custom.nd > 1.4);
    const GlassInfo bk7 = describeGlass(*helios, cat, "Schott_N-BK7");
    CHECK_FALSE(bk7.custom);
    CHECK(bk7.vendor == "Schott");
    CHECK(bk7.name == "N-BK7");
    CHECK(describeGlass(*helios, cat, "air").air);
}
