// Structural edits (add, delete, move, form, glass, coating, iris) and the
// document's undo, save and dirty state.
#include <doctest/doctest.h>

#include "gl/design/catalogues.h"
#include "gl/design/lens_document.h"
#include "gl/design/lens_structure.h"
#include "test_lenses.h"

#include "optical_system.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

using namespace gl::design;

namespace {

Json helios() {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc.has_value());
    return *doc;
}

const Json kTestGlass = {{"name", "N-BK7"},
                         {"catalogue_ref", "Schott:N-BK7"},
                         {"dispersion",
                          {{"model", "sellmeier"},
                           {"B", {1.03961212, 0.231792344, 1.01046945}},
                           {"C", {0.00600069867, 0.0200179144, 103.560653}}}}};

std::string elementId(const Json& doc, size_t e) {
    return doc["optical_system"][e]["id"].get<std::string>();
}
std::string surfaceId(const Json& doc, size_t e, size_t s) {
    return doc["optical_system"][e]["surfaces"][s]["id"].get<std::string>();
}
size_t elementCount(const Json& doc) {
    return doc["optical_system"].size();
}

bool applyOk(Json& doc, const StructuralEdit& edit) {
    std::string why;
    const bool ok = applyStructural(doc, edit, &why);
    if (ok) {
        auto sys = loadSystem(doc, &why);
        REQUIRE_MESSAGE(sys.has_value(), why);
        REQUIRE(readLayout(doc, *sys).has_value());
    }
    return ok;
}

void requireNoNaN(const OpticalSystem& s) {
    for (const auto& f : s.surfaces) {
        REQUIRE(std::isfinite(f.radius));
        REQUIRE(std::isfinite(f.thickness));
        REQUIRE(std::isfinite(f.z));
        REQUIRE(std::isfinite(f.semi_aperture));
        REQUIRE(std::isfinite(f.ior));
    }
}

}  // namespace

TEST_CASE("Adding a lens after another keeps the rest of the lens in place") {
    Json doc = helios();
    const auto gapsBefore = gapsAfterElements(doc);
    const size_t n = elementCount(doc);
    Json lens = newSinglet("New lens", "Test_BK7", 12.0);
    REQUIRE((applyOk(doc, InsertElement{elementId(doc, 0), lens, {{"Test_BK7", kTestGlass}}})));
    REQUIRE(elementCount(doc) == n + 1);
    CHECK(doc["optical_system"][1]["id"] == lens["id"]);
    CHECK(doc["glass_catalogue"].contains("Test_BK7"));
    const auto gaps = gapsAfterElements(doc);
    CHECK(gaps[0] == doctest::Approx(1.0));
    CHECK(gaps[1] == doctest::Approx(gapsBefore[0]));  // the new lens takes the old gap
    for (size_t k = 1; k < n; ++k) CHECK(gaps[k + 1] == doctest::Approx(gapsBefore[k]));
}

TEST_CASE("Adding a lens at the back keeps the back focal distance") {
    Json doc = helios();
    const double bfd = gapAfterElement(doc, elementCount(doc) - 1);
    REQUIRE((applyOk(doc, InsertElement{elementId(doc, elementCount(doc) - 1),
                                        newSinglet("Rear", "Test_BK7", 10.0),
                                        {{"Test_BK7", kTestGlass}}})));
    CHECK(gapAfterElement(doc, elementCount(doc) - 1) == doctest::Approx(bfd));
    CHECK(gapAfterElement(doc, elementCount(doc) - 2) == doctest::Approx(1.0));
}

TEST_CASE("Adding a lens at the front puts it 1 mm ahead of the first") {
    Json doc = helios();
    const auto z0 = resolvedZ(doc)[0];
    Json lens = newSinglet("Front", "Test_BK7", 15.0);
    REQUIRE((applyOk(doc, InsertElement{"", lens, {{"Test_BK7", kTestGlass}}})));
    CHECK(doc["optical_system"][0]["id"] == lens["id"]);
    CHECK(gapAfterElement(doc, 0) == doctest::Approx(1.0));
    CHECK(resolvedZ(doc)[1] == doctest::Approx(z0));
}

TEST_CASE("A glass not in the lens's list is refused") {
    Json doc = helios();
    const Json before = doc;
    std::string why;
    CHECK_FALSE((applyStructural(doc, InsertElement{"", newSinglet("x", "Nope", 10.0)}, &why)));
    CHECK_FALSE(why.empty());
    CHECK(doc == before);
}

TEST_CASE("Deleting elements") {
    Json doc = helios();
    const auto gaps = gapsAfterElements(doc);
    const size_t n = elementCount(doc);
    SUBCASE("a middle one closes up behind it") {
        REQUIRE((applyOk(doc, DeleteElement{elementId(doc, 1)})));
        CHECK(elementCount(doc) == n - 1);
        CHECK(gapAfterElement(doc, 0) == doctest::Approx(gaps[0]));
    }
    SUBCASE("the last one keeps the back focal distance") {
        REQUIRE((applyOk(doc, DeleteElement{elementId(doc, n - 1)})));
        CHECK(gapAfterElement(doc, n - 2) == doctest::Approx(gaps[n - 1]));
    }
    SUBCASE("the first one leaves the rest where they were") {
        const auto z = resolvedZ(doc);
        REQUIRE((applyOk(doc, DeleteElement{elementId(doc, 0)})));
        CHECK(resolvedZ(doc)[0] == doctest::Approx(z[1]));
    }
    SUBCASE("never the only one") {
        Json one = newLens("One");
        CHECK_FALSE((applyStructural(one, DeleteElement{elementId(one, 0)})));
    }
}

TEST_CASE("Moving an element swaps it with its neighbour, gaps stay put") {
    Json doc = helios();
    const auto gaps = gapsAfterElements(doc);
    const std::string a = elementId(doc, 0), b = elementId(doc, 1);
    REQUIRE((applyOk(doc, MoveElement{a, +1})));
    CHECK(elementId(doc, 0) == b);
    CHECK(elementId(doc, 1) == a);
    const auto after = gapsAfterElements(doc);
    for (size_t k = 0; k < gaps.size(); ++k) CHECK(after[k] == doctest::Approx(gaps[k]));
    CHECK_FALSE((applyStructural(doc, MoveElement{b, -1})));  // already first
}

TEST_CASE("Adding and removing surfaces") {
    Json doc = helios();
    const auto& el0 = doc["optical_system"][0];
    const size_t ns = el0["surfaces"].size();
    const double t0 = el0["surfaces"][0]["thickness"].get<double>();
    SUBCASE("inside the glass splits the thickness") {
        const auto gaps = gapsAfterElements(doc);
        REQUIRE((applyOk(doc, InsertSurface{surfaceId(doc, 0, 0)})));
        const auto& el = doc["optical_system"][0];
        CHECK(el["surfaces"].size() == ns + 1);
        CHECK(el["materials"].size() == ns);
        CHECK(el["surfaces"][0]["thickness"].get<double>() == doctest::Approx(t0 / 2));
        CHECK(el["surfaces"][1]["thickness"].get<double>() == doctest::Approx(t0 / 2));
        CHECK(gapsAfterElements(doc)[0] == doctest::Approx(gaps[0]));
    }
    SUBCASE("after the last face adds glass and pushes the rest back") {
        const auto gaps = gapsAfterElements(doc);
        const auto z = resolvedZ(doc);
        REQUIRE((applyOk(doc, InsertSurface{surfaceId(doc, 0, ns - 1)})));
        CHECK(gapsAfterElements(doc)[0] == doctest::Approx(gaps[0]));
        CHECK(resolvedZ(doc)[1] == doctest::Approx(z[1] + 2.0));
    }
    SUBCASE("deleting one joins its thickness to the one before") {
        REQUIRE((applyOk(doc, InsertSurface{surfaceId(doc, 0, 0)})));
        const std::string added = surfaceId(doc, 0, 1);
        REQUIRE((applyOk(doc, DeleteSurface{added})));
        CHECK(doc["optical_system"][0]["surfaces"][0]["thickness"].get<double>() ==
              doctest::Approx(t0));
        CHECK(doc["optical_system"][0]["surfaces"].size() == ns);
    }
    SUBCASE("deleting the first face leaves the rest in place") {
        Json before = doc;
        auto sys = loadSystem(doc);
        const float z1 = sys->surfaces[1].z;
        REQUIRE((applyOk(doc, DeleteSurface{surfaceId(doc, 0, 0)})));
        auto after = loadSystem(doc);
        CHECK(after->surfaces[0].z == doctest::Approx(z1));
    }
    SUBCASE("an iris keeps its one surface") {
        CHECK_FALSE((applyStructural(doc, DeleteSurface{surfaceId(doc, 2, 0)})));
    }
}

TEST_CASE("Changing a surface's form keeps its radius") {
    Json doc = helios();
    const std::string id = surfaceId(doc, 0, 0);
    const double r = doc["optical_system"][0]["surfaces"][0]["form"]["radius"].get<double>();
    REQUIRE((applyOk(doc, SetForm{id, "asphere", "x", 3})));
    auto sys = loadSystem(doc);
    CHECK(sys->surfaces[0].form == FORM_ASPHERE);
    CHECK(sys->surfaces[0].n_asphere_terms == 3);
    CHECK(sys->surfaces[0].radius == doctest::Approx(r));
    REQUIRE((applyOk(doc, SetForm{id, "cylindrical", "y"})));
    sys = loadSystem(doc);
    CHECK(sys->surfaces[0].form == FORM_CYLINDRICAL);
    CHECK(sys->surfaces[0].cyl_axis == CYL_AXIS_Y);
    REQUIRE((applyOk(doc, SetForm{id, "sphere"})));
    CHECK((doc["optical_system"][0]["surfaces"][0]["form"] ==
           Json({{"type", "sphere"}, {"radius", r}})));
    CHECK_FALSE((applyStructural(doc, SetForm{id, "torus"})));
}

TEST_CASE("Glass, coating, iris and names") {
    Json doc = helios();
    const std::string el = elementId(doc, 0);
    const std::string s0 = surfaceId(doc, 0, 0);

    REQUIRE((applyOk(doc, SetMaterial{el, 0, "Test_BK7", kTestGlass})));
    CHECK(doc["optical_system"][0]["materials"][0]["glass"] == "Test_BK7");
    CHECK(doc["glass_catalogue"]["Test_BK7"] == kTestGlass);
    CHECK_FALSE((applyStructural(doc, SetMaterial{el, 0, "Missing", nullptr})));
    CHECK_FALSE((applyStructural(doc, SetMaterial{el, 5, "Test_BK7", nullptr})));

    const Json artist = {{"type", "coating"}, {"model", "artist"}, {"tint", {0.2, 0.8, 0.4}}};
    REQUIRE((applyOk(doc, SetCoating{s0, artist})));
    CHECK(modifierOf(doc["optical_system"][0]["surfaces"][0], "coating") == artist);
    REQUIRE((applyOk(doc, SetCoating{s0, nullptr})));
    CHECK(modifierOf(doc["optical_system"][0]["surfaces"][0], "coating").is_null());
    CHECK_FALSE((applyStructural(doc, SetCoating{s0, {{"type", "aperture"}}})));

    const std::string iris = surfaceId(doc, 2, 0);
    const Json blades = {
        {"type", "aperture"}, {"shape", "polygon"}, {"blades", 6}, {"rotation_deg", 10.0}};
    REQUIRE((applyOk(doc, SetAperture{iris, blades})));
    auto sys = loadSystem(doc);
    const auto irisAt = std::find(sys->surface_ids.begin(), sys->surface_ids.end(), iris) -
                        sys->surface_ids.begin();
    REQUIRE(irisAt < static_cast<long long>(sys->surfaces.size()));
    CHECK(sys->surfaces[irisAt].aperture_shape == APERTURE_POLYGON);
    CHECK(sys->surfaces[irisAt].aperture_blades == 6);

    REQUIRE((applyOk(doc, SetStop{s0})));
    sys = loadSystem(doc);
    int stops = 0;
    for (const auto& s : sys->surfaces) stops += s.is_stop ? 1 : 0;
    CHECK(stops == 1);
    CHECK(sys->surfaces[0].is_stop);

    REQUIRE((applyOk(doc, SetActive{s0, false})));
    CHECK_FALSE(loadSystem(doc)->surfaces[0].is_active);
    REQUIRE((applyOk(doc, SetActive{s0, true})));
    CHECK_FALSE(doc["optical_system"][0]["surfaces"][0].contains("is_active"));

    REQUIRE((applyOk(doc, RenameElement{el, "Front lens"})));
    CHECK(doc["optical_system"][0]["name"] == "Front lens");
    REQUIRE((applyOk(doc, RenameLens{"My lens"})));
    CHECK(doc["metadata"]["name"] == "My lens");
}

TEST_CASE("A structural edit is one undo step, and undo restores the exact file") {
    auto doc = LensDocument::open(gl::test::helios());
    REQUIRE(doc.has_value());
    const Json original = doc->json();
    std::string why;
    const bool added = doc->apply("Add lens",
                                  InsertElement{elementId(original, 0),
                                                newSinglet("New", "Test_BK7", 10.0),
                                                {{"Test_BK7", kTestGlass}}},
                                  &why);
    REQUIRE_MESSAGE(added, why);
    CHECK(doc->undoCount() == 1);
    CHECK(doc->undoLabel() == "Add lens");
    CHECK(doc->dirty());
    CHECK(doc->snapshot()->elements->size() == 6);
    REQUIRE(doc->undo());
    CHECK(doc->json() == original);
    CHECK_FALSE(doc->dirty());
    CHECK(doc->snapshot()->elements->size() == 5);
    REQUIRE(doc->redo());
    CHECK(doc->snapshot()->elements->size() == 6);
}

TEST_CASE("A refused structural edit changes nothing and says why") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto rev = doc->snapshot()->revision;
    std::string why;
    CHECK_FALSE((doc->apply("Delete", DeleteSurface{"no-such-id"}, &why)));
    CHECK_FALSE(why.empty());
    CHECK(doc->snapshot()->revision == rev);
    CHECK(doc->undoCount() == 0);
}

TEST_CASE("Dirty follows saves and undo") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto id = doc->snapshot()->system->surface_ids[0];
    REQUIRE((doc->apply("Radius", {{LensEdit::Kind::Radius, id, 40.0}})));
    CHECK(doc->dirty());
    const auto out = std::filesystem::temp_directory_path() / "gl_dirty_check.lens";
    REQUIRE(doc->save(out));
    CHECK_FALSE(doc->dirty());
    CHECK(doc->path() == out);
    REQUIRE(doc->undo());
    CHECK(doc->dirty());  // differs from what was saved
    REQUIRE(doc->redo());
    CHECK_FALSE(doc->dirty());
    std::filesystem::remove(out);
}

TEST_CASE("A new lens starts as an iris and can be built up") {
    LensDocument doc = LensDocument::create("Scratch");
    auto snap = doc.snapshot();
    CHECK(snap->name == "Scratch");
    CHECK(snap->path.empty());
    CHECK_FALSE(doc.dirty());  // nothing to lose until it's edited
    CHECK(snap->system->surfaces.size() == 1);
    CHECK(snap->system->surfaces[0].is_stop);
    const std::string iris = snap->elements->at(0).id;
    REQUIRE((doc.apply(
        "Add",
        InsertElement{"", newSinglet("Front", "Test_BK7", 10.0), {{"Test_BK7", kTestGlass}}})));
    REQUIRE((doc.apply(
        "Add",
        InsertElement{iris, newSinglet("Rear", "Test_BK7", 10.0), {{"Test_BK7", kTestGlass}}})));
    snap = doc.snapshot();
    CHECK(snap->elements->size() == 3);
    CHECK(snap->system->surfaces.size() == 5);
    CHECK(snap->elements->at(1).isStop);
}

TEST_CASE("Random edits never break the lens, and undo goes all the way back") {
    // Every library lens, a few hundred random edits each, structural and
    // value edits mixed, with undo and redo along the way.
    constexpr int kSteps = 150;
    std::mt19937 rng(1234);
    size_t applied = 0, refused = 0;
    for (const auto& path : gl::test::libraryLenses()) {
        CAPTURE(path.filename().string());
        auto doc = LensDocument::open(path);
        REQUIRE(doc.has_value());
        const Json original = doc->json();
        for (int step = 0; step < kSteps; ++step) {
            CAPTURE(step);
            const auto snap = doc->snapshot();
            const Json& j = *snap->json;
            const auto& els = *snap->elements;
            const auto& sys = *snap->system;
            auto pick = [&](size_t n) {
                return static_cast<size_t>(rng() % std::max<size_t>(n, 1));
            };
            const size_t e = pick(els.size());
            const std::string eid = els[e].id;
            const std::string sid = sys.surface_ids[pick(sys.surfaces.size())];
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            bool ok = false;
            std::string why;
            switch (rng() % 14) {
                case 0:
                    ok = doc->apply("r", {{LensEdit::Kind::Radius, sid, 20.0 + 200.0 * u(rng)}});
                    break;
                case 1:
                    ok =
                        doc->apply("g", {{LensEdit::Kind::Gap, sid, 0.5 + 3.0 * std::abs(u(rng))}});
                    break;
                case 2:
                    ok = doc->apply("b", {{LensEdit::Kind::Bend, eid, 5.0 * u(rng)}});
                    break;
                case 3:
                    ok = doc->apply("add",
                                    InsertElement{rng() % 2 ? eid : "",
                                                  newSinglet("R", "Test_BK7", 8.0),
                                                  {{"Test_BK7", kTestGlass}}},
                                    &why);
                    break;
                case 4:
                    ok = els.size() > 3 && doc->apply("del", DeleteElement{eid}, &why);
                    break;
                case 5:
                    ok = doc->apply("move", MoveElement{eid, rng() % 2 ? 1 : -1}, &why);
                    break;
                case 6:
                    ok = doc->apply("+s", InsertSurface{sid}, &why);
                    break;
                case 7:
                    ok = doc->apply("-s", DeleteSurface{sid}, &why);
                    break;
                case 8: {
                    static const char* forms[] = {"sphere", "asphere", "cylindrical"};
                    ok = doc->apply("form",
                                    SetForm{sid, forms[rng() % 3], rng() % 2 ? "x" : "y",
                                            static_cast<int>(rng() % 4)},
                                    &why);
                    break;
                }
                case 9: {
                    const auto n = j["optical_system"][e]["materials"].size();
                    ok = n > 0 && doc->apply("glass",
                                             SetMaterial{eid, static_cast<int>(pick(n)), "Test_BK7",
                                                         kTestGlass},
                                             &why);
                    break;
                }
                case 10:
                    ok = doc->undo();
                    break;
                case 11:
                    ok = doc->redo();
                    break;
                case 12:
                    ok = doc->apply("clear", {{LensEdit::Kind::ClearRadius, sid,
                                               3.0 + 10.0 * std::abs(u(rng))}});
                    break;
                case 13: {
                    doc->beginGesture("drag");
                    for (int k = 1; k <= 5; ++k)
                        doc->updateGesture(
                            {{LensEdit::Kind::Bend, eid, 0.5 * k * u(rng)},
                             {LensEdit::Kind::Gap, els[e].surfaceIds.back(), 0.5 + 0.2 * k}});
                    doc->endGesture(true);
                    ok = true;
                    break;
                }
            }
            (ok ? applied : refused)++;
            const auto now = doc->snapshot();
            requireNoNaN(*now->system);
            std::set<std::string> ids(now->system->surface_ids.begin(),
                                      now->system->surface_ids.end());
            REQUIRE(ids.size() == now->system->surface_ids.size());
            REQUIRE(now->json);
            REQUIRE(readLayout(*now->json, *now->system).has_value());
        }
        while (doc->undo()) {
        }
        CHECK(doc->json() == original);  // fewer steps than the 200-step history
    }
    MESSAGE(applied << " random edits applied, " << refused << " refused as invalid");
}

TEST_CASE("Writes edited lenses for the schema check") {
    // ctest's lens_schema test checks these files with tools/validate_lens.py.
    const std::filesystem::path out = GL_SCHEMA_OUT_DIR;
    std::filesystem::create_directories(out);
    for (const auto& f : std::filesystem::directory_iterator(out))  // other tests use subfolders
        if (f.is_regular_file()) std::filesystem::remove(f.path());
    int n = 0;
    auto write = [&](const std::string& name, const Json& doc) {
        REQUIRE(loadSystem(doc).has_value());
        REQUIRE(writeLensFile(doc, out / (std::to_string(n++) + "_" + name + ".lens")));
    };
    for (const auto& path : gl::test::libraryLenses()) {
        auto doc = LensDocument::open(path);
        REQUIRE(doc.has_value());
        REQUIRE(doc->save(out / ("library_" + path.filename().string())));
    }
    write("new", newLens("New"));

    const Json base = helios();
    const std::string e0 = elementId(base, 0), e1 = elementId(base, 1),
                      iris = surfaceId(base, 2, 0);
    const std::string s0 = surfaceId(base, 0, 0), s1 = surfaceId(base, 0, 1);
    const Json glasses = {{"Test_BK7", kTestGlass}};
    const std::vector<std::pair<std::string, StructuralEdit>> edits = {
        {"insert_front", InsertElement{"", newSinglet("F", "Test_BK7", 9.0), glasses}},
        {"insert_middle", InsertElement{e0, newSinglet("M", "Test_BK7", 9.0), glasses}},
        {"insert_iris", InsertElement{e1, newIris(6.0), {}}},
        {"insert_copy", InsertElement{e0, duplicateElement(base["optical_system"][0]), {}}},
        {"delete", DeleteElement{e1}},
        {"move", MoveElement{e0, 1}},
        {"surface_inside", InsertSurface{s0}},
        {"surface_end", InsertSurface{s1}},
        {"surface_delete", DeleteSurface{s0}},
        {"asphere", SetForm{s0, "asphere", "x", 4}},
        {"cylinder", SetForm{s0, "cylindrical", "y"}},
        {"glass", SetMaterial{e0, 0, "Test_BK7", kTestGlass}},
        {"custom_glass",
         SetMaterial{e0, 0, "Custom_0123abcd",
                     Json{{"name", "Custom_0123abcd"},
                          {"dispersion", {{"model", "abbe"}, {"nd", 1.6}, {"Vd", 40.0}}}}}},
        {"coating", SetCoating{s0,
                               {{"type", "coating"},
                                {"model", "artist"},
                                {"tint", {0.2, 0.8, 0.4}},
                                {"strength", 0.05}}}},
        {"uncoated", SetCoating{s0, nullptr}},
        {"blades",
         SetAperture{
             iris,
             {{"type", "aperture"}, {"shape", "polygon"}, {"blades", 7}, {"rotation_deg", 12.0}}}},
        {"stop", SetStop{s1}},
        {"muted", SetActive{s1, false}},
        {"rename", RenameElement{e0, "Front"}},
        {"rename_lens", RenameLens{"Renamed"}},
    };
    for (const auto& [name, edit] : edits) {
        CAPTURE(name);
        Json doc = base;
        std::string why;
        REQUIRE_MESSAGE(applyStructural(doc, edit, &why), why);
        write(name, doc);
    }

    // Every bundled coating preset, put on a surface.
    const auto coatings =
        CoatingCatalogue::load(std::filesystem::path(GL_RESOURCES_DIR) / "coatings");
    REQUIRE(coatings.size() == 8);
    for (const auto& c : coatings.all()) {
        Json doc = base;
        REQUIRE(applyStructural(doc, SetCoating{s0, c.payload}));
        write("coating_" + c.key, doc);
    }

    // A lens built from nothing, as the UI does it.
    LensDocument scratch = LensDocument::create("Built from nothing");
    const std::string irisEl = scratch.snapshot()->elements->at(0).id;
    REQUIRE(
        scratch.apply("Add", InsertElement{"", newSinglet("Front", "Test_BK7", 10.0), glasses}));
    REQUIRE(
        scratch.apply("Add", InsertElement{irisEl, newSinglet("Rear", "Test_BK7", 10.0), glasses}));
    REQUIRE(scratch.apply(
        "Radius", {{LensEdit::Kind::Radius, scratch.snapshot()->system->surface_ids[0], 45.0}}));
    write("scratch", scratch.json());
}
