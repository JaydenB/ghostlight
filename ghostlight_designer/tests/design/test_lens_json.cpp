// The .lens JSON as source of truth: round trip, pose bake = loader, and the
// drag path = commit path, over every lens in the library.
#include <doctest/doctest.h>

#include "gl/design/lens_document.h"
#include "gl/design/lens_edit.h"
#include "gl/design/lens_json.h"
#include "gl/design/pose_bake.h"
#include "system_compare.h"
#include "test_lenses.h"

#include "optical_system.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <set>

using namespace gl::design;

namespace {

constexpr double kTol = 2e-6;  // a few float steps, relative (see system_compare.h)

Json readJson(const std::filesystem::path& p) {
    auto doc = readLensFile(p);
    REQUIRE(doc.has_value());
    return *doc;
}

// Helios 44 with the features no library lens uses yet: relative positions,
// tilted and pivoted elements, and both kinds of pivot rig.
Json riggedHelios() {
    Json doc = readJson(gl::test::helios());
    auto& els = doc["optical_system"];
    const std::vector<double> z = resolvedZ(doc);
    els[1]["transform"]["position"]["mode"] = "relative_to_preceding";
    els[1]["transform"]["position"]["z"] = z[1] - z[0];
    els[2]["transform"]["position"]["mode"] = "relative_to_preceding";
    els[2]["transform"]["position"]["z"] = z[2] - z[1];
    els[1]["transform"]["position"]["x"] = 0.15;
    els[3]["transform"]["rotation"] = {{"tilt_x", 1.5}, {"tilt_y", -0.7}, {"roll", 12.0}};
    els[3]["transform"]["pivot"] = {{"x", 0.0}, {"y", 0.5}, {"z", 2.0}};
    doc["pivots"] =
        Json::array({{{"id", newUuid()},
                      {"name", "front group"},
                      {"elements", {els[0]["id"], els[1]["id"]}},
                      {"offset", {{"position", {{"z", 0.3}}}, {"rotation", {{"tilt_y", 0.8}}}}}},
                     {{"id", newUuid()},
                      {"name", "rear"},
                      {"elements", {els[4]["id"]}},
                      {"pivot_point", {{"mode", "manual"}, {"x", 0.0}, {"y", 1.0}, {"z", -40.0}}},
                      {"offset", {{"rotation", {{"roll", 5.0}, {"tilt_x", 0.4}}}}}}});
    return doc;
}

std::vector<std::pair<std::string, Json>> allLenses() {
    std::vector<std::pair<std::string, Json>> out;
    for (const auto& p : gl::test::libraryLenses())
        out.emplace_back(p.filename().string(), readJson(p));
    out.emplace_back("rigged Helios (test)", riggedHelios());
    return out;
}

}  // namespace

TEST_CASE("The library is where the tests expect it") {
    CHECK(gl::test::libraryLenses().size() >= 15);
}

TEST_CASE("Every library lens round-trips through open and save unchanged") {
    const auto dir = std::filesystem::temp_directory_path() / "gl_roundtrip";
    std::filesystem::create_directories(dir);
    for (const auto& path : gl::test::libraryLenses()) {
        CAPTURE(path.filename().string());
        std::string error;
        auto doc = LensDocument::open(path, &error);
        REQUIRE_MESSAGE(doc.has_value(), error);
        CHECK_FALSE(doc->dirty());
        const auto out = dir / path.filename();
        REQUIRE_MESSAGE(doc->save(out, &error), error);
        CHECK(readJson(out) == readJson(path));
        // Key order is kept too, so a diff of the saved file stays small.
        CHECK(readJson(out).dump() == readJson(path).dump());
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("Saving writes two-space JSON with a final newline") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto out = std::filesystem::temp_directory_path() / "gl_format_check.lens";
    REQUIRE(doc->save(out));
    std::ifstream in(out, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    in.close();
    std::filesystem::remove(out);
    REQUIRE(text.size() > 10);
    CHECK(text.substr(0, 4) == "{\n  ");
    CHECK(text.back() == '\n');
}

TEST_CASE("New UUIDs are well formed and different") {
    std::set<std::string> seen;
    for (int i = 0; i < 1000; ++i) {
        const std::string id = newUuid();
        REQUIRE(id.size() == 36);
        CHECK(id[14] == '4');
        CHECK(std::string("89ab").find(id[19]) != std::string::npos);
        seen.insert(id);
    }
    CHECK(seen.size() == 1000);
}

TEST_CASE("Pose bake places every surface where the loader does") {
    gl::test::Worst overall;
    for (const auto& [name, doc] : allLenses()) {
        CAPTURE(name);
        auto loaded = loadSystem(doc);
        REQUIRE(loaded.has_value());
        auto layout = readLayout(doc, *loaded);
        REQUIRE(layout.has_value());

        OpticalSystem baked = *loaded;
        for (auto& s : baked.surfaces) {  // forget the loader's placement
            s.z = 1e6f;
            s.decenter_x = s.decenter_y = 1e6f;
            for (float& r : s.rot) r = 7.0f;
        }
        REQUIRE(bakePoses(baked, *layout));
        gl::test::Worst worst;
        CHECK_MESSAGE(gl::test::sameSystem(baked, *loaded, 1e-7, &worst), worst.what);
        if (worst.value > overall.value) overall = worst;
    }
    MESSAGE("largest difference from the loader: " << overall.value << " " << overall.what);
}

TEST_CASE("Every value edit gives the same lens dragged as committed") {
    using K = LensEdit::Kind;
    size_t checked = 0;
    gl::test::Worst overall;
    for (const auto& [name, doc] : allLenses()) {
        CAPTURE(name);
        auto base = loadSystem(doc);
        REQUIRE(base.has_value());
        auto layout = readLayout(doc, *base);
        REQUIRE(layout.has_value());

        std::vector<LensEdit> edits;
        for (size_t i = 0; i < base->surfaces.size(); ++i) {
            const Surface& s = base->surfaces[i];
            const std::string& id = base->surface_ids[i];
            edits.push_back({K::Radius, id, s.radius == 0.0f ? 400.0 : s.radius * 1.07});
            edits.push_back({K::ClearRadius, id, s.semi_aperture * 0.9});
            const double gap = gapAfter(*base, *layout, id);
            edits.push_back({K::Gap, id, gap + 0.8});
            edits.push_back({K::Gap, id, std::max(0.0, gap - 0.3)});
            if (s.form == FORM_ASPHERE) {
                edits.push_back({K::Conic, id, s.conic_k - 0.2});
                for (int t = 0; t < s.n_asphere_terms; ++t)
                    edits.push_back({K::AsphereTerm, id, s.asphere_terms[t] * 1.1 + 1e-9, t});
            }
        }
        for (const auto& e : layout->elements)
            if (e.hasGlass) {
                edits.push_back({K::Bend, e.id, 2.5});
                edits.push_back({K::Bend, e.id, -4.0});
            }
        // Several edits at once, as the solver sends them.
        LensDelta combo;
        for (size_t k = 0; k < layout->elements.size(); ++k) {
            const auto& e = layout->elements[k];
            if (e.hasGlass) combo.push_back({K::Bend, e.id, 1.0 + k});
            combo.push_back({K::Gap, e.surfaceIds.back(),
                             gapAfter(*base, *layout, e.surfaceIds.back()) + 0.1 * (k + 1)});
        }

        auto check = [&](const LensDelta& delta) {
            OpticalSystem dragged = *base;
            LensLayout draggedLayout = *layout;
            REQUIRE(applyDelta(dragged, draggedLayout, delta));
            Json edited = doc;
            REQUIRE(applyDelta(edited, delta));
            auto committed = loadSystem(edited);
            REQUIRE(committed.has_value());
            gl::test::Worst worst;
            CHECK_MESSAGE(gl::test::sameSystem(dragged, *committed, kTol, &worst), worst.what);
            if (worst.value > overall.value) overall = worst;
            // The committed JSON's layout must also be what the drag left.
            auto relaid = readLayout(edited, *committed);
            REQUIRE(relaid.has_value());
            for (size_t k = 0; k < relaid->elements.size(); ++k)
                CHECK(std::abs(relaid->elements[k].pose.pos[2] -
                               draggedLayout.elements[k].pose.pos[2]) < 1e-3f);
            ++checked;
        };
        for (const auto& e : edits) {
            CAPTURE(static_cast<int>(e.kind));
            CAPTURE(e.id);
            check({e});
        }
        check(combo);
    }
    MESSAGE(checked << " edits checked; largest difference " << overall.value << " ("
                    << overall.what << ")");
}

TEST_CASE("A gap edit leaves the gap where it was asked") {
    auto doc = readJson(gl::test::helios());
    auto sys = loadSystem(doc);
    auto layout = readLayout(doc, *sys);
    const std::string between = (*layout).elements[0].surfaceIds.back();
    REQUIRE(applyDelta(doc, {{LensEdit::Kind::Gap, between, 4.25}}));
    auto after = loadSystem(doc);
    auto afterLayout = readLayout(doc, *after);
    CHECK(gapAfter(*after, *afterLayout, between) == doctest::Approx(4.25).epsilon(1e-5));
    CHECK(gapAfterElement(doc, 0) == doctest::Approx(4.25).epsilon(1e-12));
}

TEST_CASE("Edits keep every element's position mode") {
    Json doc = riggedHelios();
    const auto modes = [](const Json& d) {
        std::vector<std::string> m;
        for (const auto& el : d["optical_system"])
            m.push_back(el["transform"]["position"].value("mode", std::string("absolute")));
        return m;
    };
    const auto before = modes(doc);
    auto sys = loadSystem(doc);
    auto layout = readLayout(doc, *sys);
    REQUIRE(applyDelta(doc, {{LensEdit::Kind::Gap, layout->elements[0].surfaceIds.back(), 3.0},
                             {LensEdit::Kind::Gap, layout->elements[1].surfaceIds.front(), 6.0}}));
    CHECK(modes(doc) == before);
}

TEST_CASE("Invalid value edits are refused on both paths") {
    using K = LensEdit::Kind;
    Json doc = readJson(gl::test::helios());
    auto sys = loadSystem(doc);
    auto layout = readLayout(doc, *sys);
    const std::string id = sys->surface_ids[0];
    const std::vector<LensDelta> bad = {
        {{K::Radius, "no-such-id", 10.0}},
        {{K::Radius, id, std::nan("")}},
        {{K::Gap, id, -1.0}},
        {{K::ClearRadius, id, 0.0}},
        {{K::Conic, id, 1.0}},                     // not an asphere
        {{K::AsphereTerm, id, 1.0, 0}},            // not an asphere
        {{K::Bend, layout->elements[2].id, 1.0}},  // the iris has no glass
    };
    for (const auto& d : bad) {
        OpticalSystem s = *sys;
        LensLayout l = *layout;
        CHECK_FALSE(applyDelta(s, l, d));
        Json j = doc;
        CHECK_FALSE(applyDelta(j, d));
        CHECK(j == doc);
    }
}
