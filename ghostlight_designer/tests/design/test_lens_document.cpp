#include <doctest/doctest.h>

#include "gl/design/lens_document.h"
#include "test_lenses.h"

#include "nlohmann/json.hpp"
#include "optical_system.h"

#include <cmath>
#include <fstream>

using gl::design::LensDocument;
using gl::design::LensEdit;
using nlohmann::json;

namespace {

// Applies the same edit to the .lens JSON and reloads it through the core.
// This is the "commit path" the in-memory edit must match.
OpticalSystem reloadEdited(const std::filesystem::path& lens, const LensEdit& edit) {
    json doc;
    {
        std::ifstream in(lens);
        in >> doc;
    }
    auto& elements = doc["optical_system"];
    for (size_t e = 0; e < elements.size(); ++e) {
        auto& surfaces = elements[e]["surfaces"];
        const bool lastElement = e + 1 == elements.size();
        if (edit.kind == LensEdit::Kind::Bend && elements[e]["id"] == edit.id) {
            for (auto& s : surfaces) {
                const double r = s["form"]["radius"].get<double>();
                const double c = (r == 0.0 ? 0.0 : 1.0 / r) + edit.value / 1000.0;
                s["form"]["radius"] = c == 0.0 ? 0.0 : 1.0 / c;
            }
        }
        for (size_t i = 0; i < surfaces.size(); ++i) {
            auto& s = surfaces[i];
            if (s["id"] != edit.id) continue;
            if (edit.kind == LensEdit::Kind::Radius) s["form"]["radius"] = edit.value;
            if (edit.kind == LensEdit::Kind::Gap) {
                const bool lastSurface = i + 1 == surfaces.size();
                double oldGap = s.value("thickness", 0.0);
                if (lastSurface && !lastElement) {
                    // Inter-element gaps come from element positions.
                    double lastZ = elements[e]["transform"]["position"]["z"].get<double>();
                    for (size_t k = 0; k + 1 < surfaces.size(); ++k)
                        lastZ += surfaces[k].value("thickness", 0.0);
                    oldGap = elements[e + 1]["transform"]["position"]["z"].get<double>() - lastZ;
                } else {
                    s["thickness"] = edit.value;
                }
                const double delta = edit.value - oldGap;
                if (!lastElement)
                    for (size_t k = e + 1; k < elements.size(); ++k)
                        elements[k]["transform"]["position"]["z"] =
                            elements[k]["transform"]["position"]["z"].get<double>() + delta;
            }
        }
    }
    const auto tmp = std::filesystem::temp_directory_path() / "gl_test_edited.lens";
    {
        std::ofstream out(tmp);
        out << doc.dump(1);
    }
    OpticalSystem sys;
    REQUIRE(sys.load(tmp.string().c_str()));
    std::filesystem::remove(tmp);
    return sys;
}

void requireSameGeometry(const OpticalSystem& a, const OpticalSystem& b) {
    REQUIRE(a.surfaces.size() == b.surfaces.size());
    for (size_t i = 0; i < a.surfaces.size(); ++i) {
        CAPTURE(i);
        CHECK(a.surfaces[i].radius == doctest::Approx(b.surfaces[i].radius).epsilon(1e-5));
        CHECK(a.surfaces[i].thickness == doctest::Approx(b.surfaces[i].thickness).epsilon(1e-4));
        CHECK(std::abs(a.surfaces[i].z - b.surfaces[i].z) < 1e-3f);
    }
}

}  // namespace

TEST_CASE("LensDocument opens Helios 44 with its elements") {
    auto doc = LensDocument::open(gl::test::helios());
    REQUIRE(doc.has_value());
    auto snap = doc->snapshot();
    REQUIRE(snap);
    CHECK(snap->name == "Helios 44 58mm f/2");
    CHECK(snap->elements->size() == 5);
    CHECK(snap->system->surfaces.size() == 11);
    const auto& stop = snap->elements->at(2);
    CHECK(stop.isStop);
    CHECK_FALSE(stop.hasGlass);
    CHECK(snap->elements->at(0).hasGlass);
    CHECK(snap->surfaceIndex(snap->system->surface_ids[4]) == 4);
    CHECK(snap->surfaceIndex("no-such-id") == -1);
}

TEST_CASE("Opening a missing file fails cleanly") {
    CHECK_FALSE(LensDocument::open(gl::test::lensDir() / "no_such.lens").has_value());
}

TEST_CASE("Edits match reloading the edited .lens file") {
    for (const auto& path : {gl::test::helios(), gl::test::venus()}) {
        CAPTURE(path.string());
        auto doc = LensDocument::open(path);
        REQUIRE(doc.has_value());
        const auto base = doc->snapshot();
        const auto& ids = base->system->surface_ids;
        const auto& els = *base->elements;

        std::vector<LensEdit> edits = {
            {LensEdit::Kind::Radius, ids[1], base->system->surfaces[1].radius * 1.05},
            {LensEdit::Kind::Gap, ids[0], base->system->surfaces[0].thickness + 0.7},  // in element
            {LensEdit::Kind::Gap, els[0].surfaceIds.back(),
             base->system->surfaces[els[0].surfaceIds.size() - 1].thickness + 1.3},  // between
            {LensEdit::Kind::Gap, ids.back(), base->system->surfaces.back().thickness - 0.4},
            {LensEdit::Kind::Bend, els[0].id, 3.0},
        };
        for (const auto& edit : edits) {
            CAPTURE(static_cast<int>(edit.kind));
            auto fresh = LensDocument::open(path);
            REQUIRE(fresh->apply("edit", {edit}));
            requireSameGeometry(*fresh->snapshot()->system, reloadEdited(path, edit));
        }
    }
}

TEST_CASE("Each apply is one undo step, and redo restores it") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto original = doc->snapshot();
    const auto id = original->system->surface_ids[0];
    REQUIRE(doc->apply("Set radius", {{LensEdit::Kind::Radius, id, 50.0}}));
    REQUIRE(doc->apply("Set radius", {{LensEdit::Kind::Radius, id, 60.0}}));
    CHECK(doc->snapshot()->system->surfaces[0].radius == doctest::Approx(60.0));
    CHECK(doc->snapshot()->revision > original->revision);

    REQUIRE(doc->undo());
    CHECK(doc->snapshot()->system->surfaces[0].radius == doctest::Approx(50.0));
    REQUIRE(doc->undo());
    CHECK(doc->snapshot()->system->surfaces[0].radius == original->system->surfaces[0].radius);
    CHECK_FALSE(doc->undo());
    REQUIRE(doc->redo());
    CHECK(doc->snapshot()->system->surfaces[0].radius == doctest::Approx(50.0));
}

TEST_CASE("A gesture is one undo step however many updates it has") {
    auto doc = LensDocument::open(gl::test::helios());
    const double r0 = doc->snapshot()->system->surfaces[0].radius;
    const auto id = doc->snapshot()->system->surface_ids[0];
    doc->beginGesture("Drag radius");
    for (int i = 1; i <= 20; ++i) doc->updateGesture({{LensEdit::Kind::Radius, id, r0 + i}});
    CHECK(doc->snapshot()->system->surfaces[0].radius == doctest::Approx(r0 + 20));
    CHECK(doc->inGesture());
    doc->endGesture(true);
    CHECK_FALSE(doc->inGesture());
    REQUIRE(doc->undo());
    CHECK(doc->snapshot()->system->surfaces[0].radius == doctest::Approx(r0));
    CHECK_FALSE(doc->undo());
}

TEST_CASE("Gesture updates replace each other instead of adding up") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto el = doc->snapshot()->elements->at(0).id;
    const double r0 = doc->snapshot()->system->surfaces[0].radius;
    doc->beginGesture("Bend");
    doc->updateGesture({{LensEdit::Kind::Bend, el, 2.0}});
    doc->updateGesture({{LensEdit::Kind::Bend, el, 2.0}});
    const double expected = 1.0 / (1.0 / r0 + 2.0 / 1000.0);
    CHECK(doc->snapshot()->system->surfaces[0].radius == doctest::Approx(expected));
    doc->endGesture(true);
}

TEST_CASE("A cancelled or empty gesture leaves no undo step") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto id = doc->snapshot()->system->surface_ids[0];
    const double r0 = doc->snapshot()->system->surfaces[0].radius;
    doc->beginGesture("Drag");
    doc->updateGesture({{LensEdit::Kind::Radius, id, r0 + 5}});
    doc->endGesture(false);
    CHECK(doc->snapshot()->system->surfaces[0].radius == r0);
    CHECK_FALSE(doc->undo());
    doc->beginGesture("Click");
    doc->endGesture(true);
    CHECK_FALSE(doc->undo());
}

TEST_CASE("Invalid edits are refused and change nothing") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto rev = doc->snapshot()->revision;
    const auto id = doc->snapshot()->system->surface_ids[0];
    CHECK_FALSE(doc->apply("bad", {{LensEdit::Kind::Radius, "no-such-id", 10.0}}));
    CHECK_FALSE(doc->apply("bad", {{LensEdit::Kind::Radius, id, std::nan("")}}));
    CHECK_FALSE(doc->apply("bad", {{LensEdit::Kind::Gap, id, -1.0}}));
    CHECK(doc->snapshot()->revision == rev);
    CHECK_FALSE(doc->undo());
}

TEST_CASE("Every snapshot keeps the lens as it was opened") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto first = doc->snapshot();
    REQUIRE(first->original);
    CHECK(first->original == first->system);
    doc->apply("Set radius", {{LensEdit::Kind::Radius, first->system->surface_ids[0], 99.0}});
    CHECK(doc->snapshot()->original == first->original);
    CHECK(doc->snapshot()->system != first->system);
}

TEST_CASE("Snapshots stay unchanged after later edits") {
    auto doc = LensDocument::open(gl::test::helios());
    const auto before = doc->snapshot();
    const double r0 = before->system->surfaces[0].radius;
    doc->apply("Set radius", {{LensEdit::Kind::Radius, before->system->surface_ids[0], 99.0}});
    CHECK(before->system->surfaces[0].radius == r0);
}

TEST_CASE("Two documents never share a revision") {
    auto a = LensDocument::open(gl::test::helios());
    auto b = LensDocument::open(gl::test::helios());
    REQUIRE(a);
    REQUIRE(b);
    CHECK(a->snapshot()->revision != b->snapshot()->revision);
}
