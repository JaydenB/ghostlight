// The viewport's lens shapes must sit where the tracer's surfaces are: every
// ray hit, moved into its surface's own frame, lies on our sag. Sections close,
// picking finds the right face, and the half mesh is cut on the y-z plane.
#include <doctest/doctest.h>

#include "gl/design/ghost_geometry.h"
#include "gl/design/lens_json.h"
#include "gl/design/lens_shape.h"
#include "gl/design/viewport_rays.h"
#include "test_lenses.h"

#include "optical_system.h"
#include "trace.h"

#include <cmath>

using namespace gl::design;

namespace {

struct Loaded {
    std::string name;
    OpticalSystem system;
    LensLayout layout;
};

Loaded load(const std::string& name, const Json& doc) {
    Loaded l;
    l.name = name;
    auto sys = loadSystem(doc);
    REQUIRE(sys);
    l.system = *sys;
    auto layout = readLayout(doc, l.system);
    REQUIRE(layout);
    l.layout = *layout;
    return l;
}

// Helios with a tilted, rolled, shifted element: poses the library never uses.
Json tiltedHelios() {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc);
    auto& els = (*doc)["optical_system"];
    els[1]["transform"]["position"]["x"] = 0.4;
    els[1]["transform"]["position"]["y"] = -0.25;
    els[3]["transform"]["rotation"] = {{"tilt_x", 2.5}, {"tilt_y", -1.7}, {"roll", 20.0}};
    els[3]["transform"]["pivot"] = {{"x", 0.0}, {"y", 0.5}, {"z", 2.0}};
    return *doc;
}

std::vector<Loaded> allLenses() {
    std::vector<Loaded> out;
    for (const auto& p : gl::test::libraryLenses()) {
        auto doc = readLensFile(p);
        REQUIRE(doc);
        out.push_back(load(p.filename().string(), *doc));
    }
    out.push_back(load("tilted Helios (test)", tiltedHelios()));
    return out;
}

const ElementInfo& elementWithGlass(const Loaded& l) {
    for (const auto& e : l.layout.elements)
        if (e.hasGlass) return e;
    return l.layout.elements.front();
}

}  // namespace

TEST_CASE("Every traced hit lies on the viewport's surface, in every lens") {
    int checked = 0;
    for (const auto& l : allLenses()) {
        CAPTURE(l.name);
        const auto& sys = l.system;
        double worst = 0.0;
        for (const float field : {0.0f, 0.06f}) {
            for (float u = -0.6f; u <= 0.61f; u += 0.3f) {
                for (float v = -0.6f; v <= 0.61f; v += 0.3f) {
                    RayPath path;
                    trace_primary_ray(launchRay(sys, field * 0.5f, field, u, v), sys, path);
                    for (const auto& e : path.events) {
                        if (e.status != TraceStatus::OK) break;
                        const Surface& s = sys.surfaces[e.surface_index];
                        const Point3 local =
                            worldToSurface(s, {e.hit_point.x, e.hit_point.y, e.hit_point.z});
                        const double sag = surfaceSag(s, local[0], local[1]);
                        REQUIRE(std::isfinite(sag));
                        worst = std::max(worst, std::abs(local[2] - sag));
                        ++checked;
                    }
                }
            }
        }
        CHECK(worst < 2e-3);  // mm; the tracer works in float
    }
    CHECK(checked > 2000);
}

TEST_CASE("Surface frames go to world and back") {
    const auto l = load("tilted", tiltedHelios());
    for (const auto& s : l.system.surfaces) {
        const Point3 p{1.25, -0.5, 0.75};
        const Point3 back = worldToSurface(s, surfaceToWorld(s, p));
        for (int a = 0; a < 3; ++a) CHECK(back[a] == doctest::Approx(p[a]).epsilon(1e-5));
        const Point3 vertex = surfaceToWorld(s, {0, 0, 0});
        CHECK(vertex[0] == doctest::Approx(s.decenter_x));
        CHECK(vertex[1] == doctest::Approx(s.decenter_y));
        CHECK(vertex[2] == doctest::Approx(s.z));
    }
}

TEST_CASE("A section outlines each glass and picks its faces") {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc);
    const auto l = load("Helios", *doc);
    const auto sec = buildSection(l.system, l.layout.elements, SectionPlane::YZ, 10.125);
    REQUIRE(sec.elements.size() == l.layout.elements.size());
    CHECK(sec.minZ <=
          l.system.surfaces.front().z + 1e-9);  // a convex front face starts at its vertex
    CHECK(sec.maxZ == doctest::Approx(0.0));    // the sensor
    CHECK(sec.maxT >= 10.125);

    int irises = 0;
    for (const auto& se : sec.elements) {
        CAPTURE(se.element);
        if (se.iris) {
            ++irises;
            CHECK(se.pieces.empty());
            CHECK(se.curves.size() == 2);  // two blades
            continue;
        }
        REQUIRE(se.pieces.size() == se.pieceSurfaces.size());
        CHECK(se.meanIor > 1.4);
        for (std::size_t k = 0; k < se.pieces.size(); ++k) {
            const auto [a, b] = se.pieceSurfaces[k];
            // A point on the axis inside the glass picks the lens and the
            // nearer face.
            const double za = l.system.surfaces[a].z, zb = l.system.surfaces[b].z;
            const ShapeHit nearFront = hitSection(sec, {za + 0.2 * (zb - za), 0.0}, 0.01);
            CHECK(nearFront.element == se.element);
            CHECK(nearFront.surface == a);
            const ShapeHit nearBack = hitSection(sec, {za + 0.8 * (zb - za), 0.0}, 0.01);
            CHECK(nearBack.surface == b);
        }
    }
    CHECK(irises == 1);
    // Far from any glass: nothing.
    CHECK_FALSE(hitSection(sec, {sec.minZ - 50.0, 0.0}, 0.5));
    // On a face, within the tolerance: that face.
    const Surface& s0 = l.system.surfaces[0];
    const ShapeHit onFace = hitSection(sec, {s0.z + surfaceSag(s0, 0.0, 5.0), 5.0}, 0.05);
    CHECK(onFace.surface == 0);
}

TEST_CASE("A cylindrical face is curved in one section plane and flat in the other") {
    auto doc = readLensFile(gl::test::venus());
    REQUIRE(doc);
    const auto l = load("Venus", *doc);
    int cylinders = 0;
    for (const auto plane : {SectionPlane::YZ, SectionPlane::XZ}) {
        const auto sec = buildSection(l.system, l.layout.elements, plane, 10.0);
        for (const auto& se : sec.elements)
            for (const auto& c : se.curves) {
                const Surface& s = l.system.surfaces[c.surface];
                if (s.form != FORM_CYLINDRICAL || s.radius == 0.0f) continue;
                double lo = 1e30, hi = -1e30;
                for (const auto& p : c.pts) {
                    lo = std::min(lo, p[0]);
                    hi = std::max(hi, p[0]);
                }
                // CYL_AXIS_Y curves along x, so the x-z cut shows it.
                const bool curvedHere = (s.cyl_axis == CYL_AXIS_Y) == (plane == SectionPlane::XZ);
                if (curvedHere) {
                    CHECK(hi - lo > 1e-3);
                } else {
                    CHECK(hi - lo < 1e-5);
                }
                ++cylinders;
            }
    }
    CHECK(cylinders >= 2);
}

TEST_CASE("Viewport rays: fans reach the sensor, cut rays stop where they are cut") {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc);
    const auto l = load("Helios", *doc);
    const double field = std::atan(10.125 / 58.6);
    const std::vector<float> fdc{486.13f, 587.56f, 656.27f};
    const auto fans = imagingRays(l.system, SectionPlane::YZ, {0.0, field / 2, field}, fdc, 7);
    REQUIRE(fans.rays.size() == 3 * 3 * 7);
    int reached = 0;
    for (const auto& r : fans.rays) {
        REQUIRE(r.pts.size() >= 2);
        if (r.reached) {
            ++reached;
            CHECK(r.pts.back()[2] == doctest::Approx(0.0).epsilon(1e-4));  // on the sensor
            CHECK(r.pts.size() == l.system.surfaces.size() + 2);
        } else {
            CHECK(r.pts.size() <= l.system.surfaces.size() + 1);
            CHECK(r.pts.back()[2] < -1e-3);  // stopped inside the lens
        }
        for (const auto& p : r.pts) CHECK(std::abs(p[0]) < 1e-3);  // a y-z fan stays in its plane
    }
    CHECK(reached > 40);
    // The centre ray of the on-axis d-line fan lands on the axis.
    const auto& centre = fans.rays[1 * 7 + 3];
    REQUIRE(centre.reached);
    CHECK(std::abs(centre.pts.back()[1]) < 1e-3);

    // A ghost fan bounces: its points go back towards the front before landing.
    const auto ghost = ghostRays(l.system, 0.0f, 0.05f, 2, 5, SectionPlane::YZ, 9);
    REQUIRE(ghost.rays.size() == 9);
    bool turnedBack = false;
    for (const auto& r : ghost.rays)
        for (std::size_t i = 2; i < r.pts.size(); ++i)
            turnedBack = turnedBack || (r.pts[i][2] < r.pts[i - 1][2] - 1e-6);
    CHECK(turnedBack);
    CHECK(ghostRays(l.system, 0.0f, 0.0f, 5, 2, SectionPlane::YZ).rays.empty());  // a < b
}

TEST_CASE("Imaging rays follow the fields and wavelengths they are given") {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc);
    const auto l = load("Helios", *doc);
    CHECK(fieldInPlane({0.0f, 10.0f}) == doctest::Approx(10.0 * 3.14159265358979 / 180.0));
    CHECK(fieldInPlane({0.0f, -5.0f}) < 0.0);
    CHECK(fieldInPlane({3.0f, 4.0f}) == doctest::Approx(5.0 * 3.14159265358979 / 180.0));

    // Two fields at one wavelength: 2 fans. The off-axis fan's centre ray
    // lands away from the axis, the on-axis one on it.
    const auto fans = imagingRays(l.system, SectionPlane::YZ, {0.0, 0.15}, {550.0f}, 5);
    REQUIRE(fans.rays.size() == 2 * 1 * 5);
    for (const auto& r : fans.rays) CHECK(r.wavelengthNm == 550.0f);
    REQUIRE(fans.rays[2].reached);
    REQUIRE(fans.rays[5 + 2].reached);
    CHECK(std::abs(fans.rays[2].pts.back()[1]) < 1e-3);
    CHECK(std::abs(fans.rays[5 + 2].pts.back()[1]) > 1.0);
}
