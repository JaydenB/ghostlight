#include <doctest/doctest.h>

#include "gl/design/ghost_solver.h"
#include "gl/design/lens_document.h"
#include "gl/design/lens_metrics.h"
#include "test_lenses.h"

#include "ghost.h"
#include "lens_calibration.h"
#include "optical_system.h"

#include <cmath>
#include <random>

using namespace gl::design;

namespace {

constexpr float kHalfW = 18.0f;
constexpr float kHalfH = 10.125f;

struct Fixture {
    LensDocument doc;
    LensCalibration cal;
};

Fixture open(const std::filesystem::path& p) {
    auto d = LensDocument::open(p);
    REQUIRE(d.has_value());
    Fixture f{std::move(*d), {}};
    f.cal = calibrate_lens(*f.doc.snapshot()->system);
    return f;
}

// Visible ghosts (in frame, not huge, well measured) for this light, brightest-ish first.
std::vector<GhostId> visibleGhosts(const LensSnapshot& lens, const LensCalibration& cal,
                                   LightPlacement light) {
    std::vector<GhostId> out;
    const auto probe = aimProbe(*lens.system, cal, light);
    if (!probe) return out;
    for (const auto& p : enumerate_ghost_pairs(*lens.system)) {
        const auto g =
            measureGhostBundle(*lens.system, probe->angleX, probe->angleY, p.surf_a, p.surf_b);
        if (!g.valid || g.survivors < 400 || g.halfX > 8.0f || g.halfY > 8.0f || g.halfX < 0.4f ||
            std::abs(g.cx) > kHalfW * 0.8f || std::abs(g.cy) > kHalfH * 0.8f)
            continue;
        out.push_back({lens.system->surface_ids[p.surf_a], lens.system->surface_ids[p.surf_b]});
    }
    return out;
}

SolverInputs inputs(const Fixture& f, LightPlacement light, GhostId ghost) {
    SolverInputs in;
    in.lens = f.doc.snapshot();
    in.calibration = f.cal;
    in.light = light;
    in.dragged = std::move(ghost);
    return in;
}

bool deltaFinite(const LensDelta& d) {
    for (const auto& e : d)
        if (!std::isfinite(e.value)) return false;
    return true;
}

}  // namespace

TEST_CASE("The solver won't start with the light at the centre") {
    auto f = open(gl::test::helios());
    const LightPlacement light{0.75f, 0.3f, kHalfW, kHalfH};
    const auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
    REQUIRE_FALSE(ghosts.empty());
    std::string why;
    CHECK_FALSE(GhostSolver::start(inputs(f, {0.5f, 0.5f, kHalfW, kHalfH}, ghosts[0]), &why));
    CHECK_FALSE(why.empty());
}

TEST_CASE("Dragging a ghost a little reaches the target, and the render agrees") {
    auto f = open(gl::test::helios());
    const LightPlacement light{0.75f, 0.3f, kHalfW, kHalfH};
    const auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
    REQUIRE_FALSE(ghosts.empty());
    auto solver = GhostSolver::start(inputs(f, light, ghosts[0]));
    REQUIRE(solver.has_value());
    const auto start = solver->startMeasure();
    REQUIRE(start.ok);
    const double target = start.fraction + 0.08;

    GhostSolver::Result r;
    for (int i = 0; i < 10; ++i) r = solver->step(target, start.logSize);
    CAPTURE(start.fraction);
    CAPTURE(r.fraction);
    CHECK_FALSE(r.outOfReach);
    CHECK(std::abs(r.fraction - target) < 0.12);
    CHECK(deltaFinite(r.delta));

    // Apply it like the app does and measure the real (bundle) ghost.
    f.doc.beginGesture("Move ghost");
    REQUIRE(f.doc.updateGesture(r.delta));
    f.doc.endGesture(true);
    const auto& edited = *f.doc.snapshot()->system;
    CHECK(minClearance(edited) >= 0.0);
    const auto probe = aimProbe(edited, f.cal, light);
    REQUIRE(probe.has_value());
    const int a = f.doc.snapshot()->surfaceIndex(ghosts[0].surfA);
    const int b = f.doc.snapshot()->surfaceIndex(ghosts[0].surfB);
    const auto g = measureGhostBundle(edited, probe->angleX, probe->angleY, a, b);
    REQUIRE(g.valid);
    CHECK(fractionOfLight(g, probe->lightX, probe->lightY) ==
          doctest::Approx(r.fraction).epsilon(0.05).scale(1));
    MESSAGE("solve step " << r.ms << " ms, " << solver->variableCount() << " unknowns");
}

// The size handle sits where the viewer measures the ghost's edge, and a
// drag draws the ghost from the solver's result. So what each result reports
// must be the viewer's measure of the lens it hands back, all through a drag.
TEST_CASE("Growing a ghost: each result reports the ghost the viewer will measure") {
    auto f = open(gl::test::helios());
    const LightPlacement light{0.75f, 0.3f, kHalfW, kHalfH};
    const auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
    REQUIRE_FALSE(ghosts.empty());
    auto solver = GhostSolver::start(inputs(f, light, ghosts[0]));
    REQUIRE(solver.has_value());
    const auto start = solver->startMeasure();
    REQUIRE(start.ok);

    // About 20% bigger, in small steps like a drag.
    GhostSolver::Result r;
    for (int i = 1; i <= 20; ++i) r = solver->step(start.fraction, start.logSize + 0.01 * i);
    REQUIRE(r.footprint.valid);
    CHECK(r.logSize - start.logSize > 0.1);  // it did grow

    f.doc.beginGesture("Size ghost");
    REQUIRE(f.doc.updateGesture(r.delta));
    f.doc.endGesture(true);
    const auto& edited = *f.doc.snapshot()->system;
    const auto probe = aimProbe(edited, f.cal, light);
    REQUIRE(probe.has_value());
    const int a = f.doc.snapshot()->surfaceIndex(ghosts[0].surfA);
    const int b = f.doc.snapshot()->surfaceIndex(ghosts[0].surfB);
    const auto g = measureGhostBundle(edited, probe->angleX, probe->angleY, a, b);
    REQUIRE(g.valid);
    CAPTURE(start.logSize);
    CAPTURE(r.logSize);
    CHECK(std::log(std::sqrt(double(g.halfX) * g.halfY)) ==
          doctest::Approx(r.logSize).epsilon(0.01));
    CHECK(g.halfX == doctest::Approx(r.footprint.halfX).epsilon(0.005));
    CHECK(g.cx == doctest::Approx(r.footprint.cx).epsilon(0.005));
}

TEST_CASE("An unreachable target is reported, not faked") {
    auto f = open(gl::test::helios());
    const LightPlacement light{0.75f, 0.3f, kHalfW, kHalfH};
    const auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
    REQUIRE_FALSE(ghosts.empty());
    auto solver = GhostSolver::start(inputs(f, light, ghosts[0]));
    REQUIRE(solver.has_value());
    const auto start = solver->startMeasure();
    GhostSolver::Result r;
    for (int i = 0; i < 5; ++i)
        r = solver->step(start.fraction, start.logSize + 3.0);  // 20x bigger
    CHECK(r.outOfReach);
    CHECK(deltaFinite(r.delta));
    CHECK(std::isfinite(r.fraction));
    CHECK(std::isfinite(r.logSize));
}

TEST_CASE("Locked lenses are left alone") {
    auto f = open(gl::test::helios());
    const LightPlacement light{0.75f, 0.3f, kHalfW, kHalfH};
    const auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
    REQUIRE_FALSE(ghosts.empty());
    auto in = inputs(f, light, ghosts[0]);
    const auto& e0 = f.doc.snapshot()->elements->at(0);
    in.lockedElements = {e0.id};
    auto solver = GhostSolver::start(in);
    REQUIRE(solver.has_value());
    const auto start = solver->startMeasure();
    const auto r = solver->step(start.fraction + 0.1, start.logSize);
    for (const auto& e : r.delta) {
        CHECK(e.id != e0.id);
        CHECK(e.id != e0.surfaceIds.back());
    }
}

TEST_CASE("Keep focal length holds it within 3% on a moderate drag") {
    auto f = open(gl::test::helios());
    const LightPlacement light{0.75f, 0.3f, kHalfW, kHalfH};
    const auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
    REQUIRE_FALSE(ghosts.empty());
    auto in = inputs(f, light, ghosts[0]);
    in.keepFocalLength = true;
    auto solver = GhostSolver::start(in);
    REQUIRE(solver.has_value());
    const auto start = solver->startMeasure();
    GhostSolver::Result r;
    for (int i = 0; i < 6; ++i) r = solver->step(start.fraction + 0.1, start.logSize);
    f.doc.beginGesture("Move ghost");
    REQUIRE(f.doc.updateGesture(r.delta));
    f.doc.endGesture(true);
    const auto before = paraxialFocalLength(*in.lens->system);
    const auto after = paraxialFocalLength(*f.doc.snapshot()->system);
    REQUIRE(after.ok);
    CHECK(after.y == doctest::Approx(before.y).epsilon(0.03));
}

TEST_CASE("Random drags never give NaN, crossed surfaces or more than one undo step") {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<double> df(-0.5, 0.5);
    std::uniform_real_distribution<double> ds(-0.4, 0.4);
    std::uniform_real_distribution<float> dl(0.15f, 0.85f);
    for (const auto& path : {gl::test::helios(), gl::test::venus()}) {
        auto f = open(path);
        // A handful of light positions and their visible ghosts, found once.
        std::vector<std::pair<LightPlacement, std::vector<GhostId>>> scenes;
        for (int i = 0; i < 6; ++i) {
            const LightPlacement light{dl(rng), dl(rng), kHalfW, kHalfH};
            auto ghosts = visibleGhosts(*f.doc.snapshot(), f.cal, light);
            if (!ghosts.empty()) scenes.push_back({light, std::move(ghosts)});
        }
        REQUIRE_FALSE(scenes.empty());
        int drags = 0;
        int refused = 0;
        std::string lastWhy;
        for (int attempt = 0; attempt < 200; ++attempt) {
            const auto& [light, ghosts] = scenes[rng() % scenes.size()];
            std::string why;
            auto solver = GhostSolver::start(inputs(f, light, ghosts[rng() % ghosts.size()]), &why);
            if (!solver) {
                ++refused;
                lastWhy = why;
                continue;
            }
            ++drags;
            const auto start = solver->startMeasure();
            const double tf = start.fraction + df(rng);
            const double ts = start.logSize + ds(rng);
            const auto undoBefore = f.doc.undoCount();
            f.doc.beginGesture("Move ghost");
            for (int i = 0; i < 3; ++i) {
                const auto r = solver->step(tf, ts);
                REQUIRE(deltaFinite(r.delta));
                REQUIRE(std::isfinite(r.fraction));
                REQUIRE(f.doc.updateGesture(r.delta));
                const auto& sys = *f.doc.snapshot()->system;
                CHECK(minClearance(sys) >= 0.0);
                for (const auto& surf : sys.surfaces) {
                    REQUIRE(std::isfinite(surf.radius));
                    REQUIRE(std::isfinite(surf.z));
                }
            }
            f.doc.endGesture(true);
            CHECK(f.doc.undoCount() == undoBefore + 1);
            f.doc.undo();  // next drag starts from the library lens again
        }
        CAPTURE(path.stem().string());
        CAPTURE(lastWhy);
        MESSAGE(path.stem().string() << ": " << drags << " drags, " << refused << " refused");
        CHECK(refused == 0);
    }
}
