// The flare config is built in one place, and Solo / Off become the core's
// ghost filter on surface indices that follow the lens through edits.
#include <doctest/doctest.h>

#include "gl/design/catalogues.h"
#include "gl/design/flare_settings.h"
#include "gl/design/lens_json.h"
#include "gl/design/lens_structure.h"
#include "test_lenses.h"

#include "lens_calibration.h"
#include "optical_system.h"

#include <cmath>

using namespace gl::design;

namespace {

GhostId ghost(const OpticalSystem& s, int a, int b) {
    return {s.surface_ids[a], s.surface_ids[b]};
}

}  // namespace

TEST_CASE("The flare config carries the request and leaves passes that are off off") {
    FlareRequest r;
    r.lightX = 0.3f;
    r.lightY = 0.7f;
    r.render.sourceStops = 1.0f;
    r.halfW = 12.0f;
    r.halfH = 8.0f;
    r.quality = {640, 300, 10};
    PointFlareConfig cfg = buildFlareConfig(r);
    CHECK(cfg.source_x == 0.3f);
    CHECK(cfg.source_y == 0.7f);
    CHECK(cfg.source_r == doctest::Approx(2.0f * kSourceLevel));
    CHECK(cfg.sensor_half_w == 12.0f);
    CHECK(cfg.sensor_half_h == 8.0f);
    CHECK(cfg.ray_grid == 300);
    CHECK(cfg.spectral_samples == 10);
    CHECK(cfg.flare_gain == kFlareGain);
    CHECK(cfg.pupil_jitter == kPupilJitter);
    CHECK(cfg.output_cs == CS_ACESCG);
    CHECK_FALSE(cfg.diffraction.starburst);
    CHECK_FALSE(cfg.diffraction.veil);
    CHECK_FALSE(cfg.gate.enabled);
    CHECK(cfg.ghost_filter.mode == GhostFilter::Mode::ALL);

    r.render.starburst.on = r.render.veil.on = r.render.edge.on = true;
    cfg = buildFlareConfig(r);
    CHECK(cfg.diffraction.starburst);
    CHECK(cfg.diffraction.scale_trim == 8.0f);  // the old Designer's default, not the core's
    CHECK(cfg.diffraction.spectral_samples == 24);
    CHECK(cfg.diffraction.veil);
    CHECK(cfg.gate.enabled);

    // A preview is ghosts only: the passes wait for the settled frame.
    r.preview = true;
    cfg = buildFlareConfig(r);
    CHECK_FALSE(cfg.diffraction.starburst);
    CHECK_FALSE(cfg.diffraction.veil);
    CHECK_FALSE(cfg.gate.enabled);

    const PointFlareConfig survey = buildSurveyConfig(0.3f, 0.7f, 12.0f, 8.0f);
    CHECK(survey.aov_mode == GhostAovMode::PER_PAIR);
    CHECK(survey.ray_grid == kSurvey.rayGrid);
    CHECK(survey.ghost_filter.mode == GhostFilter::Mode::ALL);
}

TEST_CASE("System Properties' render settings reach the config") {
    FlareRequest r;
    auto& s = r.render;
    s.colour = {1.0f, 0.5f, 0.25f};
    r.render.starburst.on = r.render.veil.on = r.render.edge.on = true;
    s.veilSpread = 0.3f;
    s.veilFalloff = 2.0f;
    s.starburstEngine = StarburstEngineChoice::Mdft;
    s.starburstScaleTrim = 4.0f;
    s.starburstSpectral = 12;
    s.starburstGrid = 2048;
    s.gateStandoffMm = 9.0f;
    s.gateRoughnessRad = 0.2f;
    s.gateLobe = GateLobeChoice::CauchyIso;
    s.gateGrooveAniso = 0.3f;
    s.gateGrooveAngleDeg = 15.0f;
    s.hurb = true;
    s.hurbKick = HurbKickChoice::Gaussian;
    s.matteBox = {true, 80.0f, 10.0f, 12.0f, 20.0f, 22.0f};
    const PointFlareConfig cfg = buildFlareConfig(r);
    CHECK(cfg.source_r == doctest::Approx(kSourceLevel));
    CHECK(cfg.source_g == doctest::Approx(0.5f * kSourceLevel));
    CHECK(cfg.source_b == doctest::Approx(0.25f * kSourceLevel));
    const auto& d = cfg.diffraction;
    CHECK(d.veil_spread == 0.3f);
    CHECK(d.veil_falloff == 2.0f);
    CHECK(d.starburst_engine == StarburstEngine::MDFT);
    CHECK(d.scale_trim == 4.0f);
    CHECK(d.spectral_samples == 12);
    CHECK(d.starburst_grid == 2048);
    CHECK(cfg.gate.standoff_mm == 9.0f);
    CHECK(cfg.gate.roughness_rad == 0.2f);
    CHECK(cfg.gate.lobe == GateLobe::CAUCHY_ISO);
    CHECK(cfg.gate.groove_aniso == 0.3f);
    CHECK(cfg.gate.groove_angle_deg == 15.0f);
    CHECK(d.hurb);
    CHECK(d.hurb_kick == HurbKickDistribution::GAUSSIAN);
    CHECK(d.matte_box.enabled);
    CHECK(d.matte_box.z_front_mm == 80.0f);
    CHECK(d.matte_box.top == 10.0f);
    CHECK(d.matte_box.bottom == 12.0f);
    CHECK(d.matte_box.left == 20.0f);
    CHECK(d.matte_box.right == 22.0f);

    // The matte box blocks light for the ghosts too, so previews keep it;
    // HURB is a settled-frame extra, like the passes.
    r.preview = true;
    const PointFlareConfig preview = buildFlareConfig(r);
    CHECK(preview.diffraction.matte_box.enabled);
    CHECK_FALSE(preview.diffraction.hurb);
}

TEST_CASE("Solo and Off become INCLUDE and EXCLUDE on surface indices") {
    OpticalSystem sys;
    REQUIRE(sys.load(gl::test::helios().string().c_str()));
    REQUIRE(sys.surfaces.size() > 6);

    auto f = ghostFilterFor({}, {}, sys);
    CHECK(f.mode == GhostFilter::Mode::ALL);
    CHECK(f.pairs.empty());

    // Off alone hides those ghosts; the pair is ordered front first either way.
    f = ghostFilterFor({}, {{sys.surface_ids[5], sys.surface_ids[2]}}, sys);
    CHECK(f.mode == GhostFilter::Mode::EXCLUDE);
    REQUIRE(f.pairs.size() == 1);
    CHECK(f.pairs[0] == std::pair{2, 5});

    // Solo shows only the solo ghosts, minus any also Off.
    f = ghostFilterFor({ghost(sys, 2, 5), ghost(sys, 1, 3)}, {ghost(sys, 1, 3)}, sys);
    CHECK(f.mode == GhostFilter::Mode::INCLUDE);
    REQUIRE(f.pairs.size() == 1);
    CHECK(f.pairs[0] == std::pair{2, 5});

    // Every solo ghost Off: INCLUDE nothing.
    f = ghostFilterFor({ghost(sys, 2, 5)}, {ghost(sys, 2, 5)}, sys);
    CHECK(f.mode == GhostFilter::Mode::INCLUDE);
    CHECK(f.pairs.empty());

    // Pairs naming surfaces that are gone are dropped; with no live Solo the
    // Off rule applies.
    f = ghostFilterFor({{"no-such-surface", sys.surface_ids[2]}}, {ghost(sys, 1, 3)}, sys);
    CHECK(f.mode == GhostFilter::Mode::EXCLUDE);
    CHECK(f.pairs == std::vector<std::pair<int, int>>{{1, 3}});
}

TEST_CASE("A solo ghost follows its surfaces when a lens is added in front") {
    auto doc = readLensFile(gl::test::helios());
    REQUIRE(doc);
    auto before = loadSystem(*doc);
    REQUIRE(before);
    const GhostId g = ghost(*before, 2, 5);

    // A new singlet at the front shifts every surface index by 2.
    REQUIRE(applyStructural(*doc, InsertElement{"", newSinglet("New", kDefaultGlassKey, 15.0)}));
    auto after = loadSystem(*doc);
    REQUIRE(after);
    REQUIRE(after->surfaces.size() == before->surfaces.size() + 2);

    const auto f = ghostFilterFor({g}, {}, *after);
    CHECK(f.mode == GhostFilter::Mode::INCLUDE);
    REQUIRE(f.pairs.size() == 1);
    CHECK(f.pairs[0] == std::pair{4, 7});
}

TEST_CASE("A frame renders the source shape when settled and one point while dragging") {
    SourceSpec disk;
    disk.shape = SourceShape::Circle;
    disk.samples = 64;
    CHECK(frameOffsets(disk, false).size() == 64);
    CHECK(frameOffsets(disk, true) == samplePoint());
}

TEST_CASE("An extended light's outline sits around the light, sized by the lens") {
    OpticalSystem sys;
    REQUIRE(sys.load(gl::test::helios().string().c_str()));
    const LensCalibration cal = calibrate_lens(sys);
    SourceSpec rect;
    CHECK(sourceOutlineOnScreen(sys, cal, rect, 0.72f, 0.3f, 18.0f, 10.125f).empty());
    rect.shape = SourceShape::Rect;
    rect.widthDeg = 4.0f;
    rect.heightDeg = 1.5f;
    const auto pts = sourceOutlineOnScreen(sys, cal, rect, 0.72f, 0.3f, 18.0f, 10.125f);
    REQUIRE(pts.size() == 4);
    float cx = 0, cy = 0, minX = 1e9f, maxX = -1e9f;
    for (const auto& p : pts) {
        cx += p[0] / 4;
        cy += p[1] / 4;
        minX = std::min(minX, p[0]);
        maxX = std::max(maxX, p[0]);
    }
    CHECK(cx == doctest::Approx(0.72f).epsilon(0.01));
    CHECK(cy == doctest::Approx(0.3f).epsilon(0.01));
    // 4 degrees on a 58 mm lens is about 4 mm, of a 36 mm frame.
    const float widthMm = (maxX - minX) * 36.0f;
    CHECK(widthMm == doctest::Approx(58.6f * std::tan(4.0f * 3.14159265f / 180.0f)).epsilon(0.1));
}
