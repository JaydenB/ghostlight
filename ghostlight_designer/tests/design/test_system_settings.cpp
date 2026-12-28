// The shared System Properties settings: defaults are the values the app used
// before M3b, every value can be read and set by path (for scripts and
// commands), and out-of-range values are brought back into range.
#include <doctest/doctest.h>

#include "gl/design/flare_quality.h"
#include "gl/design/system_settings.h"

using namespace gl::design;

TEST_CASE("System settings start at the values used before M3b") {
    const SystemSettings s;
    CHECK_FALSE(s.lens.any());
    CHECK(s.sensor.widthMm == 36.0f);
    CHECK(s.sensor.heightMm == 20.25f);
    CHECK(s.analysis.wavelengthsNm == std::vector<float>{486.13f, 587.56f, 656.27f});
    CHECK(s.analysis.primaryNm() == 587.56f);
    REQUIRE(s.analysis.fields.size() == 3);
    CHECK(s.analysis.fields[2].yDeg == 14.0f);
    CHECK(s.analysis.maxFieldDeg() == 14.0f);

    const auto& r = s.render;
    CHECK(r.ghosts.on);
    CHECK_FALSE(r.veil.on);
    CHECK_FALSE(r.starburst.on);
    CHECK_FALSE(r.edge.on);
    CHECK(r.veilSpread == 0.12f);
    CHECK(r.veilFalloff == 1.5f);
    CHECK(r.starburstScaleTrim == 8.0f);
    CHECK(r.starburstSpectral == 24);
    CHECK(r.starburstGrid == 1024);
    CHECK(r.gateStandoffMm == 5.0f);
    CHECK(r.gateRoughnessRad == 0.08f);
    CHECK_FALSE(r.matteBox.on);
    CHECK_FALSE(r.hurb);

    // Mid is the settled rule from M1: the viewer's width, a ray grid that
    // grows with it, 10 wavelengths.
    const FlareQuality q = settledQuality(r.quality, 800);
    CHECK(q.width == 800);
    CHECK(q.rayGrid == settledRayGrid(800));
    CHECK(q.spectralSamples == 10);
}

TEST_CASE("Quality presets scale the settled rule; Custom uses its numbers") {
    QualitySettings q;
    q.preset = QualityPreset::Draft;
    const FlareQuality draft = settledQuality(q, 1000);
    q.preset = QualityPreset::High;
    const FlareQuality high = settledQuality(q, 1000);
    q.preset = QualityPreset::Mid;
    const FlareQuality mid = settledQuality(q, 1000);
    CHECK(draft.rayGrid < mid.rayGrid);
    CHECK(draft.spectralSamples < mid.spectralSamples);
    CHECK(high.rayGrid > mid.rayGrid);
    CHECK(high.spectralSamples > mid.spectralSamples);
    CHECK(draft.width == 1000);

    q = {QualityPreset::Custom, 200, 6, 512};
    const FlareQuality custom = settledQuality(q, 1000);
    CHECK(custom.width == 512);
    CHECK(custom.rayGrid == 200);
    CHECK(custom.spectralSamples == 6);
    q.width = 0;  // auto
    CHECK(settledQuality(q, 1000).width == 1000);
}

TEST_CASE("Settings read and write by path, enums by name") {
    SystemSettings s;
    std::string error;
    REQUIRE(setSetting(s, "render.matte_box.depth_mm", 90.0, &error));
    CHECK(s.render.matteBox.depthMm == 90.0f);
    CHECK(getSetting(s, "render.matte_box.depth_mm")->get<double>() == doctest::Approx(90.0));

    REQUIRE(setSetting(s, "render.starburst_engine", "mdft", &error));
    CHECK(s.render.starburstEngine == StarburstEngineChoice::Mdft);
    CHECK(getSetting(s, "render.starburst_engine")->get<std::string>() == "mdft");

    REQUIRE(setSetting(s, "lens.f_stop", {{"on", true}, {"value", 5.6}}, &error));
    CHECK(s.lens.fStop.on);
    CHECK(s.lens.fStop.value == doctest::Approx(5.6f));
    REQUIRE(setSetting(s, "lens.shape.blades", 9, &error));
    CHECK(s.lens.shape.blades == 9);

    REQUIRE(setSetting(s, "analysis.fields", nlohmann::json::array({{{"x_deg", 0}, {"y_deg", 20}}}),
                       &error));
    REQUIRE(s.analysis.fields.size() == 1);
    CHECK(s.analysis.fields[0].yDeg == 20.0f);
}

TEST_CASE("Unknown paths and wrong types are refused and change nothing") {
    SystemSettings s;
    const SystemSettings before = s;
    std::string error;
    CHECK_FALSE(setSetting(s, "render.no_such_thing", 1, &error));
    CHECK_FALSE(error.empty());
    CHECK_FALSE(setSetting(s, "render.veil_spread", "wide", &error));
    CHECK_FALSE(setSetting(s, "render.starburst_engine", "laser", &error));
    CHECK_FALSE(getSetting(s, "render.nothing").has_value());
    CHECK(s == before);
}

TEST_CASE("Out-of-range values are clamped, and lists stay usable") {
    SystemSettings s;
    REQUIRE(setSetting(s, "render.veil_falloff", 9.0));
    CHECK(s.render.veilFalloff == 3.0f);
    REQUIRE(setSetting(s, "lens.f_stop.value", 0.1));
    CHECK(s.lens.fStop.value >= 0.5f);
    REQUIRE(setSetting(s, "render.quality.spectral_samples", 500));
    CHECK(s.render.quality.spectralSamples <= 32);

    REQUIRE(setSetting(s, "analysis.wavelengths_nm", nlohmann::json::array()));
    CHECK_FALSE(s.analysis.wavelengthsNm.empty());
    REQUIRE(setSetting(s, "analysis.wavelengths_nm", {500.0, 600.0}));
    REQUIRE(setSetting(s, "analysis.primary", 7));
    CHECK(s.analysis.primary == 1);
    CHECK(s.analysis.primaryNm() == 600.0f);
}

TEST_CASE("JSON round-trips the whole set") {
    SystemSettings s;
    s.lens.shape = {true, 7, 15.0f, 0.2f};
    s.sensor = {"Custom", 30.0f, 15.0f};
    s.analysis.fields.push_back({3.0f, 4.0f});
    s.render.source.shape = SourceShape::Polygon;
    s.render.colour = {1.0f, 0.5f, 0.25f};
    s.render.gateLobe = GateLobeChoice::CauchyIso;
    s.render.quality.preset = QualityPreset::Custom;
    SystemSettings back;
    REQUIRE(fromJson(toJson(s), back));
    CHECK(back == s);
}

TEST_CASE("Sensor presets set the size by name") {
    SensorSettings s;
    REQUIRE(applySensorPreset(s, "Super 35"));
    CHECK(s.preset == "Super 35");
    CHECK(s.widthMm == 24.89f);
    CHECK(s.heightMm == 18.66f);
    CHECK_FALSE(applySensorPreset(s, "Polaroid"));
    CHECK(s.preset == "Super 35");
}

TEST_CASE("Solo and gain don't count as a different render") {
    RenderSettings a, b;
    b.veil.solo = true;
    b.ghosts.gain = 3.0f;
    CHECK_FALSE(a == b);
    CHECK(a.renderedPart() == b.renderedPart());
    b.veil.on = true;
    CHECK_FALSE(a.renderedPart() == b.renderedPart());
}
