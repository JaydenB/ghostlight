// Characterisation of the settings as they were before the settings registry
// (ghostlight_settings) took them over: the default JSON, every range limit,
// the enum names, what counts as the rendered part, and the flare config each
// frame_parity case builds. tests/golden/settings_characterisation.json was
// written by this test from the hand-written code; the registry must
// reproduce it exactly. Delete the file to record it again (the test then
// fails once, so a re-record is never silent).
#include <doctest/doctest.h>

#include "gl/design/flare_dump.h"
#include "gl/design/flare_settings.h"
#include "gl/design/system_settings.h"

#include "nlohmann/json.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

using namespace gl::design;
using Json = nlohmann::json;

namespace {

// Every number a setter can reach, each pushed far below and far above its
// range, plus values that land inside it or on a snap rule.
const char* const kNumberPaths[] = {
    "lens.f_stop.value",
    "lens.blades.value",
    "lens.rotation_deg.value",
    "lens.curvature.value",
    "lens.texture_semi_diameter_mm",
    "sensor.width_mm",
    "sensor.height_mm",
    "render.source.width_deg",
    "render.source.height_deg",
    "render.source.rotation_deg",
    "render.source.sides",
    "render.source.samples",
    "render.source_stops",
    "render.ghosts.gain",
    "render.veil.gain",
    "render.starburst.gain",
    "render.edge.gain",
    "render.veil_spread",
    "render.veil_falloff",
    "render.starburst_scale_trim",
    "render.starburst_spectral",
    "render.starburst_grid",
    "render.gate_standoff_mm",
    "render.gate_roughness_rad",
    "render.gate_groove_aniso",
    "render.gate_groove_angle_deg",
    "render.matte_box.depth_mm",
    "render.matte_box.top_mm",
    "render.matte_box.bottom_mm",
    "render.matte_box.left_mm",
    "render.matte_box.right_mm",
    "render.quality.ray_grid",
    "render.quality.spectral_samples",
    "render.quality.width",
};
const double kProbeValues[] = {-1e9, -1.0, 0.0, 0.25, 1.0, 2.0, 2.5, 3.0, 700.0, 1500.0, 1e9};

const char* const kEnumPaths[][5] = {
    {"render.source.shape", "point", "circle", "rect", "square"},
    {"render.starburst_engine", "sprite", "mdft", nullptr, nullptr},
    {"render.gate_lobe", "grooved", "cauchy_iso", nullptr, nullptr},
    {"render.hurb_kick", "lorentzian", "gaussian", nullptr, nullptr},
    {"render.quality.preset", "draft", "mid", "high", "custom"},
};

Json clampTable() {
    Json out = Json::object();
    for (const char* path : kNumberPaths) {
        Json row = Json::array();
        for (double v : kProbeValues) {
            SystemSettings s;
            std::string error;
            REQUIRE_MESSAGE(setSetting(s, path, v, &error), path, ": ", error);
            row.push_back(*getSetting(s, path));
        }
        out[path] = row;
    }
    // A setter can't send NaN through JSON; the struct can hold one.
    SystemSettings s;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    s.lens.fStop.value = s.lens.rotationDeg.value = s.lens.curvature.value = nan;
    s.lens.textureSemiDiameterMm = s.sensor.widthMm = s.sensor.heightMm = nan;
    auto& r = s.render;
    r.source.widthDeg = r.source.heightDeg = r.source.rotationDeg = r.sourceStops = nan;
    r.colour = {nan, nan, nan};
    r.ghosts.gain = r.veil.gain = r.starburst.gain = r.edge.gain = nan;
    r.veilSpread = r.veilFalloff = r.starburstScaleTrim = nan;
    r.gateStandoffMm = r.gateRoughnessRad = r.gateGrooveAniso = r.gateGrooveAngleDeg = nan;
    r.matteBox.depthMm = r.matteBox.topMm = r.matteBox.bottomMm = nan;
    r.matteBox.leftMm = r.matteBox.rightMm = nan;
    clampSettings(s);
    out["nan"] = toJson(s);
    return out;
}

Json enumTable() {
    Json out = Json::object();
    for (const auto& e : kEnumPaths) {
        Json row = Json::array();
        for (int i = 1; i < 5 && e[i]; ++i) {
            SystemSettings s;
            REQUIRE(setSetting(s, e[0], e[i]));
            row.push_back(*getSetting(s, e[0]));
        }
        out[e[0]] = row;
    }
    SystemSettings s;
    REQUIRE(setSetting(s, "render.source.shape", "polygon"));
    out["render.source.shape"].push_back(*getSetting(s, "render.source.shape"));
    return out;
}

// The frame_parity cases, as the settings each one sets on top of a reset.
struct Case {
    const char* name;
    std::vector<std::pair<const char*, Json>> set;
};

std::vector<Case> parityCases() {
    return {
        {"helios_point", {}},
        {"helios_disk_all_passes",
         {{"render.source", {{"shape", "circle"}, {"width_deg", 2.0}, {"samples", 24}}},
          {"render.starburst.on", true},
          {"render.veil.on", true},
          {"render.edge.on", true}}},
        {"helios_matte_box",
         {{"render.matte_box",
           {{"on", true},
            {"depth_mm", 40},
            {"top_mm", 6},
            {"bottom_mm", 6},
            {"left_mm", 9},
            {"right_mm", 9}}}}},
        {"helios_colour", {{"render.colour", {1.0, 0.5, 0.25}}}},
        {"helios_veil",
         {{"render.veil.on", true}, {"render.veil_spread", 0.3}, {"render.veil_falloff", 2.0}}},
        {"helios_mdft",
         {{"render.starburst.on", true},
          {"render.starburst_engine", "mdft"},
          {"render.starburst_grid", 2048},
          {"render.starburst_scale_trim", 4.0}}},
        {"helios_hurb", {{"render.hurb", true}, {"render.hurb_kick", "gaussian"}}},
        {"helios_high", {{"render.quality.preset", "high"}}},
        {"helios_gate",
         {{"render.edge.on", true},
          {"render.gate_standoff_mm", 9.0},
          {"render.gate_roughness_rad", 0.2},
          {"render.gate_lobe", "cauchy_iso"}}},
        {"venus_polygon",
         {{"render.source",
           {{"shape", "polygon"},
            {"width_deg", 3.0},
            {"sides", 5},
            {"rotation_deg", 20.0},
            {"samples", 16}}},
          {"render.starburst.on", true},
          {"render.edge.on", true}}},
        {"display_only",
         {{"render.ghosts.gain", 3.0},
          {"render.veil.solo", true},
          {"render.edge", {{"on", true}, {"gain", 0.5}}}}},
    };
}

Json configTable() {
    Json out = Json::object();
    for (const auto& c : parityCases()) {
        SystemSettings s;
        for (const auto& [path, value] : c.set) {
            std::string error;
            REQUIRE_MESSAGE(setSetting(s, path, value, &error), c.name, " ", path, ": ", error);
        }
        FlareRequest r;
        r.lightX = 0.75f;
        r.lightY = 0.25f;
        r.render = s.render;
        r.halfW = s.sensor.widthMm * 0.5f;
        r.halfH = s.sensor.heightMm * 0.5f;
        r.quality = settledQuality(s.render.quality, 960);
        Json row;
        row["settings"] = toJson(s);
        SystemSettings rendered = s;
        rendered.render = s.render.renderedPart();
        row["rendered_part"] = toJson(rendered);
        row["config"] = Json::parse(flareConfigToJson(buildFlareConfig(r)).dump());
        r.preview = true;
        row["preview_config"] = Json::parse(flareConfigToJson(buildFlareConfig(r)).dump());
        out[c.name] = row;
    }
    return out;
}

Json qualityTable() {
    Json out = Json::object();
    for (const char* preset : {"draft", "mid", "high", "custom"}) {
        SystemSettings s;
        REQUIRE(setSetting(s, "render.quality.preset", preset));
        Json row = Json::array();
        for (int w : {10, 320, 960, 1920, 4000}) {
            const FlareQuality q = settledQuality(s.render.quality, w);
            row.push_back({q.width, q.rayGrid, q.spectralSamples});
        }
        out[preset] = row;
    }
    return out;
}

Json sensorTable() {
    Json out = Json::array();
    for (const auto& p : kSensorPresets) out.push_back({p.name, p.widthMm, p.heightMm});
    return out;
}

}  // namespace

TEST_CASE("Settings match the characterisation recorded before the registry") {
    Json now;
    now["defaults"] = toJson(SystemSettings{});
    now["clamp"] = clampTable();
    now["enums"] = enumTable();
    now["cases"] = configTable();
    now["quality"] = qualityTable();
    now["sensor_presets"] = sensorTable();
    now["source_limits"] = {kSourceSizeMinDeg, kSourceSizeMaxDeg, kSourceSamplesMin,
                            kSourceSamplesMax, kSourceSidesMin, kSourceSidesMax};

    const auto file = std::filesystem::path(GL_GOLDEN_DIR) / "settings_characterisation.json";
    if (!std::filesystem::exists(file)) {
        std::ofstream(file) << now.dump(1) << "\n";
        FAIL("recorded " << file.string() << "; run again to compare");
    }
    Json golden;
    std::ifstream(file) >> golden;
    // Compared value by value so a failure names the setting.
    const Json diff = Json::diff(golden, now);
    CHECK_MESSAGE(diff.empty(), diff.dump(1));
}
