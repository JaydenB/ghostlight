#pragma once

#include "gl/design/flare_quality.h"
#include "gl/design/source_sampling.h"

#include "ghostlight/settings/settings_json.h"
#include "ghostlight/settings/types.h"

#include "nlohmann/json.hpp"

#include <optional>
#include <string>
#include <vector>

namespace gl::design {

// The settings every area of the app shares (System Properties, M3b): what
// the render, the Section view, the spot diagram, the cost card, the ghost
// overlay and the solver all read. Held in the Session, in memory only: a
// new launch starts from these defaults (owner's call).
//
// The lens overrides, sensor and render settings are ghostlight_settings',
// declared in ghostlight_settings/parameters.jsonc (labels, ranges, defaults
// and the System Properties layout) and shared with the plugins. The
// analysis lists are the Designer's own, below.

using ghostlight::settings::ApertureShape;
using ghostlight::settings::FlareType;
using ghostlight::settings::GateLobeChoice;
using ghostlight::settings::HurbKickChoice;
using ghostlight::settings::kSensorPresets;
using ghostlight::settings::LensOverrides;
using ghostlight::settings::MatteBoxSettings;
using ghostlight::settings::Override;
using ghostlight::settings::QualityPreset;
using ghostlight::settings::QualitySettings;
using ghostlight::settings::RenderSettings;
using ghostlight::settings::SensorPreset;
using ghostlight::settings::SensorSettings;
using ghostlight::settings::StarburstEngineChoice;
using ghostlight::settings::applySensorPreset;

// ---- Analysis --------------------------------------------------------------
struct Field {
    float xDeg = 0.0f;
    float yDeg = 0.0f;
    bool operator==(const Field&) const = default;
};

// Wavelengths and fields for the spot diagram, the Section's rays, the cost
// card and the paraxial numbers. The render's spectrum is the core's own
// 400-700 nm and doesn't follow these.
struct AnalysisSettings {
    std::vector<float> wavelengthsNm{486.13f, 587.56f, 656.27f};  // F, d, C
    int primary = 1;                                              // index into wavelengthsNm
    std::vector<Field> fields{{0.0f, 0.0f}, {0.0f, 7.0f}, {0.0f, 14.0f}};
    float primaryNm() const { return wavelengthsNm.at(primary); }
    float maxFieldDeg() const;  // the largest field off the axis
    bool operator==(const AnalysisSettings&) const = default;
};

// lens, sensor and render (ghostlight_settings), plus analysis.
struct SystemSettings : ghostlight::settings::Settings {
    AnalysisSettings analysis;
    bool operator==(const SystemSettings&) const = default;
};

// Brings every value into its range (and keeps lists non-empty, the primary
// a valid index). Setters call it; the panel's widgets use the same ranges.
void clampSettings(SystemSettings& s);

// The whole set as JSON, enums as names. For scripts, commands and dumps.
nlohmann::json toJson(const SystemSettings& s);
// Back from JSON. Missing keys keep their defaults. False with `error` set on
// a wrong type or unknown name; `s` is unchanged then.
bool fromJson(const nlohmann::json& j, SystemSettings& s, std::string* error = nullptr);

// One value by dotted path, e.g. "render.matte_box.depth_mm".
std::optional<nlohmann::json> getSetting(const SystemSettings& s, const std::string& path);
// Sets one value by dotted path, then clamps. False with `error` set for an
// unknown path or a value of the wrong type.
bool setSetting(SystemSettings& s, const std::string& path, const nlohmann::json& value,
                std::string* error = nullptr);

const char* qualityPresetName(QualityPreset p);

}  // namespace gl::design
