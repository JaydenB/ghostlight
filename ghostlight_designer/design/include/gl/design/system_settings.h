#pragma once

#include "gl/design/flare_quality.h"
#include "gl/design/source_sampling.h"

#include "nlohmann/json.hpp"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace gl::design {

// The settings every area of the app shares (System Properties, M3b): what
// the render, the Section view, the spot diagram, the cost card, the ghost
// overlay and the solver all read. Held in the Session, in memory only: a
// new launch starts from these defaults (owner's call). The defaults are the
// values that were hard-coded before M3b, so nothing changes until a setting
// is touched.

// ---- Lens overrides --------------------------------------------------------
// Changes to the lens as every panel sees it, never written to the .lens
// file. Each is off until ticked; off means the lens file's own value.
template <class T>
struct Override {
    bool on = false;
    T value{};
    bool operator==(const Override&) const = default;
};

struct LensOverrides {
    Override<float> fStop{false, 4.0f};  // stops down only, never opens past the lens's widest
    Override<int> blades{false, 6};      // 0 = round
    Override<float> rotationDeg{false, 0.0f};
    Override<float> curvature{false, 0.0f};  // blade curvature, -1..1 (the core's stop field)
    // A greyscale image on the front glass (dust, marks): a matte in the trace
    // and a graded mask in the starburst's pupil, as the core folds it in.
    bool texture = false;
    std::string texturePath;
    float textureSemiDiameterMm = 0.0f;  // 0 = the front surface's clear radius
    bool any() const { return fStop.on || blades.on || rotationDeg.on || curvature.on || texture; }
    bool operator==(const LensOverrides&) const = default;
};

// ---- Sensor ----------------------------------------------------------------
struct SensorPreset {
    const char* name;
    float widthMm;
    float heightMm;
};
// The old System Setup's presets, plus the 16:9 crop of full frame the
// mockups use, which is the default.
inline constexpr std::array<SensorPreset, 10> kSensorPresets{{
    {"Full frame 16:9", 36.0f, 20.25f},
    {"Super 35", 24.89f, 18.66f},
    {"Alexa LF", 36.70f, 25.54f},
    {"Alexa 65", 54.12f, 25.58f},
    {"IMAX 15/70", 70.0f, 48.5f},
    {"Full frame", 35.6f, 23.8f},
    {"VistaVision", 37.72f, 24.92f},
    {"APS-C", 23.6f, 15.6f},
    {"Micro 4/3", 17.3f, 13.0f},
    {"Canon 5D IV", 36.0f, 24.0f},
}};

struct SensorSettings {
    std::string preset = kSensorPresets[0].name;  // "Custom" once a size is typed
    float widthMm = kSensorPresets[0].widthMm;
    float heightMm = kSensorPresets[0].heightMm;
    bool operator==(const SensorSettings&) const = default;
};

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

// ---- Render ----------------------------------------------------------------
// One flare type's row, as on the Nuke node: rendered or not; solo and gain
// only change what is shown (a weight in the viewer's layer mix), so they
// never re-render.
struct FlareType {
    bool on = false;
    bool solo = false;
    float gain = 1.0f;
    bool operator==(const FlareType&) const = default;
};

enum class StarburstEngineChoice { Sprite, Mdft };
enum class GateLobeChoice { Grooved, CauchyIso };
enum class HurbKickChoice { Lorentzian, Gaussian };

// Quality of the settled frame. Mid is the rule the viewer used before M3b
// (width = the viewer's size, ray grid growing with it, 10 wavelengths);
// Draft and High scale it. Custom uses the numbers as given.
enum class QualityPreset { Draft, Mid, High, Custom };

struct QualitySettings {
    QualityPreset preset = QualityPreset::Mid;
    int rayGrid = 384;         // Custom only
    int spectralSamples = 10;  // Custom only
    int width = 0;             // Custom only; 0 = the viewer's size
    bool operator==(const QualitySettings&) const = default;
};

struct MatteBoxSettings {
    bool on = false;
    float depthMm = 60.0f;  // flag plane ahead of the front vertex
    float topMm = 20.0f;    // half-openings from the axis
    float bottomMm = 20.0f;
    float leftMm = 30.0f;
    float rightMm = 30.0f;
    bool operator==(const MatteBoxSettings&) const = default;
};

struct RenderSettings {
    // The light. Its position is the viewer's (Session::lightX/Y).
    SourceSpec source;
    float sourceStops = 0.0f;  // on top of the standard level
    std::array<float, 3> colour{1.0f, 1.0f, 1.0f};

    FlareType ghosts{true};
    FlareType veil;
    FlareType starburst;
    FlareType edge;  // edge flare: the core's film-gate pass

    // Veil (the core's GSF veil).
    float veilSpread = 0.12f;
    float veilFalloff = 1.5f;
    // Starburst.
    StarburstEngineChoice starburstEngine = StarburstEngineChoice::Sprite;
    float starburstScaleTrim = 8.0f;
    int starburstSpectral = 24;
    int starburstGrid = 1024;
    // Edge flare (gate).
    float gateStandoffMm = 5.0f;
    float gateRoughnessRad = 0.08f;
    GateLobeChoice gateLobe = GateLobeChoice::Grooved;
    float gateGrooveAniso = 0.12f;
    float gateGrooveAngleDeg = 0.0f;
    // Edge diffraction in the ghosts.
    bool hurb = false;
    HurbKickChoice hurbKick = HurbKickChoice::Lorentzian;

    MatteBoxSettings matteBox;
    QualitySettings quality;

    bool operator==(const RenderSettings&) const = default;
    // The same settings without what only changes the shown picture (solo
    // and gain): equal when a render would come out the same.
    RenderSettings renderedPart() const;
};

struct SystemSettings {
    LensOverrides lens;
    SensorSettings sensor;
    AnalysisSettings analysis;
    RenderSettings render;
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

// Sets the sensor to a named preset. False if there is none by that name.
bool applySensorPreset(SensorSettings& s, const std::string& name);

// The settled frame's quality for a viewer `viewerWidth` pixels wide.
FlareQuality settledQuality(const QualitySettings& q, int viewerWidth);

const char* qualityPresetName(QualityPreset p);

}  // namespace gl::design
