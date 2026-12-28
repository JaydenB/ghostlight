#pragma once

// The render settings every Ghostlight host shares: the Designer's System
// Properties now, the Nuke and OpenFX plugins later. Each field starts at its
// default in parameters.jsonc (through the generated parameters_defaults.h),
// so a default is changed there, never here. The registry (registry.h) knows
// each field by its id, label and range.

#include "ghostlight/settings/parameters_defaults.h"
#include "ghostlight/settings/source_sampling.h"

#include <array>
#include <string>

namespace ghostlight::settings {

// ---- Lens overrides --------------------------------------------------------
// Changes to the lens as every panel sees it, never written to the .lens
// file. Each is off until ticked; off means the lens file's own value.
template <class T>
struct Override {
    bool on = false;
    T value{};
    bool operator==(const Override& o) const { return on == o.on && value == o.value; }
    bool operator!=(const Override& o) const { return !(*this == o); }
};

// The iris's shape, overridden as one: blades, rotation and curvature.
struct ApertureShape {
    bool on = dflt::lens_shape_on;
    int blades = dflt::lens_shape_blades;  // 0 = round, otherwise 3 or more
    float rotationDeg = dflt::lens_shape_rotation_deg;
    float curvature = dflt::lens_shape_curvature;  // -1..1 (the core's stop field)
    bool operator==(const ApertureShape& o) const {
        return on == o.on && blades == o.blades && rotationDeg == o.rotationDeg &&
               curvature == o.curvature;
    }
    bool operator!=(const ApertureShape& o) const { return !(*this == o); }
};

struct LensOverrides {
    // The aperture's size: stops down only, never opens past the lens's widest.
    Override<float> fStop{dflt::lens_f_stop_on, dflt::lens_f_stop_value};
    ApertureShape shape;
    // A greyscale image on the front glass (dust, marks): a matte in the trace
    // and a graded mask in the starburst's pupil, as the core folds it in.
    // Empty = the lens's own front glass.
    std::string texturePath = dflt::lens_texture_path;
    float textureSemiDiameterMm = dflt::lens_texture_semi_diameter_mm;  // 0 = front clear radius
    bool any() const { return fStop.on || shape.on || !texturePath.empty(); }
    bool operator==(const LensOverrides& o) const {
        return fStop == o.fStop && shape == o.shape && texturePath == o.texturePath &&
               textureSemiDiameterMm == o.textureSemiDiameterMm;
    }
    bool operator!=(const LensOverrides& o) const { return !(*this == o); }
};

// ---- Sensor ----------------------------------------------------------------
// The film back presets, as parameters.jsonc lists them.
using SensorPreset = generated::SensorPresetRow;
inline constexpr const auto& kSensorPresets = generated::sensor_presets;

struct SensorSettings {
    std::string preset = dflt::sensor_preset;  // "Custom" once a size is typed
    float widthMm = dflt::sensor_width_mm;
    float heightMm = dflt::sensor_height_mm;
    bool operator==(const SensorSettings& o) const {
        return preset == o.preset && widthMm == o.widthMm && heightMm == o.heightMm;
    }
    bool operator!=(const SensorSettings& o) const { return !(*this == o); }
};

// ---- Render ----------------------------------------------------------------
// One flare type's row, as on the Nuke node: rendered or not; solo and gain
// only change what is shown (a weight in the viewer's layer mix), so they
// never re-render.
struct FlareType {
    bool on = false;
    bool solo = false;
    float gain = 1.0f;
    bool operator==(const FlareType& o) const {
        return on == o.on && solo == o.solo && gain == o.gain;
    }
    bool operator!=(const FlareType& o) const { return !(*this == o); }
};

// Each choice in declaration order, with the names parameters.jsonc saves.
enum class StarburstEngineChoice { Sprite, Mdft };
inline constexpr const char* kStarburstEngineNames[] = {"sprite", "mdft"};
enum class GateLobeChoice { Grooved, CauchyIso };
inline constexpr const char* kGateLobeNames[] = {"grooved", "cauchy_iso"};
enum class HurbKickChoice { Lorentzian, Gaussian };
inline constexpr const char* kHurbKickNames[] = {"lorentzian", "gaussian"};

// Quality of the settled frame. Mid is the rule the viewer used before M3b
// (width = the viewer's size, ray grid growing with it, 10 wavelengths);
// Draft and High scale it. Custom uses the numbers as given.
enum class QualityPreset { Draft, Mid, High, Custom };
inline constexpr const char* kQualityPresetNames[] = {"draft", "mid", "high", "custom"};

// The defaults, as constants so a name the code doesn't know fails the build.
inline constexpr auto kDefaultStarburstEngine =
    detail::byName<StarburstEngineChoice>(kStarburstEngineNames, dflt::render_starburst_engine);
inline constexpr auto kDefaultGateLobe =
    detail::byName<GateLobeChoice>(kGateLobeNames, dflt::render_gate_lobe);
inline constexpr auto kDefaultHurbKick =
    detail::byName<HurbKickChoice>(kHurbKickNames, dflt::render_hurb_kick);
inline constexpr auto kDefaultQualityPreset =
    detail::byName<QualityPreset>(kQualityPresetNames, dflt::render_quality_preset);

struct QualitySettings {
    QualityPreset preset = kDefaultQualityPreset;
    int rayGrid = dflt::render_quality_ray_grid;                  // Custom only
    int spectralSamples = dflt::render_quality_spectral_samples;  // Custom only
    int width = dflt::render_quality_width;                       // Custom only; 0 = viewer's size
    bool operator==(const QualitySettings& o) const {
        return preset == o.preset && rayGrid == o.rayGrid && spectralSamples == o.spectralSamples &&
               width == o.width;
    }
    bool operator!=(const QualitySettings& o) const { return !(*this == o); }
};

struct MatteBoxSettings {
    bool on = dflt::render_matte_box_on;
    float depthMm = dflt::render_matte_box_depth_mm;  // flag plane ahead of the front vertex
    float topMm = dflt::render_matte_box_top_mm;      // half-openings from the axis
    float bottomMm = dflt::render_matte_box_bottom_mm;
    float leftMm = dflt::render_matte_box_left_mm;
    float rightMm = dflt::render_matte_box_right_mm;
    bool operator==(const MatteBoxSettings& o) const {
        return on == o.on && depthMm == o.depthMm && topMm == o.topMm && bottomMm == o.bottomMm &&
               leftMm == o.leftMm && rightMm == o.rightMm;
    }
    bool operator!=(const MatteBoxSettings& o) const { return !(*this == o); }
};

struct RenderSettings {
    // The light. Its position is the host's (the Designer's Session::lightX/Y).
    SourceSpec source;
    float sourceStops = dflt::render_source_stops;  // on top of the standard level
    std::array<float, 3> colour{dflt::render_colour[0], dflt::render_colour[1],
                                dflt::render_colour[2]};

    FlareType ghosts{dflt::render_ghosts_on, dflt::render_ghosts_solo, dflt::render_ghosts_gain};
    FlareType veil{dflt::render_veil_on, dflt::render_veil_solo, dflt::render_veil_gain};
    FlareType starburst{dflt::render_starburst_on, dflt::render_starburst_solo,
                        dflt::render_starburst_gain};
    // Edge flare: the core's film-gate pass.
    FlareType edge{dflt::render_edge_on, dflt::render_edge_solo, dflt::render_edge_gain};

    // Veil (the core's GSF veil).
    float veilSpread = dflt::render_veil_spread;
    float veilFalloff = dflt::render_veil_falloff;
    // Starburst.
    StarburstEngineChoice starburstEngine = kDefaultStarburstEngine;
    float starburstScaleTrim = dflt::render_starburst_scale_trim;
    int starburstSpectral = dflt::render_starburst_spectral;
    int starburstGrid = dflt::render_starburst_grid;
    // Edge flare (gate).
    float gateStandoffMm = dflt::render_gate_standoff_mm;
    float gateRoughnessRad = dflt::render_gate_roughness_rad;
    GateLobeChoice gateLobe = kDefaultGateLobe;
    float gateGrooveAniso = dflt::render_gate_groove_aniso;
    float gateGrooveAngleDeg = dflt::render_gate_groove_angle_deg;
    // Edge diffraction in the ghosts.
    bool hurb = dflt::render_hurb;
    HurbKickChoice hurbKick = kDefaultHurbKick;

    MatteBoxSettings matteBox;
    QualitySettings quality;

    bool operator==(const RenderSettings& o) const;
    bool operator!=(const RenderSettings& o) const { return !(*this == o); }
    // The same settings without what only changes the shown picture (solo
    // and gain): equal when a render would come out the same.
    RenderSettings renderedPart() const;
};

// Everything the registry covers. A host adds its own beside it (the
// Designer's analysis wavelengths and fields).
struct Settings {
    LensOverrides lens;
    SensorSettings sensor;
    RenderSettings render;
    bool operator==(const Settings& o) const {
        return lens == o.lens && sensor == o.sensor && render == o.render;
    }
    bool operator!=(const Settings& o) const { return !(*this == o); }
};

}  // namespace ghostlight::settings
