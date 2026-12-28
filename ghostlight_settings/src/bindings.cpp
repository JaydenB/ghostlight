// The one place an id from parameters.jsonc meets its field in Settings. A new
// setting needs a field in types.h, a block in parameters.jsonc and a line
// here; the registry refuses to load if the three disagree.
#include "bindings.h"

#include <iterator>

namespace ghostlight::settings::detail {

namespace {

#define GLS_FIELD(member) +[](Settings& s) { return &s.member; }
#define GLS_CHOICE(member, names)                                                  \
    ChoiceRef {                                                                    \
        +[](const Settings& s) { return static_cast<int>(s.member); },             \
            +[](Settings& s, int v) { s.member = static_cast<decltype(s.member)>(v); }, \
            names, static_cast<int>(std::size(names))                              \
    }

}  // namespace

const std::vector<std::pair<const char*, Ref>>& bindings() {
    static const std::vector<std::pair<const char*, Ref>> table = {
        // Lens overrides
        {"lens.f_stop", GLS_FIELD(lens.fStop)},
        {"lens.shape.on", GLS_FIELD(lens.shape.on)},
        {"lens.shape.blades", GLS_FIELD(lens.shape.blades)},
        {"lens.shape.rotation_deg", GLS_FIELD(lens.shape.rotationDeg)},
        {"lens.shape.curvature", GLS_FIELD(lens.shape.curvature)},
        {"lens.texture_path", GLS_FIELD(lens.texturePath)},
        {"lens.texture_semi_diameter_mm", GLS_FIELD(lens.textureSemiDiameterMm)},
        // Sensor
        {"sensor.preset", GLS_FIELD(sensor.preset)},
        {"sensor.width_mm", GLS_FIELD(sensor.widthMm)},
        {"sensor.height_mm", GLS_FIELD(sensor.heightMm)},
        // The light
        {"render.source.shape", GLS_CHOICE(render.source.shape, kSourceShapeNames)},
        {"render.source.width_deg", GLS_FIELD(render.source.widthDeg)},
        {"render.source.height_deg", GLS_FIELD(render.source.heightDeg)},
        {"render.source.rotation_deg", GLS_FIELD(render.source.rotationDeg)},
        {"render.source.sides", GLS_FIELD(render.source.sides)},
        {"render.source.samples", GLS_FIELD(render.source.samples)},
        {"render.source_stops", GLS_FIELD(render.sourceStops)},
        {"render.colour", GLS_FIELD(render.colour)},
        // Flare types
        {"render.ghosts", GLS_FIELD(render.ghosts)},
        {"render.veil", GLS_FIELD(render.veil)},
        {"render.starburst", GLS_FIELD(render.starburst)},
        {"render.edge", GLS_FIELD(render.edge)},
        // Veil
        {"render.veil_spread", GLS_FIELD(render.veilSpread)},
        {"render.veil_falloff", GLS_FIELD(render.veilFalloff)},
        // Starburst
        {"render.starburst_engine", GLS_CHOICE(render.starburstEngine, kStarburstEngineNames)},
        {"render.starburst_scale_trim", GLS_FIELD(render.starburstScaleTrim)},
        {"render.starburst_spectral", GLS_FIELD(render.starburstSpectral)},
        {"render.starburst_grid", GLS_FIELD(render.starburstGrid)},
        // Edge flare (gate)
        {"render.gate_standoff_mm", GLS_FIELD(render.gateStandoffMm)},
        {"render.gate_roughness_rad", GLS_FIELD(render.gateRoughnessRad)},
        {"render.gate_lobe", GLS_CHOICE(render.gateLobe, kGateLobeNames)},
        {"render.gate_groove_aniso", GLS_FIELD(render.gateGrooveAniso)},
        {"render.gate_groove_angle_deg", GLS_FIELD(render.gateGrooveAngleDeg)},
        // Edge diffraction in the ghosts
        {"render.hurb", GLS_FIELD(render.hurb)},
        {"render.hurb_kick", GLS_CHOICE(render.hurbKick, kHurbKickNames)},
        // Matte box
        {"render.matte_box.on", GLS_FIELD(render.matteBox.on)},
        {"render.matte_box.depth_mm", GLS_FIELD(render.matteBox.depthMm)},
        {"render.matte_box.top_mm", GLS_FIELD(render.matteBox.topMm)},
        {"render.matte_box.bottom_mm", GLS_FIELD(render.matteBox.bottomMm)},
        {"render.matte_box.left_mm", GLS_FIELD(render.matteBox.leftMm)},
        {"render.matte_box.right_mm", GLS_FIELD(render.matteBox.rightMm)},
        // Quality
        {"render.quality.preset", GLS_CHOICE(render.quality.preset, kQualityPresetNames)},
        {"render.quality.ray_grid", GLS_FIELD(render.quality.rayGrid)},
        {"render.quality.spectral_samples", GLS_FIELD(render.quality.spectralSamples)},
        {"render.quality.width", GLS_FIELD(render.quality.width)},
    };
    return table;
}

}  // namespace ghostlight::settings::detail
