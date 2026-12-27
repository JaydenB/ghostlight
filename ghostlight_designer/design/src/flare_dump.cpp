#include "gl/design/flare_dump.h"

#include <fstream>

namespace gl::design {

namespace {

const char* name(GhostFilter::Mode m) {
    switch (m) {
        case GhostFilter::Mode::INCLUDE:
            return "INCLUDE";
        case GhostFilter::Mode::EXCLUDE:
            return "EXCLUDE";
        default:
            return "ALL";
    }
}
const char* name(GhostAovMode m) {
    return m == GhostAovMode::PER_PAIR ? "PER_PAIR" : "NONE";
}
const char* name(InputColorSpace c) {
    switch (c) {
        case CS_INPUT_SRGB_LINEAR:
            return "SRGB_LINEAR";
        case CS_INPUT_CUSTOM:
            return "CUSTOM";
        default:
            return "ACESCG";
    }
}
const char* name(OutputColorSpace c) {
    switch (c) {
        case CS_SRGB_LINEAR:
            return "SRGB_LINEAR";
        case CS_P3_D65:
            return "P3_D65";
        case CS_P3_D60:
            return "P3_D60";
        case CS_XYZ:
            return "XYZ";
        case CS_CUSTOM:
            return "CUSTOM";
        default:
            return "ACESCG";
    }
}
const char* name(StarburstEngine e) {
    return e == StarburstEngine::MDFT ? "MDFT" : "SPRITE";
}
const char* name(HurbKickDistribution k) {
    return k == HurbKickDistribution::GAUSSIAN ? "GAUSSIAN" : "LORENTZIAN";
}
const char* name(GateLobe l) {
    return l == GateLobe::CAUCHY_ISO ? "CAUCHY_ISO" : "GROOVED";
}

}  // namespace

nlohmann::ordered_json flareConfigToJson(const PointFlareConfig& c) {
    using J = nlohmann::ordered_json;
    J j;
    // RenderConfig
    j["ray_grid"] = c.ray_grid;
    j["spectral_samples"] = c.spectral_samples;
    j["pupil_jitter"] = c.pupil_jitter;
    j["jitter_seed"] = c.jitter_seed;
    j["sensor_model"] = "CIE_1931";
    j["input_cs"] = name(c.input_cs);
    j["output_cs"] = name(c.output_cs);
    j["sensor_half_w"] = c.sensor_half_w;
    j["sensor_half_h"] = c.sensor_half_h;
    j["collect_stats"] = false;  // diagnostics only; never changes pixels
    j["spectral_correction"] = c.spectral_correction;
    // FlareConfig
    j["aperture_blades"] = c.aperture_blades;
    j["aperture_rotation"] = c.aperture_rotation;
    j["flare_gain"] = c.flare_gain;
    j["min_ghost_intensity"] = c.min_ghost_intensity;
    j["ghost_normalize"] = c.ghost_normalize;
    j["max_area_boost"] = c.max_area_boost;
    j["cull_dead_pairs"] = c.cull_dead_pairs;
    j["concentrate_samples"] = c.concentrate_samples;
    j["adaptive_sample_budgets"] = c.adaptive_sample_budgets;
    j["adaptive_density_boost"] = c.adaptive_density_boost;
    j["adaptive_min_samples"] = c.adaptive_min_samples;
    j["aov_mode"] = name(c.aov_mode);
    j["aov_max_pairs"] = c.aov_max_pairs;
    J pairs = J::array();
    for (const auto& [a, b] : c.ghost_filter.pairs) pairs.push_back({a, b});
    j["ghost_filter"] = {{"mode", name(c.ghost_filter.mode)}, {"pairs", pairs}};
    // PointFlareConfig
    j["source_x"] = c.source_x;
    j["source_y"] = c.source_y;
    j["source_r"] = c.source_r;
    j["source_g"] = c.source_g;
    j["source_b"] = c.source_b;

    const auto& d = c.diffraction;
    const auto& m = d.matte_box;
    j["diffraction"] = {
        {"starburst", d.starburst},
        {"starburst_engine", name(d.starburst_engine)},
        {"starburst_grid", d.starburst_grid},
        {"starburst_grid_cap", d.starburst_grid_cap},
        {"pupil_fill", d.pupil_fill},
        {"starburst_gain", d.starburst_gain},
        {"scale_trim", d.scale_trim},
        {"spectral_samples", d.spectral_samples},
        {"use_survivor_mask", d.use_survivor_mask},
        {"use_surface_textures", d.use_surface_textures},
        {"survivor_grid", d.survivor_grid},
        {"matte_box",
         {{"enabled", m.enabled},
          {"z_front_mm", m.z_front_mm},
          {"top", m.top},
          {"bottom", m.bottom},
          {"left", m.left},
          {"right", m.right}}},
        {"veil", d.veil},
        {"veil_gain", d.veil_gain},
        {"veil_spread", d.veil_spread},
        {"veil_falloff", d.veil_falloff},
        {"hurb", d.hurb},
        {"hurb_kick", name(d.hurb_kick)},
        {"hurb_min_sigma_rad", d.hurb_min_sigma_rad},
        {"hurb_max_kick_rad", d.hurb_max_kick_rad},
    };
    const auto& g = c.gate;
    j["gate"] = {
        {"enabled", g.enabled},
        {"thickness_mm", g.thickness_mm},
        {"standoff_mm", g.standoff_mm},
        {"offset_left_mm", g.offset_left_mm},
        {"offset_right_mm", g.offset_right_mm},
        {"offset_bottom_mm", g.offset_bottom_mm},
        {"offset_top_mm", g.offset_top_mm},
        {"lobe", name(g.lobe)},
        {"roughness_rad", g.roughness_rad},
        {"groove_aniso", g.groove_aniso},
        {"groove_angle_deg", g.groove_angle_deg},
        {"max_kick_rad", g.max_kick_rad},
        {"reflectance_r0", g.reflectance_r0},
        {"gain", g.gain},
        {"scatter_samples", g.scatter_samples},
        {"spectral_samples", g.spectral_samples},
    };
    return j;
}

bool writeNpy(const std::filesystem::path& file, int width, int height,
              const std::vector<float>& data) {
    if (width <= 0 || height <= 0 ||
        data.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height))
        return false;
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                         std::to_string(height) + ", " + std::to_string(width) + "), }";
    // Magic (6) + version (2) + length (2) + header + '\n', padded to 64 bytes.
    const std::size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header.push_back('\n');
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write("\x93NUMPY\x01\x00", 8);
    const auto len = static_cast<unsigned short>(header.size());
    const char lenBytes[2] = {static_cast<char>(len & 0xff), static_cast<char>(len >> 8)};
    out.write(lenBytes, 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(out);
}

}  // namespace gl::design
