#include "gl/design/flare_settings.h"

#include "lens_calibration.h"
#include "optical_system.h"
#include "source_map.h"

#include <algorithm>
#include <cmath>
#include <optional>

namespace gl::design {

namespace {

// What System Properties doesn't show, at the old Designer's defaults
// (render_common/dialogs.py). A pass's brightness is its flare-type gain in
// the viewer's mix, so the core's own gains stay at these.
constexpr float kStarburstGain = 1.0f;
constexpr int kStarburstGridCap = 8192;
constexpr float kVeilGain = 0.03f;
constexpr float kGateGain = 1.0f;

void commonSettings(PointFlareConfig& cfg, float lightX, float lightY, float halfW, float halfH) {
    cfg.pupil_jitter = kPupilJitter;
    cfg.output_cs = CS_ACESCG;
    cfg.flare_gain = kFlareGain;
    cfg.source_x = lightX;
    cfg.source_y = lightY;
    cfg.source_r = cfg.source_g = cfg.source_b = kSourceLevel;
    cfg.sensor_half_w = halfW;  // the picture format, not the covered field
    cfg.sensor_half_h = halfH;
}

std::optional<std::pair<int, int>> pairIndices(const GhostId& g, const OpticalSystem& sys) {
    const auto& ids = sys.surface_ids;
    const auto a = std::find(ids.begin(), ids.end(), g.surfA);
    const auto b = std::find(ids.begin(), ids.end(), g.surfB);
    if (g.empty() || a == ids.end() || b == ids.end() || a == b) return std::nullopt;
    const int ia = static_cast<int>(a - ids.begin()), ib = static_cast<int>(b - ids.begin());
    return std::pair{std::min(ia, ib), std::max(ia, ib)};
}

std::vector<std::pair<int, int>> indicesOf(const std::vector<GhostId>& ghosts,
                                           const OpticalSystem& sys) {
    std::vector<std::pair<int, int>> out;
    for (const auto& g : ghosts)
        if (auto p = pairIndices(g, sys); p && std::find(out.begin(), out.end(), *p) == out.end())
            out.push_back(*p);
    return out;
}

}  // namespace

PointFlareConfig buildFlareConfig(const FlareRequest& r) {
    const RenderSettings& s = r.render;
    PointFlareConfig cfg;
    commonSettings(cfg, r.lightX, r.lightY, r.halfW, r.halfH);
    const float level = kSourceLevel * std::exp2(s.sourceStops);
    cfg.source_r = level * s.colour[0];
    cfg.source_g = level * s.colour[1];
    cfg.source_b = level * s.colour[2];
    cfg.ray_grid = r.quality.rayGrid;
    cfg.spectral_samples = r.quality.spectralSamples;
    cfg.collect_stats = r.collectStats;
    cfg.ghost_filter = r.filter;

    auto& d = cfg.diffraction;
    // The matte box blocks light for every pass, ghosts included.
    if (s.matteBox.on) {
        d.matte_box.enabled = true;
        d.matte_box.z_front_mm = s.matteBox.depthMm;
        d.matte_box.top = s.matteBox.topMm;
        d.matte_box.bottom = s.matteBox.bottomMm;
        d.matte_box.left = s.matteBox.leftMm;
        d.matte_box.right = s.matteBox.rightMm;
    }
    if (r.preview) return cfg;

    d.starburst = s.starburst.on;
    if (d.starburst) {
        d.starburst_engine = s.starburstEngine == StarburstEngineChoice::Mdft
                                 ? StarburstEngine::MDFT
                                 : StarburstEngine::SPRITE;
        d.scale_trim = s.starburstScaleTrim;
        d.starburst_gain = kStarburstGain;
        d.spectral_samples = s.starburstSpectral;
        d.starburst_grid = s.starburstGrid;
        d.starburst_grid_cap = kStarburstGridCap;
    }
    d.veil = s.veil.on;
    if (d.veil) {
        d.veil_gain = kVeilGain;
        d.veil_spread = s.veilSpread;
        d.veil_falloff = s.veilFalloff;
    }
    cfg.gate.enabled = s.edge.on;
    if (cfg.gate.enabled) {
        cfg.gate.standoff_mm = s.gateStandoffMm;
        cfg.gate.roughness_rad = s.gateRoughnessRad;
        cfg.gate.gain = kGateGain;
        cfg.gate.lobe =
            s.gateLobe == GateLobeChoice::CauchyIso ? GateLobe::CAUCHY_ISO : GateLobe::GROOVED;
        cfg.gate.groove_aniso = s.gateGrooveAniso;
        cfg.gate.groove_angle_deg = s.gateGrooveAngleDeg;
    }
    d.hurb = s.hurb;
    if (d.hurb)
        d.hurb_kick = s.hurbKick == HurbKickChoice::Gaussian ? HurbKickDistribution::GAUSSIAN
                                                             : HurbKickDistribution::LORENTZIAN;
    return cfg;
}

PointFlareConfig buildSurveyConfig(float lightX, float lightY, float halfW, float halfH) {
    PointFlareConfig cfg;
    commonSettings(cfg, lightX, lightY, halfW, halfH);
    cfg.ray_grid = kSurvey.rayGrid;
    cfg.spectral_samples = kSurvey.spectralSamples;
    cfg.aov_mode = GhostAovMode::PER_PAIR;
    return cfg;
}

GhostFilter ghostFilterFor(const std::vector<GhostId>& solo, const std::vector<GhostId>& off,
                           const OpticalSystem& system) {
    GhostFilter f;
    const auto offPairs = indicesOf(off, system);
    auto soloPairs = indicesOf(solo, system);
    if (!soloPairs.empty()) {
        std::erase_if(soloPairs, [&](const auto& p) {
            return std::find(offPairs.begin(), offPairs.end(), p) != offPairs.end();
        });
        f.mode = GhostFilter::Mode::INCLUDE;  // may be empty: every solo ghost is also off
        f.pairs = std::move(soloPairs);
    } else if (!offPairs.empty()) {
        f.mode = GhostFilter::Mode::EXCLUDE;
        f.pairs = offPairs;
    }
    return f;
}

std::vector<std::array<float, 2>> sourceOutlineOnScreen(const OpticalSystem& system,
                                                        const LensCalibration& calibration,
                                                        const SourceSpec& source, float lightX,
                                                        float lightY, float halfW, float halfH) {
    std::vector<std::array<float, 2>> out;
    const auto corners = sourceOutline(source);
    if (corners.empty() || halfW <= 0.0f || halfH <= 0.0f) return out;
    // The Jacobian is mm per radian at the solved angle; a millimetre is
    // 1 / (2 half) of the frame (the old panel's _update_overlay).
    const SourceMapSolve sm = solve_source_angle(system, calibration, (lightX - 0.5f) * 2.0f,
                                                 (lightY - 0.5f) * 2.0f, halfW, halfH);
    float sx = 0.0f, sy = 0.0f;
    source_map_screen(sm, sm.angle_x, sm.angle_y, &sx, &sy);
    for (const auto& d : corners) {
        const double fx = sx + 0.5 * (sm.J[0] * d[0] + sm.J[1] * d[1]) / halfW;
        const double fy = sy + 0.5 * (sm.J[2] * d[0] + sm.J[3] * d[1]) / halfH;
        out.push_back({static_cast<float>(fx), static_cast<float>(fy)});
    }
    return out;
}

SourceOffsets frameOffsets(const SourceSpec& source, bool preview) {
    return preview ? samplePoint() : buildSourceOffsets(source);
}

}  // namespace gl::design
