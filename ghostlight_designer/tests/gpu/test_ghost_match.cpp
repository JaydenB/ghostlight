// Ghost geometry measured with a handful of CPU rays must match where the
// core actually renders each ghost. Needs an NVIDIA GPU.
#include <doctest/doctest.h>

#include "../design/test_lenses.h"
#include "gl/design/ghost_geometry.h"

#include "SourceFlareRenderer.h"
#include "ghost.h"
#include "lens_calibration.h"
#include "optical_system.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace gl::design;

namespace {

constexpr float kHalfW = 18.0f;
constexpr float kHalfH = 10.125f;
constexpr int kW = 768;
constexpr int kH = 432;

struct Rendered {
    bool ok = false;
    float peak = 0.0f;
    float cx = 0.0f;  // energy centroid, mm
    float cy = 0.0f;
    float halfX = 0.0f;  // 2 sigma of the energy about the centroid, mm (= radius of a flat disc)
    float halfY = 0.0f;
};

Rendered renderOne(const OpticalSystem& sys, const LensCalibration& cal, float fx, float fy, int a,
                   int b) {
    PointFlareConfig cfg;
    cfg.ray_grid = 512;
    cfg.spectral_samples = 3;
    cfg.output_cs = CS_ACESCG;
    cfg.flare_gain = 5000.0f;
    cfg.source_x = fx;
    cfg.source_y = fy;
    cfg.source_r = cfg.source_g = cfg.source_b = 10.0f;
    cfg.sensor_half_w = kHalfW;
    cfg.sensor_half_h = kHalfH;
    cfg.ghost_filter.mode = GhostFilter::Mode::INCLUDE;
    cfg.ghost_filter.pairs = {{a, b}};
    const float offsets[3] = {0.0f, 0.0f, 1.0f};
    FlareBuffers buf;
    Rendered r;
    if (!render_source_flare(kW, kH, offsets, 1, sys, cal, cfg, buf)) return r;
    std::vector<float> lum(kW * kH);
    for (int i = 0; i < kW * kH; ++i) {
        lum[i] = buf.ghost_r[i] + buf.ghost_g[i] + buf.ghost_b[i];
        r.peak = std::max(r.peak, lum[i]);
    }
    if (r.peak <= 0.0f) return r;
    const float mmX = 2 * kHalfW / kW;
    const float mmY = 2 * kHalfH / kH;
    double sw = 0, sx = 0, sy = 0;
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x) {
            const float v = lum[y * kW + x];
            sw += v;
            sx += v * ((x + 0.5f) * mmX - kHalfW);
            sy += v * ((y + 0.5f) * mmY - kHalfH);
        }
    r.cx = static_cast<float>(sx / sw);
    r.cy = static_cast<float>(sy / sw);
    double vx = 0, vy = 0;
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x) {
            const float v = lum[y * kW + x];
            const double dx = (x + 0.5f) * mmX - kHalfW - r.cx;
            const double dy = (y + 0.5f) * mmY - kHalfH - r.cy;
            vx += v * dx * dx;
            vy += v * dy * dy;
        }
    r.halfX = static_cast<float>(2.0 * std::sqrt(vx / sw));
    r.halfY = static_cast<float>(2.0 * std::sqrt(vy / sw));
    r.ok = true;
    return r;
}

// Fully inside the frame, so the rendered extent isn't cut off.
bool inside(const GhostFootprint& g) {
    return std::abs(g.cx) + g.halfX < kHalfW * 0.95f && std::abs(g.cy) + g.halfY < kHalfH * 0.95f;
}

}  // namespace

TEST_CASE("Measured ghosts sit where the core renders them") {
    struct Case {
        std::filesystem::path lens;
        float fx, fy;
    };
    for (const auto& c :
         {Case{gl::test::helios(), 0.6f, 0.55f}, Case{gl::test::helios(), 0.3f, 0.65f},
          Case{gl::test::venus(), 0.55f, 0.5f}}) {
        OpticalSystem sys;
        REQUIRE(sys.load(c.lens.string().c_str()));
        const LensCalibration cal = calibrate_lens(sys);
        const auto probe = aimProbe(sys, cal, {c.fx, c.fy, kHalfW, kHalfH});
        REQUIRE(probe.has_value());
        int compared = 0;
        for (const auto& p : enumerate_ghost_pairs(sys)) {
            const auto g =
                measureGhostBundle(sys, probe->angleX, probe->angleY, p.surf_a, p.surf_b);
            if (!g.valid || !inside(g) || g.halfX < 0.5f || g.halfY < 0.5f) continue;
            const auto r = renderOne(sys, cal, c.fx, c.fy, p.surf_a, p.surf_b);
            if (!r.ok) continue;
            ++compared;
            const float size = std::max(g.halfX, g.halfY);
            const float dc = std::hypot(g.cx - r.cx, g.cy - r.cy);
            std::printf(
                "%s %d-%d  centre rays (%.2f,%.2f) render (%.2f,%.2f) off %.2f mm | "
                "half rays %.2fx%.2f render %.2fx%.2f\n",
                c.lens.stem().string().c_str(), p.surf_a + 1, p.surf_b + 1, g.cx, g.cy, r.cx, r.cy,
                dc, g.halfX, g.halfY, r.halfX, r.halfY);
            CAPTURE(p.surf_a);
            CAPTURE(p.surf_b);
            CHECK(dc < 0.05f * size + 0.15f);
            CHECK(g.halfX == doctest::Approx(r.halfX).epsilon(0.12));
            CHECK(g.halfY == doctest::Approx(r.halfY).epsilon(0.12));
        }
        CHECK(compared >= 3);
    }
}
