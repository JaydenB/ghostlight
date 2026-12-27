#include "gl/design/ghost_geometry.h"

#include "lens_calibration.h"
#include "newton_aim.h"
#include "optical_system.h"
#include "source_map.h"
#include "trace.h"

#include <algorithm>
#include <cmath>

namespace gl::design {

namespace {

constexpr float kSpawnOffset = 20.0f;  // mm in front of the first vertex, as the core
constexpr float kLambda = 587.56f;     // d line

// Probe order: centre, +X, -X, +Y, -Y on the stop.
constexpr float kDirX[5] = {0, 1, -1, 0, 0};
constexpr float kDirY[5] = {0, 0, 0, 1, -1};

int stopIndex(const OpticalSystem& lens) {
    int smallest = 0;
    for (size_t i = 0; i < lens.surfaces.size(); ++i) {
        if (lens.surfaces[i].is_stop) return static_cast<int>(i);
        if (lens.surfaces[i].semi_aperture < lens.surfaces[smallest].semi_aperture)
            smallest = static_cast<int>(i);
    }
    return smallest;  // no stop marked: the narrowest surface stands in
}

// A collimated ray at the light's angle, launched like the core's spawn disc
// (the disc follows the beam onto the front element).
Ray launch(const OpticalSystem& lens, float ax, float ay, float u, float v,
           float lambda = kLambda) {
    const Surface& front = lens.surfaces.front();
    const float tx = std::tan(ax);
    const float ty = std::tan(ay);
    Ray r;
    r.origin = Vec3f(u * front.semi_aperture - kSpawnOffset * tx,
                     v * front.semi_aperture - kSpawnOffset * ty, front.z - kSpawnOffset);
    r.dir = Vec3f(tx, ty, 1.0f).normalized();
    r.lambda = lambda;
    return r;
}

// Where a primary ray crosses the stop, as a fraction of the stop radius.
bool stopCrossing(const OpticalSystem& lens, int stop, const Ray& ray, float& sx, float& sy) {
    RayPath path;
    trace_primary_ray(ray, lens, path);
    for (const auto& e : path.events) {
        if (e.surface_index != stop) continue;
        const Surface& s = lens.surfaces[stop];
        const float r = std::max(s.semi_aperture, 1e-3f);
        sx = (e.hit_point.x - s.decenter_x) / r;
        sy = (e.hit_point.y - s.decenter_y) / r;
        return std::isfinite(sx) && std::isfinite(sy);
    }
    return false;
}

// Aims the five probe rays; returns the centre ray's stop miss. Edge rays
// that can't reach the stop (vignetted earlier, common on anamorphic fronts)
// are recorded in edgeResidual but don't make the probe unusable.
float aim(const OpticalSystem& lens, GhostProbe& p, int maxIter) {
    const int stop = stopIndex(lens);
    float worst = 0.0f;
    for (int k = 0; k < 5; ++k) {
        auto landing = [&](float u, float v, float& x, float& y) {
            return stopCrossing(lens, stop, launch(lens, p.angleX, p.angleY, u, v), x, y);
        };
        const float tx = kDirX[k] * p.edge;
        const float ty = kDirY[k] * p.edge;
        // If the starting ray doesn't reach the stop (common far off axis,
        // where the beam enters the front glass off centre), start from the
        // ray on a coarse grid that crosses the stop nearest the target.
        float sx = 0.0f;
        float sy = 0.0f;
        if (!landing(p.u[k], p.v[k], sx, sy)) {
            constexpr int kGrid = 11;
            float best = 1e30f;
            for (int j = 0; j < kGrid; ++j) {
                const float v = -1.0f + 2.0f * j / (kGrid - 1);
                for (int i = 0; i < kGrid; ++i) {
                    const float u = -1.0f + 2.0f * i / (kGrid - 1);
                    if (u * u + v * v > 1.0f || !landing(u, v, sx, sy)) continue;
                    const float d = std::hypot(sx - tx, sy - ty);
                    if (d < best) {
                        best = d;
                        p.u[k] = u;
                        p.v[k] = v;
                    }
                }
            }
        }
        float residual = 1e30f;
        newton_aim(landing, tx, ty, p.u[k], p.v[k], residual, maxIter, 1e-3f, 0.3f, 1e-4f);
        if (k == 0) {
            p.aimResidual = residual;
        } else {
            worst = std::max(worst, residual);
        }
    }
    p.edgeResidual = worst;
    return p.aimResidual;
}

void landLight(const OpticalSystem& lens, GhostProbe& p) {
    const TraceResult r = trace_primary_ray(launch(lens, p.angleX, p.angleY, p.u[0], p.v[0]), lens);
    if (r.status == TraceStatus::OK && std::isfinite(r.position.x) && std::isfinite(r.position.y)) {
        p.lightX = r.position.x;
        p.lightY = r.position.y;
    }
}

}  // namespace

std::optional<GhostProbe> aimProbe(const OpticalSystem& lens, const LensCalibration& cal,
                                   const LightPlacement& light) {
    if (lens.surfaces.empty()) return std::nullopt;
    const SourceMapSolve solve =
        solve_source_angle(lens, cal, (light.frameX - 0.5f) * 2.0f, (light.frameY - 0.5f) * 2.0f,
                           light.halfW, light.halfH);
    GhostProbe p;
    p.angleX = solve.angle_x;
    p.angleY = solve.angle_y;
    if (!std::isfinite(p.angleX) || !std::isfinite(p.angleY)) return std::nullopt;

    // Start the edge rays from a rough guess scaled by the stop/front ratio.
    const float ratio = lens.surfaces[stopIndex(lens)].semi_aperture /
                        std::max(lens.surfaces.front().semi_aperture, 1e-3f);
    for (int k = 0; k < 5; ++k) {
        p.u[k] = kDirX[k] * p.edge * ratio;
        p.v[k] = kDirY[k] * p.edge * ratio;
    }
    p.aimResidual = aim(lens, p, 16);
    if (p.aimResidual > 0.05f) return std::nullopt;  // no ray found its way to the stop

    // The light lands where the source map put it; the chief ray agrees
    // closely, but measure ghosts against the same ray family.
    p.lightX = (light.frameX - 0.5f) * 2.0f * light.halfW;
    p.lightY = (light.frameY - 0.5f) * 2.0f * light.halfH;
    landLight(lens, p);
    return p;
}

std::optional<GhostProbe> aimProbeAtAngle(const OpticalSystem& lens, float angleX, float angleY) {
    if (lens.surfaces.empty() || !std::isfinite(angleX) || !std::isfinite(angleY))
        return std::nullopt;
    GhostProbe p;
    p.angleX = angleX;
    p.angleY = angleY;
    const float ratio = lens.surfaces[stopIndex(lens)].semi_aperture /
                        std::max(lens.surfaces.front().semi_aperture, 1e-3f);
    for (int k = 0; k < 5; ++k) {
        p.u[k] = kDirX[k] * p.edge * ratio;
        p.v[k] = kDirY[k] * p.edge * ratio;
    }
    p.aimResidual = aim(lens, p, 16);
    if (p.aimResidual > 0.05f) return std::nullopt;
    landLight(lens, p);
    return p;
}

Ray launchRay(const OpticalSystem& lens, float angleX, float angleY, float u, float v,
              float lambdaNm) {
    return launch(lens, angleX, angleY, u, v, lambdaNm);
}

std::optional<GhostProbe> reaimProbe(const OpticalSystem& lens, const GhostProbe& previous) {
    GhostProbe p = previous;
    p.aimResidual = aim(lens, p, 4);
    if (p.aimResidual > 0.05f) return std::nullopt;
    landLight(lens, p);
    return p;
}

GhostFootprint measureGhost(const OpticalSystem& lens, const GhostProbe& probe, int surfA,
                            int surfB) {
    GhostFootprint g;
    const int n = static_cast<int>(lens.surfaces.size());
    if (surfA < 0 || surfB <= surfA || surfB >= n) return g;

    float x[5];
    float y[5];
    bool ok[5];
    for (int k = 0; k < 5; ++k) {
        const TraceResult r = trace_ghost_ray(
            launch(lens, probe.angleX, probe.angleY, probe.u[k], probe.v[k]), lens, surfA, surfB);
        ok[k] = r.status == TraceStatus::OK && std::isfinite(r.position.x) &&
                std::isfinite(r.position.y);
        x[k] = ok[k] ? r.position.x : 0.0f;
        y[k] = ok[k] ? r.position.y : 0.0f;
    }

    // Centre: the stop-centre ray, else the middle of an opposite pair.
    if (ok[0]) {
        g.cx = x[0];
        g.cy = y[0];
    } else if (ok[1] && ok[2]) {
        g.cx = 0.5f * (x[1] + x[2]);
        g.cy = 0.5f * (y[1] + y[2]);
    } else if (ok[3] && ok[4]) {
        g.cx = 0.5f * (x[3] + x[4]);
        g.cy = 0.5f * (y[3] + y[4]);
    } else {
        return g;
    }

    // Half-size per axis, extrapolated from the edge rays to the full stop.
    auto half = [&](int a, int b, float& out) {
        if (ok[a] && ok[b]) {
            out = 0.5f * std::hypot(x[a] - x[b], y[a] - y[b]) / probe.edge;
        } else if (ok[a] || ok[b]) {
            const int k = ok[a] ? a : b;
            out = std::hypot(x[k] - g.cx, y[k] - g.cy) / probe.edge;
        } else {
            return false;
        }
        return std::isfinite(out);
    };
    float hx = 0.0f;
    float hy = 0.0f;
    const bool okX = half(1, 2, hx);
    const bool okY = half(3, 4, hy);
    if (!okX && !okY) return g;
    // One axis lost to vignetting: assume the other's size rather than none.
    g.halfX = std::max(okX ? hx : hy, 0.01f);
    g.halfY = std::max(okY ? hy : hx, 0.01f);
    g.valid = true;
    return g;
}

GhostFootprint measureGhostBundle(const OpticalSystem& lens, float angleX, float angleY, int surfA,
                                  int surfB, int grid) {
    GhostFootprint g;
    const int n = static_cast<int>(lens.surfaces.size());
    if (surfA < 0 || surfB <= surfA || surfB >= n || grid < 2) return g;

    auto trace = [&](float u, float v, float lambda, TraceResult& r) {
        r = trace_ghost_ray(launch(lens, angleX, angleY, u, v, lambda), lens, surfA, surfB);
        return r.status == TraceStatus::OK && r.weight > 0.0f && std::isfinite(r.position.x) &&
               std::isfinite(r.position.y);
    };

    // Pass 1: a coarse grid over the core's spawn disc finds which part of it
    // the ghost's light gets through. That can be under 1% of the disc.
    float uMin = 1e9f, uMax = -1e9f, vMin = 1e9f, vMax = -1e9f;
    int found = 0;
    const float cell = 2.0f / grid;
    for (int j = 0; j < grid; ++j) {
        const float v = -1.0f + (j + 0.5f) * cell;
        for (int i = 0; i < grid; ++i) {
            const float u = -1.0f + (i + 0.5f) * cell;
            TraceResult r;
            if (u * u + v * v > 1.0f || !trace(u, v, 550.0f, r)) continue;
            uMin = std::min(uMin, u);
            uMax = std::max(uMax, u);
            vMin = std::min(vMin, v);
            vMax = std::max(vMax, v);
            ++found;
        }
    }
    if (found == 0) return g;
    // Grow by one coarse cell so the patch's edges are inside the fine grid.
    uMin = std::max(uMin - cell, -1.0f);
    uMax = std::min(uMax + cell, 1.0f);
    vMin = std::max(vMin - cell, -1.0f);
    vMax = std::min(vMax + cell, 1.0f);

    // Pass 2: a fine grid over that patch at three wavelengths (coatings tint
    // ghosts strongly, and where a ghost lands can shift with colour). Each
    // survivor weighs its throughput.
    double sw = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
    double su = 0, sv = 0, suu = 0, svv = 0;
    int survivors = 0;
    const float du = (uMax - uMin) / grid;
    const float dv = (vMax - vMin) / grid;
    for (const float lambda : {450.0f, 550.0f, 650.0f}) {
        for (int j = 0; j < grid; ++j) {
            const float v = vMin + (j + 0.5f) * dv;
            for (int i = 0; i < grid; ++i) {
                const float u = uMin + (i + 0.5f) * du;
                TraceResult r;
                if (u * u + v * v > 1.0f || !trace(u, v, lambda, r)) continue;
                const double w = r.weight;
                sw += w;
                sx += w * r.position.x;
                sy += w * r.position.y;
                sxx += w * r.position.x * r.position.x;
                syy += w * r.position.y * r.position.y;
                su += w * u;
                sv += w * v;
                suu += w * u * u;
                svv += w * v * v;
                ++survivors;
            }
        }
    }
    if (survivors < 3 || !(sw > 0.0)) return g;
    const double cx = sx / sw;
    const double cy = sy / sw;
    const double vx = std::max(0.0, sxx / sw - cx * cx);
    const double vy = std::max(0.0, syy / sw - cy * cy);
    g.cx = static_cast<float>(cx);
    g.cy = static_cast<float>(cy);
    g.halfX = std::max(static_cast<float>(2.0 * std::sqrt(vx)), 0.01f);
    g.halfY = std::max(static_cast<float>(2.0 * std::sqrt(vy)), 0.01f);
    g.survivors = survivors;
    g.patchU = static_cast<float>(su / sw);
    g.patchV = static_cast<float>(sv / sw);
    g.patchSu = static_cast<float>(std::sqrt(std::max(0.0, suu / sw - (su / sw) * (su / sw))));
    g.patchSv = static_cast<float>(std::sqrt(std::max(0.0, svv / sw - (sv / sw) * (sv / sw))));
    g.valid = std::isfinite(g.cx) && std::isfinite(g.cy) && std::isfinite(g.halfX) &&
              std::isfinite(g.halfY);
    return g;
}

float fractionOfLight(const GhostFootprint& g, float lightX, float lightY) {
    const float l2 = lightX * lightX + lightY * lightY;
    if (l2 < 1e-12f) return 0.0f;
    return (g.cx * lightX + g.cy * lightY) / l2;
}

}  // namespace gl::design
