#pragma once

#include <array>
#include <optional>

struct OpticalSystem;
struct LensCalibration;
struct Ray;

namespace gl::design {

// Where the light is: a frame position plus the format it is measured in.
struct LightPlacement {
    float frameX;  // 0..1 across the frame, 0.5 = centre
    float frameY;  // 0..1 down the frame
    float halfW;   // format half-width, mm
    float halfH;
};

// Rays aimed for one light position on one lens: launch points (on the core's
// spawn disc) whose primary paths cross the stop at its centre and near its
// edge in +X, -X, +Y and -Y. Re-aim after the lens changes much.
struct GhostProbe {
    float angleX = 0.0f;  // light's field angle, radians
    float angleY = 0.0f;
    std::array<float, 5> u{};  // launch point on the spawn disc, fraction of its radius
    std::array<float, 5> v{};
    float edge = 0.7f;    // stop radius fraction the edge rays were aimed at
    float lightX = 0.0f;  // where the light lands on the sensor, mm (+y down)
    float lightY = 0.0f;
    float aimResidual = 0.0f;   // centre ray's stop miss, fraction of the stop radius
    float edgeResidual = 0.0f;  // worst edge ray's miss; large = some edge rays are cut off
};

// A ghost's centre and half-sizes on the sensor, mm (+y down).
struct GhostFootprint {
    bool valid = false;
    float cx = 0.0f;
    float cy = 0.0f;
    float halfX = 0.0f;
    float halfY = 0.0f;
    int survivors = 0;  // rays that made it (bundle measure); few = rough estimate
    // Bundle measure only: the part of the spawn disc the ghost's light gets
    // through, as the weighted mean and spread of its launch points.
    float patchU = 0.0f;
    float patchV = 0.0f;
    float patchSu = 0.0f;
    float patchSv = 0.0f;
};

// Solves the light's angle and aims the probe rays. Empty when the light is
// too far out for any ray to get through the lens.
std::optional<GhostProbe> aimProbe(const OpticalSystem& lens, const LensCalibration& cal,
                                   const LightPlacement& light);

// Probe rays aimed at a field angle directly (no light placement needed).
std::optional<GhostProbe> aimProbeAtAngle(const OpticalSystem& lens, float angleX, float angleY);

// Same angle, rays re-aimed on an edited lens, starting from `previous`.
std::optional<GhostProbe> reaimProbe(const OpticalSystem& lens, const GhostProbe& previous);

// Traces the probe rays as the ghost bouncing between surfaces a < b. Fast and
// smooth, for the solver's derivatives; not where the ghost really lands,
// because a ghost's light is cut by every aperture on its bounce path.
GhostFootprint measureGhost(const OpticalSystem& lens, const GhostProbe& probe, int surfA,
                            int surfB);

// A collimated ray at a field angle from a point on the core's spawn disc
// (fractions of the front clear radius; the disc follows the beam onto the
// front element). Shared by everything that samples the pupil like the core.
::Ray launchRay(const OpticalSystem& lens, float angleX, float angleY, float u, float v,
                float lambdaNm = 587.56f);

// The bundle grid the viewer measures ghosts with. The solver measures the
// dragged ghost on the same grid, so the size and place it reaches are the
// ones the viewer draws.
inline constexpr int kGhostBundleGrid = 24;

// Where the ghost really lands: a grid of rays over the core's spawn disc,
// traced as the ghost; centre = weighted centroid of the survivors, half-size
// = 2 sigma per axis (the radius of a flat disc). Matches the renderer.
GhostFootprint measureGhostBundle(const OpticalSystem& lens, float angleX, float angleY, int surfA,
                                  int surfB, int grid = kGhostBundleGrid);

// The ghost's position along the line from the centre to the light: 1 = at
// the light, 0 = centre, -1 = opposite side. 0 when the light is on axis.
float fractionOfLight(const GhostFootprint& g, float lightX, float lightY);

}  // namespace gl::design
