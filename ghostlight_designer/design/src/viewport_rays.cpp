#include "gl/design/viewport_rays.h"

#include "gl/design/ghost_geometry.h"
#include "gl/design/lens_metrics.h"

#include "optical_system.h"
#include "trace.h"

#include <cmath>

namespace gl::design {

namespace {

constexpr float kFanEdge = 0.9f;  // fraction of the spawn disc the fan spans

// A traced path as points: it stops at the first surface the ray didn't get
// through, and ends on the sensor when it got there.
ViewRay toViewRay(const ::Ray& ray, const RayPath& path, const TraceResult& result,
                  float wavelengthNm) {
    ViewRay v;
    v.wavelengthNm = wavelengthNm;
    v.pts.push_back({ray.origin.x, ray.origin.y, ray.origin.z});
    for (const auto& e : path.events) {
        v.pts.push_back({e.hit_point.x, e.hit_point.y, e.hit_point.z});
        if (e.status != TraceStatus::OK) return v;
    }
    if (result.status == TraceStatus::OK && std::isfinite(result.position.x) &&
        std::isfinite(result.position.y)) {
        v.pts.push_back({result.position.x, result.position.y, result.position.z});
        v.reached = true;
    }
    return v;
}

// Launch point on the spawn disc for fan ray k of n, in the section plane.
void fanPoint(SectionPlane plane, int k, int n, float& u, float& v) {
    const float t = n > 1 ? -kFanEdge + 2.0f * kFanEdge * k / (n - 1) : 0.0f;
    u = plane == SectionPlane::XZ ? t : 0.0f;
    v = plane == SectionPlane::YZ ? t : 0.0f;
}

}  // namespace

double fieldInPlane(const Field& field) {
    const double mag = std::hypot(field.xDeg, field.yDeg) * 3.14159265358979323846 / 180.0;
    const float lead = std::abs(field.yDeg) >= std::abs(field.xDeg) ? field.yDeg : field.xDeg;
    return lead < 0.0f ? -mag : mag;
}

ViewportRays imagingRays(const OpticalSystem& system, SectionPlane plane,
                         const std::vector<double>& fieldsRad,
                         const std::vector<float>& wavelengthsNm, int perFan) {
    ViewportRays out;
    if (system.surfaces.empty()) return out;
    for (const double field : fieldsRad) {
        const float angle = static_cast<float>(field);
        const float ax = plane == SectionPlane::XZ ? angle : 0.0f;
        const float ay = plane == SectionPlane::YZ ? angle : 0.0f;
        for (const float lambda : wavelengthsNm)
            for (int k = 0; k < perFan; ++k) {
                float u = 0.0f, v = 0.0f;
                fanPoint(plane, k, perFan, u, v);
                const ::Ray ray = launchRay(system, ax, ay, u, v, lambda);
                RayPath path;
                const TraceResult r = trace_primary_ray(ray, system, path);
                out.rays.push_back(toViewRay(ray, path, r, lambda));
            }
    }
    return out;
}

ViewportRays ghostRays(const OpticalSystem& system, float angleX, float angleY, int surfA,
                       int surfB, SectionPlane plane, int perFan, float lambdaNm) {
    ViewportRays out;
    const int n = static_cast<int>(system.surfaces.size());
    if (surfA < 0 || surfB <= surfA || surfB >= n) return out;
    for (int k = 0; k < perFan; ++k) {
        float u = 0.0f, v = 0.0f;
        fanPoint(plane, k, perFan, u, v);
        const ::Ray ray = launchRay(system, angleX, angleY, u, v, lambdaNm);
        RayPath path;
        const TraceResult r = trace_ghost_ray(ray, system, surfA, surfB, path);
        out.rays.push_back(toViewRay(ray, path, r, lambdaNm));
    }
    return out;
}

}  // namespace gl::design
