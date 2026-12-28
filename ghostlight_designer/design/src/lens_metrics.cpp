#include "gl/design/lens_metrics.h"

#include "optical_system.h"
#include "trace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace gl::design {

namespace {

constexpr double kBlocked = 10.0;  // mm: blur when too few rays get through
constexpr double kMaxRefocusMm = 5.0;

// A traced ray as the blur needs it: landing on the sensor and its slope there.
struct Landing {
    double x, y;    // mm at z = 0
    double sx, sy;  // dx/dz, dy/dz of the ray leaving the last surface
};

bool land(const OpticalSystem& lens, const Ray& ray, Landing& out) {
    RayPath path;
    const TraceResult r = trace_primary_ray(ray, lens, path);
    if (r.status != TraceStatus::OK || path.events.empty()) return false;
    const Vec3f& last = path.events.back().hit_point;
    const double dz = r.position.z - last.z;
    if (!(std::abs(dz) > 1e-9)) return false;
    out = {r.position.x, r.position.y, (r.position.x - last.x) / dz, (r.position.y - last.y) / dz};
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.sx) &&
           std::isfinite(out.sy);
}

// RMS radius about the centroid, optionally at the defocus that minimises it.
double rms(const std::vector<Landing>& pts, bool refocus) {
    const size_t n = pts.size();
    double cx = 0, cy = 0, csx = 0, csy = 0;
    for (const auto& p : pts) {
        cx += p.x;
        cy += p.y;
        csx += p.sx;
        csy += p.sy;
    }
    cx /= n;
    cy /= n;
    csx /= n;
    csy /= n;
    // Spread at defocus d: |p - c + d (s - cs)|^2, minimised in closed form.
    double ps = 0, ss = 0;
    for (const auto& p : pts) {
        const double px = p.x - cx, py = p.y - cy, sx = p.sx - csx, sy = p.sy - csy;
        ps += px * sx + py * sy;
        ss += sx * sx + sy * sy;
    }
    double d = 0.0;
    if (refocus && ss > 0.0) d = std::clamp(-ps / ss, -kMaxRefocusMm, kMaxRefocusMm);
    double sum = 0;
    for (const auto& p : pts) {
        const double px = p.x - cx + d * (p.sx - csx);
        const double py = p.y - cy + d * (p.sy - csy);
        sum += px * px + py * py;
    }
    return std::sqrt(sum / n);
}

// Sag of a spherical face at height h, or NaN if the face can't reach h.
double sag(const Surface& s, double h) {
    if (s.radius == 0.0f) return 0.0;
    const double r = s.radius;
    const double under = r * r - h * h;
    if (under < 0.0) return std::numeric_limits<double>::quiet_NaN();
    return r - std::copysign(std::sqrt(under), r);
}

}  // namespace

// Focal length and entrance pupil measure the surfaces alone: an image mask
// (front dirt, a drawn iris) counts as its clear circle, so a dark pixel on
// the axis can't zero them. The blur below keeps the real lens.
FocalLengths paraxialFocalLength(const OpticalSystem& lens_in, float lambdaNm) {
    OpticalSystem scratch;
    const OpticalSystem& lens = surfaces_only(lens_in, scratch);
    FocalLengths f;
    if (lens.surfaces.empty()) return f;
    // A ray parallel to the axis at a small height; its exit slope gives f.
    const double h = std::max(0.01 * lens.surfaces.front().semi_aperture, 1e-3);
    const Surface& front = lens.surfaces.front();
    auto efl = [&](double hx, double hy, double& out) {
        Ray r;
        r.origin = Vec3f(static_cast<float>(hx), static_cast<float>(hy), front.z - 20.0f);
        r.dir = Vec3f(0.0f, 0.0f, 1.0f);
        r.lambda = lambdaNm;
        Landing l;
        if (!land(lens, r, l)) return false;
        const double slope = hx != 0.0 ? l.sx : l.sy;
        if (!(std::abs(slope) > 1e-12)) return false;
        out = -(hx != 0.0 ? hx : hy) / slope;
        return std::isfinite(out);
    };
    f.ok = efl(h, 0.0, f.x) && efl(0.0, h, f.y);
    return f;
}

double probeBlur(const OpticalSystem& lens, const GhostProbe& probe, bool refocus) {
    // Nine rays across the stop's X and Y diameters, from the probe's aimed
    // launch points (centre and the four edge points at probe.edge).
    std::vector<Landing> pts;
    pts.reserve(9);
    auto add = [&](float u, float v) {
        Landing l;
        if (land(lens, launchRay(lens, probe.angleX, probe.angleY, u, v), l)) pts.push_back(l);
    };
    add(probe.u[0], probe.v[0]);
    for (int edge = 1; edge <= 4; ++edge) {
        for (const float t : {0.45f, 0.9f}) {
            const float k = t / probe.edge;
            add(probe.u[0] + k * (probe.u[edge] - probe.u[0]),
                probe.v[0] + k * (probe.v[edge] - probe.v[0]));
        }
    }
    if (pts.size() < 3) return kBlocked;
    return rms(pts, refocus);
}

Blur denseBlur(const OpticalSystem& lens, float angleX, float angleY, bool refocus,
               const std::vector<float>& wavelengthsNm) {
    constexpr int kGrid = 16;
    Blur b;
    std::vector<Landing> pts;
    for (const float lambda : wavelengthsNm) {
        for (int j = 0; j < kGrid; ++j) {
            const float v = -1.0f + (j + 0.5f) * 2.0f / kGrid;
            for (int i = 0; i < kGrid; ++i) {
                const float u = -1.0f + (i + 0.5f) * 2.0f / kGrid;
                if (u * u + v * v > 1.0f) continue;
                ++b.raysTotal;
                Landing l;
                if (land(lens, launchRay(lens, angleX, angleY, u, v, lambda), l)) pts.push_back(l);
            }
        }
    }
    b.raysPassed = static_cast<int>(pts.size());
    if (pts.size() < 3) {
        b.rmsMm = kBlocked;
        return b;
    }
    b.rmsMm = rms(pts, refocus);
    b.ok = std::isfinite(b.rmsMm);
    return b;
}

double minClearance(const OpticalSystem& lens) {
    const auto& s = lens.surfaces;
    double worst = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k + 1 < s.size(); ++k) {
        const double hmax = std::min(s[k].semi_aperture, s[k + 1].semi_aperture);
        // Each face must reach its own clear radius.
        if (std::isnan(sag(s[k], s[k].semi_aperture))) return -1.0;
        for (int i = 0; i <= 4; ++i) {
            const double h = hmax * i / 4.0;
            const double a = s[k].z + sag(s[k], h);
            const double b = s[k + 1].z + sag(s[k + 1], h);
            const double gap = b - a;
            if (std::isnan(gap)) return -1.0;
            worst = std::min(worst, gap);
        }
    }
    if (!s.empty() && std::isnan(sag(s.back(), s.back().semi_aperture))) return -1.0;
    return std::isfinite(worst) ? worst : 0.0;
}

double lensLength(const OpticalSystem& lens) {
    return lens.surfaces.empty() ? 0.0 : -static_cast<double>(lens.surfaces.front().z);
}

double backFocus(const OpticalSystem& lens) {
    return lens.surfaces.empty() ? 0.0 : -static_cast<double>(lens.surfaces.back().z);
}

double entrancePupilRadius(const OpticalSystem& lens_in) {
    OpticalSystem scratch;
    const OpticalSystem& lens = surfaces_only(lens_in, scratch);
    const auto stop = std::find_if(lens.surfaces.begin(), lens.surfaces.end(),
                                   [](const Surface& s) { return s.is_stop; });
    if (stop == lens.surfaces.end() || !(stop->semi_aperture > 0.0f)) return 0.0;
    const int stopIndex = static_cast<int>(stop - lens.surfaces.begin());
    const Surface& front = lens.surfaces.front();
    const double h = std::max(0.01 * front.semi_aperture, 1e-3);
    Ray r;
    r.origin = Vec3f(0.0f, static_cast<float>(h), front.z - 20.0f);
    r.dir = Vec3f(0.0f, 0.0f, 1.0f);
    RayPath path;
    trace_primary_ray(r, lens, path);
    for (const auto& e : path.events) {
        if (e.surface_index != stopIndex) continue;
        const double atStop = e.hit_point.y - stop->decenter_y;
        if (!(std::abs(atStop) > 1e-12)) return 0.0;
        return h * stop->semi_aperture / std::abs(atStop);
    }
    return 0.0;
}

double fNumber(const OpticalSystem& lens) {
    const FocalLengths f = paraxialFocalLength(lens);
    const double epr = entrancePupilRadius(lens);
    if (!f.ok || !(epr > 0.0)) return 0.0;
    return std::abs(f.y) / (2.0 * epr);
}

}  // namespace gl::design
