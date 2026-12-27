#include "gl/design/lens_shape.h"

#include "optical_system.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gl::design {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kSectionPoints = 48;

// The core's asphere_sag (trace_core.h), in the same float maths.
float asphereSag(float r, float invR, float k, const float* terms, int n) {
    n = std::clamp(n, 0, MAX_ASPHERE_TERMS);
    const float r2 = r * r;
    const float d = 1.0f - (1.0f + k) * invR * invR * r2;
    if (d <= 0.0f) return 1e30f;
    float z = invR * r2 / (1.0f + std::sqrt(d));
    float rp = r2 * r2;
    for (int i = 0; i < n; ++i) {
        z += terms[i] * rp;
        rp *= r2;
    }
    return z;
}

int surfaceCount(const std::vector<ElementInfo>& elements, std::size_t e) {
    return static_cast<int>(elements[e].surfaceIds.size());
}

bool isGlassAfter(const Surface& s) {
    return s.ior > 1.0001f;
}

// Half extents of a face's clear aperture in x and y, shrunk if needed so
// the sag is defined out to the edge.
std::array<double, 2> clearHalf(const Surface& s) {
    double hy = std::max(static_cast<double>(s.semi_aperture), 0.01);
    const double aspect = s.aperture_aspect > 0.0f ? s.aperture_aspect : 1.0;
    for (int k = 0; k < 200; ++k) {
        if (std::isfinite(surfaceSag(s, aspect * hy, 0.0)) && std::isfinite(surfaceSag(s, 0.0, hy)))
            break;
        hy *= 0.99;
    }
    return {aspect * hy, hy};
}

double segmentDistance(const Point2& p, const Point2& a, const Point2& b) {
    const double vx = b[0] - a[0], vy = b[1] - a[1];
    const double len2 = vx * vx + vy * vy;
    double t = len2 > 0.0 ? ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2 : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    return std::hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy));
}

double curveDistance(const Point2& p, const std::vector<Point2>& pts) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i + 1 < pts.size(); ++i)
        best = std::min(best, segmentDistance(p, pts[i], pts[i + 1]));
    return best;
}

bool insidePolygon(const Point2& p, const std::vector<Point2>& poly) {
    bool in = false;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const auto& a = poly[i];
        const auto& b = poly[j];
        if ((a[1] > p[1]) != (b[1] > p[1]) &&
            p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
            in = !in;
    }
    return in;
}

}  // namespace

double surfaceSag(const Surface& s, double x, double y) {
    if (s.form == FORM_CYLINDRICAL) {
        if (s.radius == 0.0f) return 0.0;
        const double u = s.cyl_axis == CYL_AXIS_Y ? x : y;  // the curved direction
        const double c = 1.0 / s.radius;
        const double d = 1.0 - c * c * u * u;
        if (d <= 0.0) return kNaN;
        return c * u * u / (1.0 + std::sqrt(d));
    }
    const bool asphere = s.form == FORM_ASPHERE;
    const float invR = s.radius != 0.0f ? 1.0f / s.radius : 0.0f;
    const float z =
        asphereSag(static_cast<float>(std::hypot(x, y)), invR, asphere ? s.conic_k : 0.0f,
                   s.asphere_terms, asphere ? s.n_asphere_terms : 0);
    return z >= 1e29f ? kNaN : static_cast<double>(z);
}

Point3 surfaceToWorld(const Surface& s, const Point3& l) {
    const float* r = s.rot;
    return {r[0] * l[0] + r[1] * l[1] + r[2] * l[2] + s.decenter_x,
            r[3] * l[0] + r[4] * l[1] + r[5] * l[2] + s.decenter_y,
            r[6] * l[0] + r[7] * l[1] + r[8] * l[2] + s.z};
}

Point3 worldToSurface(const Surface& s, const Point3& w) {
    const float* r = s.rot;
    const double dx = w[0] - s.decenter_x, dy = w[1] - s.decenter_y, dz = w[2] - s.z;
    return {r[0] * dx + r[3] * dy + r[6] * dz, r[1] * dx + r[4] * dy + r[7] * dz,
            r[2] * dx + r[5] * dy + r[8] * dz};
}

// ---- Section ----------------------------------------------------------------

namespace {

// A face cut by the plane, from -edge to +edge, as (z, t).
SectionCurve faceCurve(const Surface& s, int index, SectionPlane plane) {
    SectionCurve c;
    c.surface = index;
    const auto half = clearHalf(s);
    const double h = plane == SectionPlane::YZ ? half[1] : half[0];
    for (int k = 0; k <= kSectionPoints; ++k) {
        const double t = -h + 2.0 * h * k / kSectionPoints;
        const double x = plane == SectionPlane::XZ ? t : 0.0;
        const double y = plane == SectionPlane::YZ ? t : 0.0;
        double sag = surfaceSag(s, x, y);
        if (!std::isfinite(sag)) sag = 0.0;
        const Point3 w = surfaceToWorld(s, {x, y, sag});
        c.pts.push_back({w[2], plane == SectionPlane::YZ ? w[1] : w[0]});
    }
    return c;
}

// The iris's two blades: from the clear edge outwards, on the stop's plane.
std::vector<SectionCurve> irisBlades(const Surface& s, int index, SectionPlane plane) {
    const auto half = clearHalf(s);
    const double h = plane == SectionPlane::YZ ? half[1] : half[0];
    const double outer = h * 1.35 + 1.0;
    std::vector<SectionCurve> out;
    for (const double side : {1.0, -1.0}) {
        SectionCurve c;
        c.surface = index;
        for (const double t : {side * h, side * outer}) {
            const double x = plane == SectionPlane::XZ ? t : 0.0;
            const double y = plane == SectionPlane::YZ ? t : 0.0;
            const Point3 w = surfaceToWorld(s, {x, y, 0.0});
            c.pts.push_back({w[2], plane == SectionPlane::YZ ? w[1] : w[0]});
        }
        out.push_back(std::move(c));
    }
    return out;
}

}  // namespace

LensSection buildSection(const OpticalSystem& system, const std::vector<ElementInfo>& elements,
                         SectionPlane plane, double sensorHalf) {
    LensSection out;
    out.sensorHalf = sensorHalf;
    const auto& surfaces = system.surfaces;
    for (std::size_t e = 0; e < elements.size(); ++e) {
        const ElementInfo& info = elements[e];
        const int first = info.firstSurface;
        const int n = surfaceCount(elements, e);
        if (first < 0 || n <= 0 || first + n > static_cast<int>(surfaces.size())) continue;
        SectionElement se;
        se.element = static_cast<int>(e);
        se.iris = info.isStop && !info.hasGlass;
        se.muted = true;
        for (int i = first; i < first + n; ++i) se.muted = se.muted && !surfaces[i].is_active;
        if (se.iris) {
            for (int i = first; i < first + n; ++i)
                if (surfaces[i].is_stop)
                    for (auto& c : irisBlades(surfaces[i], i, plane))
                        se.curves.push_back(std::move(c));
        } else {
            for (int i = first; i < first + n; ++i)
                se.curves.push_back(faceCurve(surfaces[i], i, plane));
            double iorSum = 0.0;
            int glass = 0;
            for (int k = 0; k + 1 < n; ++k) {
                const int i = first + k;
                if (!isGlassAfter(surfaces[i])) continue;
                // Front face from -edge to +edge, then the back face returning:
                // the rim walls close the outline.
                std::vector<Point2> poly = se.curves[k].pts;
                const auto& back = se.curves[k + 1].pts;
                poly.insert(poly.end(), back.rbegin(), back.rend());
                se.pieces.push_back(std::move(poly));
                se.pieceSurfaces.push_back({i, i + 1});
                iorSum += surfaces[i].ior;
                ++glass;
            }
            if (glass > 0) se.meanIor = iorSum / glass;
        }
        out.elements.push_back(std::move(se));
    }

    // Extent, sensor included.
    out.minZ = std::numeric_limits<double>::infinity();
    out.maxZ = -std::numeric_limits<double>::infinity();
    out.maxT = std::max(sensorHalf, 1.0);
    for (const auto& se : out.elements)
        for (const auto& c : se.curves)
            for (const auto& p : c.pts) {
                out.minZ = std::min(out.minZ, p[0]);
                out.maxZ = std::max(out.maxZ, p[0]);
                out.maxT = std::max(out.maxT, std::abs(p[1]));
            }
    out.minZ = std::min(out.minZ, 0.0);
    out.maxZ = std::max(out.maxZ, 0.0);
    return out;
}

ShapeHit hitSection(const LensSection& section, const Point2& p, double tolerance) {
    ShapeHit best;
    double bestDist = tolerance;
    for (const auto& se : section.elements)
        for (const auto& c : se.curves) {
            const double d = curveDistance(p, c.pts);
            if (d <= bestDist) {
                bestDist = d;
                best = {se.element, c.surface};
            }
        }
    if (best) return best;
    for (const auto& se : section.elements)
        for (std::size_t k = 0; k < se.pieces.size(); ++k) {
            if (!insidePolygon(p, se.pieces[k])) continue;
            // Inside the glass: the nearer of its two faces.
            const auto [a, b] = se.pieceSurfaces[k];
            double da = 1e30, db = 1e30;
            for (const auto& c : se.curves) {
                if (c.surface == a) da = curveDistance(p, c.pts);
                if (c.surface == b) db = curveDistance(p, c.pts);
            }
            return {se.element, da <= db ? a : b};
        }
    return best;
}

}  // namespace gl::design
