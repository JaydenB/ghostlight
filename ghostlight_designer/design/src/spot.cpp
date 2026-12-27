#include "gl/design/spot.h"

#include "optical_system.h"
#include "trace.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace gl::design {

namespace {

constexpr double kLaunchMarginMm = 20.0;
constexpr double kPi = 3.14159265358979323846;

// Axial ray first, then rings outward and fans counter-clockwise.
std::vector<std::pair<double, double>> pupilSamples(int rings, int fans) {
    std::vector<std::pair<double, double>> s{{0.0, 0.0}};
    if (rings <= 0 || fans <= 0) return s;
    for (int i = 1; i <= rings; ++i) {
        const double r = static_cast<double>(i) / rings;
        for (int j = 0; j < fans; ++j) {
            const double t = 2.0 * kPi * j / fans;
            s.emplace_back(r * std::cos(t), r * std::sin(t));
        }
    }
    return s;
}

}  // namespace

std::vector<SpotField> computeSpot(const OpticalSystem& lens, const SpotSpec& spec) {
    std::vector<SpotField> out;
    if (lens.surfaces.empty()) return out;
    const double pupil = std::max(0.5, static_cast<double>(lens.surfaces.front().semi_aperture));
    const double launchZ = static_cast<double>(lens.surfaces.front().z) - kLaunchMarginMm;
    const auto samples = pupilSamples(spec.rings, spec.fans);

    for (const float fy : spec.fieldsYDeg) {
        SpotField f;
        f.fieldYDeg = fy;
        // Collimated rays tilted in y; the launch disc doesn't follow the beam.
        const double by = std::tan(fy * kPi / 180.0);
        const double mag = std::sqrt(by * by + 1.0);
        const Vec3f dir(0.0f, static_cast<float>(by / mag), static_cast<float>(1.0 / mag));
        for (size_t w = 0; w < spec.wavelengthsNm.size(); ++w) {
            for (const auto& [u, v] : samples) {
                ++f.raysTotal;
                Ray r;
                r.origin = Vec3f(static_cast<float>(u * pupil), static_cast<float>(v * pupil),
                                 static_cast<float>(launchZ));
                r.dir = dir;
                r.lambda = spec.wavelengthsNm[w];
                const TraceResult t = trace_primary_ray(r, lens);
                if (t.status != TraceStatus::OK || !std::isfinite(t.position.x) ||
                    !std::isfinite(t.position.y))
                    continue;
                f.xs.push_back(t.position.x);
                f.ys.push_back(t.position.y);
                f.wavelength.push_back(static_cast<int>(w));
            }
        }
        const size_t n = f.xs.size();
        if (n > 0) {
            double cx = 0, cy = 0;
            for (size_t i = 0; i < n; ++i) {
                cx += f.xs[i];
                cy += f.ys[i];
            }
            cx /= n;
            cy /= n;
            double s = 0;
            for (size_t i = 0; i < n; ++i)
                s += (f.xs[i] - cx) * (f.xs[i] - cx) + (f.ys[i] - cy) * (f.ys[i] - cy);
            f.centroidX = cx;
            f.centroidY = cy;
            f.rmsMm = std::sqrt(s / n);
            f.hasRms = true;
        }
        out.push_back(std::move(f));
    }
    return out;
}

}  // namespace gl::design
