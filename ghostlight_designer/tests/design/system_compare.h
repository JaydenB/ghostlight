#pragma once

// Compares two loaded lenses field by field, for the drag path = commit path
// and pose bake = loader tests.
#include <doctest/doctest.h>

#include "optical_system.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace gl::test {

// Largest difference seen, for reporting how close the two paths are.
struct Worst {
    double value = 0.0;
    std::string what;
    void see(double diff, const char* field, size_t surface) {
        if (diff > value) {
            value = diff;
            what = std::string(field) + " on surface " + std::to_string(surface);
        }
    }
};

// `tol` is in mm for positions and relative for everything else. Both paths
// round to float, in different orders, so a few float steps apart is equal.
inline bool sameSystem(const OpticalSystem& a, const OpticalSystem& b, double tol,
                       Worst* worst = nullptr) {
    if (a.surfaces.size() != b.surfaces.size() || a.surface_ids != b.surface_ids) {
        if (worst) worst->what = "different surfaces";
        return false;
    }
    bool ok = true;
    auto check = [&](double x, double y, double scale, const char* field, size_t i) {
        const double diff = std::abs(x - y) / std::max(1.0, scale);
        if (worst) worst->see(diff, field, i);
        if (!(diff <= tol)) ok = false;
    };
    for (size_t i = 0; i < a.surfaces.size(); ++i) {
        const Surface& p = a.surfaces[i];
        const Surface& q = b.surfaces[i];
        // Positions sit up to a few hundred mm from the sensor, so they carry
        // float error proportional to that distance.
        check(p.z, q.z, std::abs(q.z), "z", i);
        check(p.decenter_x, q.decenter_x, std::abs(q.z), "decenter x", i);
        check(p.decenter_y, q.decenter_y, std::abs(q.z), "decenter y", i);
        check(p.thickness, q.thickness, std::abs(q.z), "thickness", i);
        // Radii compare by curvature, so flat and huge radii agree.
        const double cp = p.radius == 0.0f ? 0.0 : 1.0 / p.radius;
        const double cq = q.radius == 0.0f ? 0.0 : 1.0 / q.radius;
        check(cp * 1000.0, cq * 1000.0, std::abs(cq * 1000.0), "curvature", i);
        check(p.semi_aperture, q.semi_aperture, q.semi_aperture, "clear radius", i);
        check(p.conic_k, q.conic_k, std::abs(q.conic_k), "conic", i);
        for (int k = 0; k < MAX_ASPHERE_TERMS; ++k)
            check(p.asphere_terms[k], q.asphere_terms[k], std::abs(q.asphere_terms[k]),
                  "asphere term", i);
        for (int k = 0; k < 9; ++k) check(p.rot[k], q.rot[k], 1.0, "rotation", i);
        check(p.ior, q.ior, 1.0, "index", i);
        if (p.form != q.form || p.n_asphere_terms != q.n_asphere_terms ||
            p.cyl_axis != q.cyl_axis || p.is_stop != q.is_stop || p.is_active != q.is_active) {
            if (worst) worst->what = "form or flags differ on surface " + std::to_string(i);
            ok = false;
        }
    }
    return ok;
}

}  // namespace gl::test
