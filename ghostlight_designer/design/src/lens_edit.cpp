#include "gl/design/lens_edit.h"

#include "optical_system.h"

#include <cmath>

namespace gl::design {

namespace {

int findSurface(const OpticalSystem& s, const std::string& id) {
    for (size_t i = 0; i < s.surface_ids.size(); ++i)
        if (s.surface_ids[i] == id) return static_cast<int>(i);
    return -1;
}

const ElementInfo* findElement(const std::vector<ElementInfo>& elements, const std::string& id) {
    for (const auto& e : elements)
        if (e.id == id) return &e;
    return nullptr;
}

double curvature(float radius) {
    return radius == 0.0f ? 0.0 : 1.0 / radius;
}

float radiusFrom(double c) {
    return c == 0.0 ? 0.0f : static_cast<float>(1.0 / c);
}

bool applyOne(OpticalSystem& s, const std::vector<ElementInfo>& elements, const LensEdit& e) {
    if (!std::isfinite(e.value)) return false;
    switch (e.kind) {
        case LensEdit::Kind::Radius: {
            const int i = findSurface(s, e.id);
            if (i < 0) return false;
            s.surfaces[i].radius = static_cast<float>(e.value);
            return true;
        }
        case LensEdit::Kind::Gap: {
            const int i = findSurface(s, e.id);
            if (i < 0 || e.value < 0.0) return false;
            // Move every surface in front of the gap, keeping the sensor at z=0.
            // finalize() would re-lay z from thickness alone and drop pose offsets.
            const float delta = static_cast<float>(e.value) - s.surfaces[i].thickness;
            s.surfaces[i].thickness = static_cast<float>(e.value);
            for (int k = 0; k <= i; ++k) s.surfaces[k].z -= delta;
            return true;
        }
        case LensEdit::Kind::Bend: {
            const ElementInfo* el = findElement(elements, e.id);
            if (!el || !el->hasGlass) return false;
            const int n = static_cast<int>(el->surfaceIds.size());
            if (el->firstSurface + n > static_cast<int>(s.surfaces.size())) return false;
            for (int k = el->firstSurface; k < el->firstSurface + n; ++k) {
                auto& surf = s.surfaces[k];
                surf.radius = radiusFrom(curvature(surf.radius) + e.value / 1000.0);
            }
            return true;
        }
    }
    return false;
}

}  // namespace

bool applyDelta(OpticalSystem& system, const std::vector<ElementInfo>& elements,
                const LensDelta& delta) {
    OpticalSystem work = system;
    for (const auto& e : delta)
        if (!applyOne(work, elements, e)) return false;
    system = std::move(work);
    return true;
}

}  // namespace gl::design
