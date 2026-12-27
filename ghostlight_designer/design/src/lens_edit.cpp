#include "gl/design/lens_edit.h"

#include "gl/design/pose_bake.h"
#include "optical_system.h"

#include <cmath>

namespace gl::design {

namespace {

int findSurfaceIndex(const OpticalSystem& s, const std::string& id) {
    for (size_t i = 0; i < s.surface_ids.size(); ++i)
        if (s.surface_ids[i] == id) return static_cast<int>(i);
    return -1;
}

int elementOf(const LensLayout& layout, int surface) {
    for (size_t e = 0; e < layout.elements.size(); ++e) {
        const auto& el = layout.elements[e];
        if (surface >= el.firstSurface &&
            surface < el.firstSurface + static_cast<int>(el.surfaceIds.size()))
            return static_cast<int>(e);
    }
    return -1;
}

double curvature(double radius) {
    return radius == 0.0 ? 0.0 : 1.0 / radius;
}

double radiusFrom(double c) {
    return c == 0.0 ? 0.0 : 1.0 / c;
}

bool valueOk(const LensEdit& e) {
    if (!std::isfinite(e.value)) return false;
    switch (e.kind) {
        case LensEdit::Kind::Gap:
            return e.value >= 0.0;
        case LensEdit::Kind::ClearRadius:
            return e.value > 0.0;
        case LensEdit::Kind::AsphereTerm:
            return e.index >= 0;
        default:
            return true;
    }
}

// --- Drag path ---

bool applyOne(OpticalSystem& s, LensLayout& layout, const LensEdit& e, bool& moved) {
    if (!valueOk(e)) return false;
    if (e.kind == LensEdit::Kind::Bend) {
        int idx = -1;
        for (size_t k = 0; k < layout.elements.size(); ++k)
            if (layout.elements[k].id == e.id) idx = static_cast<int>(k);
        if (idx < 0 || !layout.elements[idx].hasGlass) return false;
        const auto& el = layout.elements[idx];
        for (size_t k = 0; k < el.surfaceIds.size(); ++k) {
            Surface& surf = s.surfaces[el.firstSurface + k];
            surf.radius = static_cast<float>(radiusFrom(curvature(surf.radius) + e.value / 1000.0));
        }
        return true;
    }

    const int i = findSurfaceIndex(s, e.id);
    if (i < 0) return false;
    Surface& surf = s.surfaces[i];
    switch (e.kind) {
        case LensEdit::Kind::Radius:
            surf.radius = static_cast<float>(e.value);
            return true;
        case LensEdit::Kind::ClearRadius:
            surf.semi_aperture = static_cast<float>(e.value);
            surf.refresh_aperture_profile();
            return true;
        case LensEdit::Kind::Conic:
            if (surf.form != FORM_ASPHERE) return false;
            surf.conic_k = static_cast<float>(e.value);
            return true;
        case LensEdit::Kind::AsphereTerm:
            if (surf.form != FORM_ASPHERE || e.index >= surf.n_asphere_terms) return false;
            surf.asphere_terms[e.index] = static_cast<float>(e.value);
            return true;
        case LensEdit::Kind::Gap: {
            const int el = elementOf(layout, i);
            if (el < 0) return false;
            const auto& info = layout.elements[el];
            const bool lastSurface =
                i == info.firstSurface + static_cast<int>(info.surfaceIds.size()) - 1;
            const bool lastElement = el + 1 == static_cast<int>(layout.elements.size());
            float delta;
            if (!lastSurface) {
                delta = static_cast<float>(e.value) - surf.thickness;
                surf.thickness = static_cast<float>(e.value);
            } else if (lastElement) {
                surf.thickness = static_cast<float>(e.value);
                delta = 0.0f;
            } else {
                delta = static_cast<float>(e.value - gapAfter(s, layout, e.id));
            }
            for (size_t k = el + 1; k < layout.elements.size(); ++k)
                layout.elements[k].pose.pos[2] += delta;
            moved = true;
            return true;
        }
        case LensEdit::Kind::Bend:
            break;
    }
    return false;
}

// --- Commit path ---

Json* formOf(Json& doc, const std::string& id) {
    const SurfaceRef ref = findSurface(doc, id);
    if (!ref) return nullptr;
    Json& s = doc["optical_system"][ref.element]["surfaces"][ref.surface];
    if (!s.contains("form") || !s["form"].is_object()) return nullptr;
    return &s["form"];
}

bool applyOne(Json& doc, const LensEdit& e) {
    if (!valueOk(e)) return false;
    if (e.kind == LensEdit::Kind::Bend) {
        const int idx = findElement(doc, e.id);
        if (idx < 0) return false;
        Json& el = doc["optical_system"][idx];
        bool glass = false;
        for (const auto& m : el.value("materials", Json::array())) {
            const std::string g = m.value("glass", std::string());
            if (!g.empty() && g != "air" && g != "AIR") glass = true;
        }
        if (!glass) return false;
        for (auto& s : el["surfaces"]) {
            Json& f = s["form"];
            f["radius"] = radiusFrom(curvature(f.value("radius", 0.0)) + e.value / 1000.0);
        }
        return true;
    }

    const SurfaceRef ref = findSurface(doc, e.id);
    if (!ref) return false;
    auto& els = doc["optical_system"];
    Json& el = els[ref.element];
    Json& s = el["surfaces"][ref.surface];
    switch (e.kind) {
        case LensEdit::Kind::Radius: {
            Json* f = formOf(doc, e.id);
            if (!f) return false;
            (*f)["radius"] = e.value;
            return true;
        }
        case LensEdit::Kind::ClearRadius:
            s["semi_aperture"] = e.value;
            return true;
        case LensEdit::Kind::Conic: {
            Json* f = formOf(doc, e.id);
            if (!f || f->value("type", std::string()) != "asphere") return false;
            (*f)["conic_constant"] = e.value;
            return true;
        }
        case LensEdit::Kind::AsphereTerm: {
            Json* f = formOf(doc, e.id);
            if (!f || f->value("type", std::string()) != "asphere") return false;
            if (!f->contains("terms") || !(*f)["terms"].is_array()) return false;
            if (e.index >= static_cast<int>((*f)["terms"].size())) return false;
            (*f)["terms"][e.index] = e.value;
            return true;
        }
        case LensEdit::Kind::Gap: {
            const auto nSurf = el["surfaces"].size();
            const bool lastSurface = static_cast<std::size_t>(ref.surface) + 1 == nSurf;
            const bool lastElement = static_cast<std::size_t>(ref.element) + 1 == els.size();
            if (!lastSurface) {
                const double old = s.value("thickness", 0.0);
                s["thickness"] = e.value;
                shiftElementsAfter(doc, ref.element, e.value - old);
            } else if (lastElement) {
                s["thickness"] = e.value;
            } else {
                const double old = gapAfterElement(doc, ref.element);
                shiftElementsAfter(doc, ref.element, e.value - old);
                // Ignored by the loader on all but the last element; files keep
                // it equal to the gap.
                doc["optical_system"][ref.element]["surfaces"][ref.surface]["thickness"] = e.value;
            }
            return true;
        }
        case LensEdit::Kind::Bend:
            break;
    }
    return false;
}

}  // namespace

double gapAfter(const OpticalSystem& system, const LensLayout& layout,
                const std::string& surfaceId) {
    const int i = findSurfaceIndex(system, surfaceId);
    if (i < 0) return -1.0;
    const int el = elementOf(layout, i);
    if (el < 0) return -1.0;
    const auto& info = layout.elements[el];
    const int last = info.firstSurface + static_cast<int>(info.surfaceIds.size()) - 1;
    if (i != last || el + 1 == static_cast<int>(layout.elements.size()))
        return system.surfaces[i].thickness;
    double end = info.pose.pos[2];
    for (int k = info.firstSurface; k < last; ++k) end += system.surfaces[k].thickness;
    return layout.elements[el + 1].pose.pos[2] - end;
}

bool applyDelta(OpticalSystem& system, LensLayout& layout, const LensDelta& delta) {
    OpticalSystem work = system;
    LensLayout workLayout = layout;
    bool moved = false;
    for (const auto& e : delta)
        if (!applyOne(work, workLayout, e, moved)) return false;
    if (moved && !bakePoses(work, workLayout)) return false;
    system = std::move(work);
    layout = std::move(workLayout);
    return true;
}

bool applyDelta(Json& doc, const LensDelta& delta) {
    Json work = doc;
    for (const auto& e : delta)
        if (!applyOne(work, e)) return false;
    doc = std::move(work);
    return true;
}

}  // namespace gl::design
