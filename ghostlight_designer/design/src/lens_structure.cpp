#include "gl/design/lens_structure.h"

#include <algorithm>
#include <cmath>

namespace gl::design {

namespace {

constexpr double kNewGap = 1.0;          // mm, gap left in front of an inserted element
constexpr double kAddedThickness = 2.0;  // mm of glass added behind a new last face

struct Fail {
    std::string why;
};

Json& elements(Json& doc) {
    Json& els = doc["optical_system"];
    if (!els.is_array()) throw Fail{"The lens has no element list."};
    return els;
}

Json& surfaceAt(Json& doc, const std::string& id, SurfaceRef* where = nullptr) {
    const SurfaceRef ref = findSurface(doc, id);
    if (!ref) throw Fail{"That surface no longer exists."};
    if (where) *where = ref;
    return doc["optical_system"][ref.element]["surfaces"][ref.surface];
}

int elementAt(const Json& doc, const std::string& id) {
    const int e = findElement(doc, id);
    if (e < 0) throw Fail{"That element no longer exists."};
    return e;
}

bool isGlass(const std::string& key) {
    return !key.empty() && key != "air" && key != "AIR";
}

// Removes every modifier of `type` and, if `replacement` isn't null, appends it.
void replaceModifier(Json& surface, const char* type, const Json& replacement) {
    Json kept = Json::array();
    if (surface.contains("modifiers") && surface["modifiers"].is_array())
        for (const auto& m : surface["modifiers"])
            if (m.value("type", std::string()) != type) kept.push_back(m);
    if (!replacement.is_null()) {
        if (!replacement.is_object() || replacement.value("type", std::string()) != type)
            throw Fail{std::string("Not a ") + type + " setting."};
        kept.push_back(replacement);
    }
    if (kept.empty())
        surface.erase("modifiers");
    else
        surface["modifiers"] = std::move(kept);
}

void apply(Json& doc, const InsertElement& e) {
    Json& els = elements(doc);
    const Json& el = e.element;
    if (!el.is_object() || el.value("type", std::string()) != "element" || !el.contains("id") ||
        !el.contains("surfaces") || !el["surfaces"].is_array() || el["surfaces"].empty() ||
        !el.contains("materials") || el["surfaces"].size() != el["materials"].size() + 1)
        throw Fail{"Not a valid element."};
    if (findElement(doc, el["id"].get<std::string>()) >= 0)
        throw Fail{"That element is already in the lens."};
    for (const auto& s : el["surfaces"])
        if (findSurface(doc, s.value("id", std::string())))
            throw Fail{"A surface id is already in use."};

    if (e.glasses.is_object()) {
        Json& cat = doc["glass_catalogue"];
        if (!cat.is_object()) cat = Json::object();
        for (auto it = e.glasses.begin(); it != e.glasses.end(); ++it)
            if (!cat.contains(it.key())) cat[it.key()] = it.value();
    }
    for (const auto& m : el["materials"]) {
        const std::string key = m.value("glass", std::string());
        if (isGlass(key) && !doc["glass_catalogue"].contains(key))
            throw Fail{"The glass " + key + " is not in the lens's glass list."};
    }

    std::vector<double> gaps = gapsAfterElements(doc);
    std::vector<double> z = resolvedZ(doc);
    Json added = el;
    // New elements are placed by the lay-out below; write them as absolute.
    added["transform"]["position"]["mode"] = "absolute";
    if (e.after.empty()) {
        const double len = elementLength(added);
        added["transform"]["position"]["z"] = (els.empty() ? 0.0 : z[0]) - len - kNewGap;
        els.insert(els.begin(), added);
        gaps.insert(gaps.begin(), kNewGap);
        layOut(doc, gaps, (els.size() > 1 ? z[0] : 0.0) - len - kNewGap);
        return;
    }
    const int a = elementAt(doc, e.after);
    const double taken = gaps[a];
    added["transform"]["position"]["z"] = z[a] + elementLength(els[a]) + kNewGap;
    els.insert(els.begin() + a + 1, added);
    gaps[a] = kNewGap;
    gaps.insert(gaps.begin() + a + 1, taken);
    layOut(doc, gaps);
}

void removeFromPivots(Json& doc, const std::string& id) {
    if (!doc.contains("pivots") || !doc["pivots"].is_array()) return;
    Json kept = Json::array();
    for (auto p : doc["pivots"]) {
        if (p.contains("elements") && p["elements"].is_array()) {
            Json ids = Json::array();
            for (const auto& x : p["elements"])
                if (x.get<std::string>() != id) ids.push_back(x);
            if (ids.empty()) continue;  // a pivot needs at least one element
            p["elements"] = std::move(ids);
        }
        kept.push_back(std::move(p));
    }
    doc["pivots"] = std::move(kept);
}

void apply(Json& doc, const DeleteElement& e) {
    Json& els = elements(doc);
    const int i = elementAt(doc, e.id);
    if (els.size() == 1) throw Fail{"A lens needs at least one element."};
    std::vector<double> gaps = gapsAfterElements(doc);
    const std::vector<double> z = resolvedZ(doc);
    const bool last = i + 1 == static_cast<int>(els.size());
    gaps.erase(gaps.begin() + (last ? i - 1 : i));
    els.erase(els.begin() + i);
    removeFromPivots(doc, e.id);
    layOut(doc, gaps, i == 0 ? z[1] : z[0]);
}

void apply(Json& doc, const MoveElement& e) {
    Json& els = elements(doc);
    const int i = elementAt(doc, e.id);
    const int j = i + (e.by < 0 ? -1 : 1);
    if (j < 0 || j >= static_cast<int>(els.size())) throw Fail{"It is already at the end."};
    const std::vector<double> gaps = gapsAfterElements(doc);
    const double firstZ = resolvedZ(doc)[0];
    std::swap(els[i], els[j]);
    // The first element may now be a relative one; nothing comes before it.
    layOut(doc, gaps, firstZ);
}

void apply(Json& doc, const InsertSurface& e) {
    SurfaceRef ref;
    surfaceAt(doc, e.after, &ref);
    Json& el = doc["optical_system"][ref.element];
    Json& surfaces = el["surfaces"];
    Json& mats = el["materials"];
    const int k = ref.surface;
    const int n = static_cast<int>(surfaces.size());
    const double clear = surfaces[k].value("semi_aperture", 10.0);
    if (k < n - 1) {
        const double t = surfaces[k].value("thickness", 0.0);
        Json s = newSurface(clear, t / 2.0);
        surfaces[k]["thickness"] = t / 2.0;
        surfaces.insert(surfaces.begin() + k + 1, s);
        mats.insert(mats.begin() + k + 1, mats[k]);
        return;
    }
    const double tail = surfaces[k].value("thickness", 0.0);
    Json s = newSurface(clear, tail);
    surfaces[k]["thickness"] = kAddedThickness;
    surfaces.push_back(s);
    mats.push_back(mats.empty() ? Json{{"glass", "air"}} : mats.back());
    if (ref.element + 1 < static_cast<int>(doc["optical_system"].size()))
        shiftElementsAfter(doc, ref.element, kAddedThickness);
}

void apply(Json& doc, const DeleteSurface& e) {
    SurfaceRef ref;
    surfaceAt(doc, e.id, &ref);
    Json& el = doc["optical_system"][ref.element];
    Json& surfaces = el["surfaces"];
    Json& mats = el["materials"];
    const int k = ref.surface;
    const int n = static_cast<int>(surfaces.size());
    if (n == 1) throw Fail{"An element needs at least one surface. Delete the element instead."};
    const double t = surfaces[k].value("thickness", 0.0);
    if (k == 0) {
        // The rest of the element stays where it is.
        std::vector<double> z = resolvedZ(doc);
        z[ref.element] += t;
        mats.erase(mats.begin());
        surfaces.erase(surfaces.begin());
        setResolvedZ(doc, z);
        return;
    }
    surfaces[k - 1]["thickness"] = surfaces[k - 1].value("thickness", 0.0) + t;
    mats.erase(mats.begin() + (k == n - 1 ? k - 1 : k));
    surfaces.erase(surfaces.begin() + k);
}

void apply(Json& doc, const SetForm& e) {
    Json& s = surfaceAt(doc, e.id);
    const Json old = s.value("form", Json::object());
    Json f = Json::object();
    f["type"] = e.type;
    f["radius"] = old.value("radius", 0.0);
    if (e.type == "sphere") {
    } else if (e.type == "asphere") {
        f["conic_constant"] = old.value("conic_constant", 0.0);
        Json terms = old.value("terms", Json::array());
        if (e.asphereTerms >= 0) {
            if (e.asphereTerms > 16) throw Fail{"At most 16 asphere terms."};
            while (static_cast<int>(terms.size()) < e.asphereTerms) terms.push_back(0.0);
            while (static_cast<int>(terms.size()) > e.asphereTerms) terms.erase(terms.size() - 1);
        }
        if (!terms.empty()) f["terms"] = std::move(terms);
    } else if (e.type == "cylindrical") {
        if (e.axis != "x" && e.axis != "y") throw Fail{"The cylinder axis is x or y."};
        f["axis"] = e.axis;
    } else {
        throw Fail{"Unknown form " + e.type + "."};
    }
    // Keep fields we don't know about.
    for (auto it = old.begin(); it != old.end(); ++it)
        if (!f.contains(it.key()) && it.key() != "conic_constant" && it.key() != "terms" &&
            it.key() != "axis")
            f[it.key()] = it.value();
    s["form"] = std::move(f);
}

void apply(Json& doc, const SetMaterial& e) {
    const int i = elementAt(doc, e.element);
    Json& mats = doc["optical_system"][i]["materials"];
    if (e.index < 0 || e.index >= static_cast<int>(mats.size()))
        throw Fail{"There is no glass there."};
    if (e.key.empty()) throw Fail{"No glass chosen."};
    Json& cat = doc["glass_catalogue"];
    if (!cat.is_object()) cat = Json::object();
    if (!e.glass.is_null()) {
        if (!e.glass.is_object() || !e.glass.contains("dispersion")) throw Fail{"Not a glass."};
        cat[e.key] = e.glass;
    } else if (isGlass(e.key) && !cat.contains(e.key)) {
        throw Fail{"The glass " + e.key + " is not in the lens's glass list."};
    }
    mats[e.index]["glass"] = e.key;
}

void apply(Json& doc, const SetCoating& e) {
    replaceModifier(surfaceAt(doc, e.id), "coating", e.coating);
}

void apply(Json& doc, const SetAperture& e) {
    replaceModifier(surfaceAt(doc, e.id), "aperture", e.aperture);
}

void apply(Json& doc, const SetStop& e) {
    surfaceAt(doc, e.id);
    for (auto& el : elements(doc))
        for (auto& s : el["surfaces"]) {
            if (s.value("id", std::string()) == e.id)
                s["is_stop"] = true;
            else if (s.contains("is_stop"))
                s.erase("is_stop");
        }
}

void apply(Json& doc, const SetActive& e) {
    Json& s = surfaceAt(doc, e.id);
    if (e.active)
        s.erase("is_active");  // the default; files omit it
    else
        s["is_active"] = false;
}

void apply(Json& doc, const RenameElement& e) {
    doc["optical_system"][elementAt(doc, e.id)]["name"] = e.name;
}

void apply(Json& doc, const RenameLens& e) {
    Json& meta = doc["metadata"];
    if (!meta.is_object()) meta = Json::object();
    meta["name"] = e.name;
}

}  // namespace

bool applyStructural(Json& doc, const StructuralEdit& edit, std::string* error) {
    Json work = doc;
    try {
        std::visit([&](const auto& e) { apply(work, e); }, edit);
    } catch (const Fail& f) {
        if (error) *error = f.why;
        return false;
    } catch (const std::exception& ex) {
        if (error) *error = ex.what();
        return false;
    }
    doc = std::move(work);
    return true;
}

Json modifierOf(const Json& surface, const char* type) {
    const auto it = surface.find("modifiers");
    if (it == surface.end() || !it->is_array()) return nullptr;
    Json found = nullptr;
    for (const auto& m : *it)
        if (m.value("type", std::string()) == type) found = m;  // last one wins, as in the loader
    return found;
}

}  // namespace gl::design
