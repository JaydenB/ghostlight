#include "gl/design/lens_snapshot.h"

#include "optical_system.h"

#include <atomic>
#include <map>

namespace gl::design {

std::uint64_t nextRevision() {
    static std::atomic<std::uint64_t> last{0};
    return ++last;
}

namespace {

// Same reads as the core's parse_transform: floats, missing values are 0.
ElementPose readPose(const Json& element) {
    ElementPose p;
    const auto t = element.find("transform");
    if (t == element.end() || !t->is_object()) return p;
    auto read3 = [&](const char* block, const char* const keys[3], float out[3]) {
        const auto b = t->find(block);
        if (b == t->end() || !b->is_object()) return;
        for (int i = 0; i < 3; ++i)
            if (b->contains(keys[i])) out[i] = (*b)[keys[i]].get<float>();
    };
    static const char* const xyz[3] = {"x", "y", "z"};
    static const char* const rot[3] = {"tilt_x", "tilt_y", "roll"};
    read3("position", xyz, p.pos);
    read3("rotation", rot, p.rotDeg);
    read3("pivot", xyz, p.pivot);
    return p;
}

bool isRelative(const Json& element) {
    const auto t = element.find("transform");
    if (t == element.end() || !t->is_object()) return false;
    const auto p = t->find("position");
    if (p == t->end() || !p->is_object()) return false;
    return p->value("mode", std::string("absolute")) == "relative_to_preceding";
}

}  // namespace

std::optional<LensLayout> readLayout(const Json& doc, const OpticalSystem& system) {
    LensLayout layout;
    const auto items = doc.find("optical_system");
    if (items == doc.end() || !items->is_array()) return std::nullopt;

    int next = 0;
    float prevZ = 0.0f;
    bool havePrev = false;
    for (const auto& el : *items) {
        if (el.value("type", std::string()) != "element") return std::nullopt;
        ElementInfo info;
        info.id = el.value("id", std::string());
        info.name = el.value("name", std::string());
        info.firstSurface = next;
        for (const auto& s : el.value("surfaces", Json::array())) {
            info.surfaceIds.push_back(s.value("id", std::string()));
            if (s.value("is_stop", false)) info.isStop = true;
        }
        for (const auto& m : el.value("materials", Json::array())) {
            const std::string g = m.value("glass", std::string());
            if (!g.empty() && g != "air" && g != "AIR") info.hasGlass = true;
        }
        info.pose = readPose(el);
        if (isRelative(el) && havePrev) info.pose.pos[2] += prevZ;
        prevZ = info.pose.pos[2];
        havePrev = true;
        next += static_cast<int>(info.surfaceIds.size());
        layout.elements.push_back(std::move(info));
    }
    // The loader emits surfaces in authored order; check that we agree.
    if (next != static_cast<int>(system.surfaces.size())) return std::nullopt;
    for (const auto& e : layout.elements)
        for (size_t k = 0; k < e.surfaceIds.size(); ++k)
            if (system.surface_ids[e.firstSurface + k] != e.surfaceIds[k]) return std::nullopt;

    std::map<std::string, int> byId;
    for (int i = 0; i < static_cast<int>(layout.elements.size()); ++i)
        if (!layout.elements[i].id.empty()) byId.emplace(layout.elements[i].id, i);
    const auto pivots = doc.find("pivots");
    if (pivots != doc.end() && pivots->is_array()) {
        for (const auto& jp : *pivots) {
            RigPivot p;
            for (const auto& id : jp.value("elements", Json::array())) {
                const auto it = byId.find(id.get<std::string>());
                if (it == byId.end()) return std::nullopt;  // the loader refuses these too
                p.elements.push_back(it->second);
            }
            const auto pp = jp.find("pivot_point");
            if (pp != jp.end() && pp->is_object()) {
                p.manual = pp->value("mode", std::string("centroid")) == "manual";
                p.point[0] = pp->value("x", 0.0f);
                p.point[1] = pp->value("y", 0.0f);
                p.point[2] = pp->value("z", 0.0f);
            }
            const auto off = jp.find("offset");
            if (off != jp.end() && off->is_object()) {
                const auto op = off->find("position");
                if (op != off->end() && op->is_object()) {
                    p.offPos[0] = op->value("x", 0.0f);
                    p.offPos[1] = op->value("y", 0.0f);
                    p.offPos[2] = op->value("z", 0.0f);
                }
                const auto orot = off->find("rotation");
                if (orot != off->end() && orot->is_object()) {
                    p.offRotDeg[0] = orot->value("tilt_x", 0.0f);
                    p.offRotDeg[1] = orot->value("tilt_y", 0.0f);
                    p.offRotDeg[2] = orot->value("roll", 0.0f);
                }
            }
            layout.pivots.push_back(std::move(p));
        }
    }
    return layout;
}

int LensSnapshot::surfaceIndex(std::string_view id) const {
    if (!system) return -1;
    const auto& ids = system->surface_ids;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return static_cast<int>(i);
    return -1;
}

int LensSnapshot::elementIndex(std::string_view id) const {
    if (!elements) return -1;
    for (size_t i = 0; i < elements->size(); ++i)
        if ((*elements)[i].id == id) return static_cast<int>(i);
    return -1;
}

int LensSnapshot::elementOfSurface(int surface) const {
    if (!elements) return -1;
    for (size_t i = 0; i < elements->size(); ++i) {
        const auto& e = (*elements)[i];
        if (surface >= e.firstSurface &&
            surface < e.firstSurface + static_cast<int>(e.surfaceIds.size()))
            return static_cast<int>(i);
    }
    return -1;
}

}  // namespace gl::design
