#include "gl/design/lens_json.h"

#include "optical_system.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>

namespace gl::design {

namespace {

std::filesystem::path tempPath(const std::filesystem::path& dir, const char* stem) {
    static std::atomic<unsigned> counter{0};
    std::ostringstream name;
    name << stem << '_' << std::random_device{}() << '_' << counter++ << ".lens";
    return dir / name.str();
}

bool isRelative(const Json& element) {
    const auto t = element.find("transform");
    if (t == element.end() || !t->is_object()) return false;
    const auto p = t->find("position");
    if (p == t->end() || !p->is_object()) return false;
    return p->value("mode", std::string("absolute")) == "relative_to_preceding";
}

double authoredZ(const Json& element) {
    const auto t = element.find("transform");
    if (t == element.end() || !t->is_object()) return 0.0;
    const auto p = t->find("position");
    if (p == t->end() || !p->is_object()) return 0.0;
    return p->value("z", 0.0);
}

void setAuthoredZ(Json& element, double z) {
    Json& t = element["transform"];
    if (!t.is_object()) t = Json::object();
    Json& p = t["position"];
    if (!p.is_object()) p = Json::object();
    p["z"] = z;
}

}  // namespace

std::optional<Json> readLensFile(const std::filesystem::path& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "Can't open " + path.string();
        return std::nullopt;
    }
    try {
        Json doc = Json::parse(in);
        if (!doc.is_object()) {
            if (error) *error = path.string() + " is not a lens file";
            return std::nullopt;
        }
        return doc;
    } catch (const std::exception& e) {
        if (error) *error = path.string() + ": " + e.what();
        return std::nullopt;
    }
}

std::string dumpLens(const Json& doc) {
    return doc.dump(2) + "\n";
}

bool writeLensFile(const Json& doc, const std::filesystem::path& path, std::string* error) {
    std::error_code ec;
    const auto dir = path.has_parent_path() ? path.parent_path() : std::filesystem::current_path();
    const auto tmp = tempPath(dir, ".ghostlight_save");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (error) *error = "Can't write to " + dir.string();
            return false;
        }
        out << dumpLens(doc);
        if (!out) {
            if (error) *error = "Writing " + tmp.string() + " failed";
            out.close();
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        if (error) *error = "Can't replace " + path.string() + ": " + ec.message();
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

std::optional<OpticalSystem> loadSystem(const Json& doc, std::string* error) {
    std::error_code ec;
    const auto tmp = tempPath(std::filesystem::temp_directory_path(ec), "ghostlight_commit");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (error) *error = "Can't write a temporary file";
            return std::nullopt;
        }
        out << doc.dump();
    }
    OpticalSystem system;
    const bool ok = system.load(tmp.string().c_str());
    std::filesystem::remove(tmp, ec);
    if (!ok || system.surfaces.empty()) {
        if (error) *error = "The core could not load this lens";
        return std::nullopt;
    }
    return system;
}

std::string newUuid() {
    static std::mutex m;
    static std::mt19937_64 rng{std::random_device{}() ^
                               (std::uint64_t(std::random_device{}()) << 32)};
    std::uint64_t a, b;
    {
        std::lock_guard lock(m);
        a = rng();
        b = rng();
    }
    a = (a & 0xFFFFFFFFFFFF0FFFull) | 0x0000000000004000ull;  // version 4
    b = (b & 0x3FFFFFFFFFFFFFFFull) | 0x8000000000000000ull;  // variant 1
    char out[37];
    std::snprintf(out, sizeof out, "%08x-%04x-%04x-%04x-%012llx", static_cast<unsigned>(a >> 32),
                  static_cast<unsigned>((a >> 16) & 0xFFFF), static_cast<unsigned>(a & 0xFFFF),
                  static_cast<unsigned>(b >> 48),
                  static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFull));
    return out;
}

Json newSurface(double clearRadius, double thickness) {
    Json s = Json::object();
    s["id"] = newUuid();
    s["semi_aperture"] = clearRadius;
    s["form"] = {{"type", "sphere"}, {"radius", 0.0}};
    s["thickness"] = thickness;
    return s;
}

Json newIris(double clearRadius) {
    Json el = Json::object();
    el["type"] = "element";
    el["id"] = newUuid();
    el["name"] = "Iris";
    el["transform"] = {{"position", {{"mode", "absolute"}, {"x", 0.0}, {"y", 0.0}, {"z", 0.0}}}};
    Json s = newSurface(clearRadius, 0.0);
    s["is_stop"] = true;
    s["modifiers"] = Json::array({{{"type", "aperture"}, {"shape", "circular"}}});
    el["surfaces"] = Json::array({s});
    el["materials"] = Json::array();
    return el;
}

Json newSinglet(const std::string& name, const std::string& glass, double clearRadius) {
    Json el = Json::object();
    el["type"] = "element";
    el["id"] = newUuid();
    el["name"] = name;
    el["transform"] = {{"position", {{"mode", "absolute"}, {"x", 0.0}, {"y", 0.0}, {"z", 0.0}}}};
    Json front = newSurface(clearRadius, 3.0);
    front["form"]["radius"] = 100.0;
    Json back = newSurface(clearRadius, 0.0);
    back["form"]["radius"] = -100.0;
    el["surfaces"] = Json::array({front, back});
    el["materials"] = Json::array({{{"glass", glass}}});
    return el;
}

Json newLens(const std::string& name) {
    Json doc = Json::object();
    doc["format"] = "ghostlight-optical";
    doc["version"] = {{"major", LENS_FORMAT_MAJOR}, {"minor", LENS_FORMAT_MINOR}};
    doc["metadata"] = {{"name", name}};
    doc["glass_catalogue"] = Json::object();
    Json iris = newIris(10.0);
    iris["surfaces"][0]["thickness"] = 50.0;  // back focal distance
    iris["transform"]["position"]["z"] = -50.0;
    doc["optical_system"] = Json::array({iris});
    doc["pivots"] = Json::array();
    return doc;
}

Json duplicateElement(const Json& element) {
    Json copy = element;
    copy["id"] = newUuid();
    if (copy.contains("surfaces"))
        for (auto& s : copy["surfaces"]) s["id"] = newUuid();
    return copy;
}

std::vector<double> resolvedZ(const Json& doc) {
    std::vector<double> z;
    const auto it = doc.find("optical_system");
    if (it == doc.end() || !it->is_array()) return z;
    for (const auto& el : *it) {
        const double own = authoredZ(el);
        z.push_back(isRelative(el) && !z.empty() ? z.back() + own : own);
    }
    return z;
}

void setResolvedZ(Json& doc, const std::vector<double>& z) {
    auto& els = doc["optical_system"];
    for (std::size_t i = 0; i < els.size() && i < z.size(); ++i) {
        const bool rel = isRelative(els[i]) && i > 0;
        const double want = rel ? z[i] - z[i - 1] : z[i];
        // Rounding noise from re-deriving a position is not a move.
        if (std::abs(authoredZ(els[i]) - want) > 1e-9) setAuthoredZ(els[i], want);
    }
}

void shiftElementsAfter(Json& doc, std::size_t e, double delta) {
    if (delta == 0.0) return;
    auto& els = doc["optical_system"];
    for (std::size_t k = e + 1; k < els.size(); ++k) {
        if (isRelative(els[k]) && k > e + 1) continue;
        setAuthoredZ(els[k], authoredZ(els[k]) + delta);
    }
}

double elementLength(const Json& element) {
    double len = 0.0;
    const auto it = element.find("surfaces");
    if (it == element.end() || !it->is_array()) return 0.0;
    for (std::size_t k = 0; k + 1 < it->size(); ++k) len += (*it)[k].value("thickness", 0.0);
    return len;
}

double gapAfterElement(const Json& doc, std::size_t e) {
    const auto& els = doc.at("optical_system");
    if (e + 1 >= els.size()) {
        const auto& surfaces = els.at(e).at("surfaces");
        return surfaces.empty() ? 0.0 : surfaces.back().value("thickness", 0.0);
    }
    const auto z = resolvedZ(doc);
    return z[e + 1] - (z[e] + elementLength(els[e]));
}

std::vector<double> gapsAfterElements(const Json& doc) {
    std::vector<double> gaps;
    const auto& els = doc.at("optical_system");
    const auto z = resolvedZ(doc);
    for (std::size_t e = 0; e < els.size(); ++e) {
        if (e + 1 < els.size()) {
            gaps.push_back(z[e + 1] - (z[e] + elementLength(els[e])));
        } else {
            const auto& surfaces = els[e].at("surfaces");
            gaps.push_back(surfaces.empty() ? 0.0 : surfaces.back().value("thickness", 0.0));
        }
    }
    return gaps;
}

void layOut(Json& doc, const std::vector<double>& gaps, std::optional<double> firstZ) {
    auto& els = doc["optical_system"];
    if (els.empty()) return;
    const std::vector<double> before = gapsAfterElements(doc);
    std::vector<double> z = resolvedZ(doc);
    if (firstZ) z[0] = *firstZ;
    for (std::size_t e = 1; e < els.size(); ++e)
        z[e] = z[e - 1] + elementLength(els[e - 1]) + gaps[e - 1];
    setResolvedZ(doc, z);
    // The last surface's thickness is the back focal distance on the last
    // element. On the others the loader ignores it, but files keep it equal to
    // the gap, so it is updated wherever a gap changed.
    for (std::size_t e = 0; e < els.size() && e < gaps.size(); ++e) {
        auto& surfaces = els[e]["surfaces"];
        if (surfaces.empty()) continue;
        if (e + 1 == els.size() || e >= before.size() || std::abs(before[e] - gaps[e]) > 1e-9)
            if (surfaces.back().value("thickness", 0.0) != gaps[e])
                surfaces.back()["thickness"] = gaps[e];
    }
}

int findElement(const Json& doc, const std::string& id) {
    const auto it = doc.find("optical_system");
    if (it == doc.end() || !it->is_array()) return -1;
    for (std::size_t e = 0; e < it->size(); ++e)
        if ((*it)[e].value("id", std::string()) == id) return static_cast<int>(e);
    return -1;
}

SurfaceRef findSurface(const Json& doc, const std::string& id) {
    const auto it = doc.find("optical_system");
    if (it == doc.end() || !it->is_array()) return {};
    for (std::size_t e = 0; e < it->size(); ++e) {
        const auto s = (*it)[e].find("surfaces");
        if (s == (*it)[e].end() || !s->is_array()) continue;
        for (std::size_t k = 0; k < s->size(); ++k)
            if ((*s)[k].value("id", std::string()) == id)
                return {static_cast<int>(e), static_cast<int>(k)};
    }
    return {};
}

}  // namespace gl::design
