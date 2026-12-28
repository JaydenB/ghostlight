#include "gl/design/system_settings.h"

#include <algorithm>
#include <cmath>

namespace gl::design {

using Json = nlohmann::json;
namespace gls = ghostlight::settings;

namespace {

template <class T>
T clampv(T v, T lo, T hi) {
    if (!(v == v)) return lo;  // NaN
    return std::clamp(v, lo, hi);
}

constexpr std::size_t kMaxListLength = 12;

// Reads `key` into `out` when present; a wrong type throws.
template <class T>
void read(const Json& j, const char* key, T& out) {
    if (const auto it = j.find(key); it != j.end()) out = it->template get<T>();
}

}  // namespace

float AnalysisSettings::maxFieldDeg() const {
    float m = 0.0f;
    for (const auto& f : fields) m = std::max(m, std::hypot(f.xDeg, f.yDeg));
    return m;
}

void clampSettings(SystemSettings& s) {
    gls::clampSettings(s);

    auto& a = s.analysis;
    if (a.wavelengthsNm.empty()) a.wavelengthsNm = AnalysisSettings{}.wavelengthsNm;
    if (a.wavelengthsNm.size() > kMaxListLength) a.wavelengthsNm.resize(kMaxListLength);
    for (float& w : a.wavelengthsNm) w = clampv(w, 300.0f, 1100.0f);
    a.primary = clampv(a.primary, 0, static_cast<int>(a.wavelengthsNm.size()) - 1);
    if (a.fields.empty()) a.fields = {Field{}};
    if (a.fields.size() > kMaxListLength) a.fields.resize(kMaxListLength);
    for (auto& f : a.fields) {
        f.xDeg = clampv(f.xDeg, -89.0f, 89.0f);
        f.yDeg = clampv(f.yDeg, -89.0f, 89.0f);
    }
}

Json toJson(const SystemSettings& s) {
    Json j = gls::toJson(s);
    const auto& a = s.analysis;
    Json fields = Json::array();
    for (const auto& f : a.fields) fields.push_back({{"x_deg", f.xDeg}, {"y_deg", f.yDeg}});
    j["analysis"] = {{"wavelengths_nm", a.wavelengthsNm}, {"primary", a.primary}, {"fields", fields}};
    return j;
}

bool fromJson(const Json& j, SystemSettings& out, std::string* error) {
    SystemSettings s = out;
    try {
        gls::readJson(j, s);
        if (const auto it = j.find("analysis"); it != j.end()) {
            auto& a = s.analysis;
            read(*it, "wavelengths_nm", a.wavelengthsNm);
            read(*it, "primary", a.primary);
            if (const auto f = it->find("fields"); f != it->end()) {
                a.fields.clear();
                for (const auto& e : f->get<std::vector<Json>>()) {
                    Field field;
                    read(e, "x_deg", field.xDeg);
                    read(e, "y_deg", field.yDeg);
                    a.fields.push_back(field);
                }
            }
        }
    } catch (const gls::UnknownName& e) {
        if (error) *error = e.what();
        return false;
    } catch (const nlohmann::json::exception& e) {
        if (error) *error = e.what();
        return false;
    }
    clampSettings(s);
    out = std::move(s);
    return true;
}

std::optional<Json> getSetting(const SystemSettings& s, const std::string& path) {
    Json j = toJson(s);
    const Json* node = gls::json_path::find(j, path);
    if (!node) return std::nullopt;
    return *node;
}

bool setSetting(SystemSettings& s, const std::string& path, const Json& value, std::string* error) {
    Json j = toJson(s);
    Json* node = gls::json_path::find(j, path);
    if (!node) {
        if (error) *error = "no setting \"" + path + "\"";
        return false;
    }
    std::string why;
    if (!gls::json_path::sameKind(*node, value, why)) {
        if (error) *error = path + ": " + why;
        return false;
    }
    gls::json_path::merge(*node, value);
    SystemSettings next = s;
    if (!fromJson(j, next, error)) return false;
    s = std::move(next);
    return true;
}

const char* qualityPresetName(QualityPreset p) {
    const auto i = static_cast<std::size_t>(p);
    return i < std::size(gls::kQualityPresetNames) ? gls::kQualityPresetNames[i]
                                                   : gls::kQualityPresetNames[0];
}

}  // namespace gl::design
