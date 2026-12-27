#include "gl/design/system_settings.h"

#include "gl/design/flare_quality.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace gl::design {

using Json = nlohmann::json;

namespace {

template <class E>
struct EnumName {
    E value;
    const char* name;
};

constexpr EnumName<SourceShape> kShapeNames[] = {{SourceShape::Point, "point"},
                                                 {SourceShape::Circle, "circle"},
                                                 {SourceShape::Rect, "rect"},
                                                 {SourceShape::Square, "square"},
                                                 {SourceShape::Polygon, "polygon"}};
constexpr EnumName<StarburstEngineChoice> kEngineNames[] = {
    {StarburstEngineChoice::Sprite, "sprite"}, {StarburstEngineChoice::Mdft, "mdft"}};
constexpr EnumName<GateLobeChoice> kLobeNames[] = {{GateLobeChoice::Grooved, "grooved"},
                                                   {GateLobeChoice::CauchyIso, "cauchy_iso"}};
constexpr EnumName<HurbKickChoice> kKickNames[] = {{HurbKickChoice::Lorentzian, "lorentzian"},
                                                   {HurbKickChoice::Gaussian, "gaussian"}};
constexpr EnumName<QualityPreset> kQualityNames[] = {{QualityPreset::Draft, "draft"},
                                                     {QualityPreset::Mid, "mid"},
                                                     {QualityPreset::High, "high"},
                                                     {QualityPreset::Custom, "custom"}};

template <class E, std::size_t N>
const char* nameOf(const EnumName<E> (&names)[N], E v) {
    for (const auto& n : names)
        if (n.value == v) return n.name;
    return names[0].name;
}

// Thrown inside fromJson for a name that isn't one of the enum's.
struct BadName {
    std::string what;
};

template <class E, std::size_t N>
E valueOf(const EnumName<E> (&names)[N], const std::string& s) {
    for (const auto& n : names)
        if (s == n.name) return n.value;
    throw BadName{"unknown name \"" + s + "\""};
}

// Reads `key` into `out` when present; a wrong type throws.
template <class T>
void read(const Json& j, const char* key, T& out) {
    if (const auto it = j.find(key); it != j.end()) out = it->template get<T>();
}

template <class E, std::size_t N>
void readEnum(const Json& j, const char* key, const EnumName<E> (&names)[N], E& out) {
    if (const auto it = j.find(key); it != j.end()) out = valueOf(names, it->get<std::string>());
}

template <class T>
Json overrideJson(const Override<T>& o) {
    return {{"on", o.on}, {"value", o.value}};
}
template <class T>
void readOverride(const Json& j, const char* key, Override<T>& o) {
    if (const auto it = j.find(key); it != j.end()) {
        read(*it, "on", o.on);
        read(*it, "value", o.value);
    }
}

Json flareTypeJson(const FlareType& f) {
    return {{"on", f.on}, {"solo", f.solo}, {"gain", f.gain}};
}
void readFlareType(const Json& j, const char* key, FlareType& f) {
    if (const auto it = j.find(key); it != j.end()) {
        read(*it, "on", f.on);
        read(*it, "solo", f.solo);
        read(*it, "gain", f.gain);
    }
}

template <class T>
T clampv(T v, T lo, T hi) {
    if (!(v == v)) return lo;  // NaN
    return std::clamp(v, lo, hi);
}

constexpr int kStarburstGrids[] = {512, 1024, 2048, 4096};
constexpr std::size_t kMaxListLength = 12;

// The value at `path` inside `root`, or null.
Json* find(Json& root, const std::string& path) {
    Json* node = &root;
    std::stringstream ss(path);
    std::string key;
    while (std::getline(ss, key, '.')) {
        if (!node->is_object()) return nullptr;
        auto it = node->find(key);
        if (it == node->end()) return nullptr;
        node = &*it;
    }
    return node;
}

// Same kind of JSON value: numbers are interchangeable, objects must only
// name keys that exist, lists can be replaced wholesale.
bool sameKind(const Json& have, const Json& want, std::string& why) {
    if (have.is_number() && want.is_number()) return true;
    if (have.is_boolean() && want.is_boolean()) return true;
    if (have.is_string() && want.is_string()) return true;
    if (have.is_array() && want.is_array()) return true;
    if (have.is_object() && want.is_object()) {
        for (auto it = want.begin(); it != want.end(); ++it) {
            const auto h = have.find(it.key());
            if (h == have.end()) {
                why = "no setting \"" + it.key() + "\"";
                return false;
            }
            if (!sameKind(*h, it.value(), why)) return false;
        }
        return true;
    }
    why = "expected " + std::string(have.type_name()) + ", got " + want.type_name();
    return false;
}

void merge(Json& have, const Json& want) {
    if (have.is_object() && want.is_object()) {
        for (auto it = want.begin(); it != want.end(); ++it) merge(have[it.key()], it.value());
    } else {
        have = want;
    }
}

}  // namespace

float AnalysisSettings::maxFieldDeg() const {
    float m = 0.0f;
    for (const auto& f : fields) m = std::max(m, std::hypot(f.xDeg, f.yDeg));
    return m;
}

RenderSettings RenderSettings::renderedPart() const {
    RenderSettings r = *this;
    for (FlareType* f : {&r.ghosts, &r.veil, &r.starburst, &r.edge}) {
        f->solo = false;
        f->gain = 1.0f;
    }
    return r;
}

void clampSettings(SystemSettings& s) {
    auto& l = s.lens;
    l.fStop.value = clampv(l.fStop.value, 0.5f, 64.0f);
    l.blades.value = clampv(l.blades.value, 0, 16);
    if (l.blades.value > 0 && l.blades.value < 3) l.blades.value = 3;
    l.rotationDeg.value = clampv(l.rotationDeg.value, -360.0f, 360.0f);
    l.curvature.value = clampv(l.curvature.value, -1.0f, 1.0f);
    l.textureSemiDiameterMm = clampv(l.textureSemiDiameterMm, 0.0f, 1000.0f);

    s.sensor.widthMm = clampv(s.sensor.widthMm, 1.0f, 200.0f);
    s.sensor.heightMm = clampv(s.sensor.heightMm, 1.0f, 200.0f);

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

    auto& r = s.render;
    r.source.widthDeg = clampv(r.source.widthDeg, kSourceSizeMinDeg, kSourceSizeMaxDeg);
    r.source.heightDeg = clampv(r.source.heightDeg, kSourceSizeMinDeg, kSourceSizeMaxDeg);
    r.source.rotationDeg = clampv(r.source.rotationDeg, -360.0f, 360.0f);
    r.source.sides = clampv(r.source.sides, kSourceSidesMin, kSourceSidesMax);
    r.source.samples = clampv(r.source.samples, kSourceSamplesMin, kSourceSamplesMax);
    r.sourceStops = clampv(r.sourceStops, -20.0f, 20.0f);
    for (float& c : r.colour) c = clampv(c, 0.0f, 100.0f);
    for (FlareType* f : {&r.ghosts, &r.veil, &r.starburst, &r.edge})
        f->gain = clampv(f->gain, 0.0f, 100.0f);
    r.veilSpread = clampv(r.veilSpread, 0.001f, 4.0f);
    r.veilFalloff = clampv(r.veilFalloff, 1.0f, 3.0f);
    r.starburstScaleTrim = clampv(r.starburstScaleTrim, 1.0f, 200.0f);
    r.starburstSpectral = clampv(r.starburstSpectral, 0, 64);
    // The grid is a power of two the old dialog offered: snap to the nearest.
    int best = kStarburstGrids[0];
    for (int g : kStarburstGrids)
        if (std::abs(g - r.starburstGrid) < std::abs(best - r.starburstGrid)) best = g;
    r.starburstGrid = best;
    r.gateStandoffMm = clampv(r.gateStandoffMm, 0.0f, 100.0f);
    r.gateRoughnessRad = clampv(r.gateRoughnessRad, 0.0f, 0.5f);
    r.gateGrooveAniso = clampv(r.gateGrooveAniso, 0.0f, 1.0f);
    r.gateGrooveAngleDeg = clampv(r.gateGrooveAngleDeg, -180.0f, 180.0f);
    auto& m = r.matteBox;
    m.depthMm = clampv(m.depthMm, 1.0f, 1000.0f);
    for (float* e : {&m.topMm, &m.bottomMm, &m.leftMm, &m.rightMm}) *e = clampv(*e, 0.5f, 300.0f);
    auto& q = r.quality;
    q.rayGrid = clampv(q.rayGrid, 16, 2048);
    q.spectralSamples = clampv(q.spectralSamples, 1, 32);
    q.width = q.width <= 0 ? 0 : clampv(q.width, 64, kSettledMaxWidth);
}

Json toJson(const SystemSettings& s) {
    const auto& l = s.lens;
    const auto& a = s.analysis;
    const auto& r = s.render;
    Json fields = Json::array();
    for (const auto& f : a.fields) fields.push_back({{"x_deg", f.xDeg}, {"y_deg", f.yDeg}});
    return {
        {"lens",
         {{"f_stop", overrideJson(l.fStop)},
          {"blades", overrideJson(l.blades)},
          {"rotation_deg", overrideJson(l.rotationDeg)},
          {"curvature", overrideJson(l.curvature)},
          {"texture", l.texture},
          {"texture_path", l.texturePath},
          {"texture_semi_diameter_mm", l.textureSemiDiameterMm}}},
        {"sensor",
         {{"preset", s.sensor.preset},
          {"width_mm", s.sensor.widthMm},
          {"height_mm", s.sensor.heightMm}}},
        {"analysis",
         {{"wavelengths_nm", a.wavelengthsNm}, {"primary", a.primary}, {"fields", fields}}},
        {"render",
         {{"source",
           {{"shape", nameOf(kShapeNames, r.source.shape)},
            {"width_deg", r.source.widthDeg},
            {"height_deg", r.source.heightDeg},
            {"rotation_deg", r.source.rotationDeg},
            {"sides", r.source.sides},
            {"samples", r.source.samples}}},
          {"source_stops", r.sourceStops},
          {"colour", r.colour},
          {"ghosts", flareTypeJson(r.ghosts)},
          {"veil", flareTypeJson(r.veil)},
          {"starburst", flareTypeJson(r.starburst)},
          {"edge", flareTypeJson(r.edge)},
          {"veil_spread", r.veilSpread},
          {"veil_falloff", r.veilFalloff},
          {"starburst_engine", nameOf(kEngineNames, r.starburstEngine)},
          {"starburst_scale_trim", r.starburstScaleTrim},
          {"starburst_spectral", r.starburstSpectral},
          {"starburst_grid", r.starburstGrid},
          {"gate_standoff_mm", r.gateStandoffMm},
          {"gate_roughness_rad", r.gateRoughnessRad},
          {"gate_lobe", nameOf(kLobeNames, r.gateLobe)},
          {"gate_groove_aniso", r.gateGrooveAniso},
          {"gate_groove_angle_deg", r.gateGrooveAngleDeg},
          {"hurb", r.hurb},
          {"hurb_kick", nameOf(kKickNames, r.hurbKick)},
          {"matte_box",
           {{"on", r.matteBox.on},
            {"depth_mm", r.matteBox.depthMm},
            {"top_mm", r.matteBox.topMm},
            {"bottom_mm", r.matteBox.bottomMm},
            {"left_mm", r.matteBox.leftMm},
            {"right_mm", r.matteBox.rightMm}}},
          {"quality",
           {{"preset", nameOf(kQualityNames, r.quality.preset)},
            {"ray_grid", r.quality.rayGrid},
            {"spectral_samples", r.quality.spectralSamples},
            {"width", r.quality.width}}}}},
    };
}

bool fromJson(const Json& j, SystemSettings& out, std::string* error) {
    SystemSettings s = out;
    try {
        if (const auto it = j.find("lens"); it != j.end()) {
            auto& l = s.lens;
            readOverride(*it, "f_stop", l.fStop);
            readOverride(*it, "blades", l.blades);
            readOverride(*it, "rotation_deg", l.rotationDeg);
            readOverride(*it, "curvature", l.curvature);
            read(*it, "texture", l.texture);
            read(*it, "texture_path", l.texturePath);
            read(*it, "texture_semi_diameter_mm", l.textureSemiDiameterMm);
        }
        if (const auto it = j.find("sensor"); it != j.end()) {
            read(*it, "preset", s.sensor.preset);
            read(*it, "width_mm", s.sensor.widthMm);
            read(*it, "height_mm", s.sensor.heightMm);
        }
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
        if (const auto it = j.find("render"); it != j.end()) {
            auto& r = s.render;
            if (const auto src = it->find("source"); src != it->end()) {
                readEnum(*src, "shape", kShapeNames, r.source.shape);
                read(*src, "width_deg", r.source.widthDeg);
                read(*src, "height_deg", r.source.heightDeg);
                read(*src, "rotation_deg", r.source.rotationDeg);
                read(*src, "sides", r.source.sides);
                read(*src, "samples", r.source.samples);
            }
            read(*it, "source_stops", r.sourceStops);
            read(*it, "colour", r.colour);
            readFlareType(*it, "ghosts", r.ghosts);
            readFlareType(*it, "veil", r.veil);
            readFlareType(*it, "starburst", r.starburst);
            readFlareType(*it, "edge", r.edge);
            read(*it, "veil_spread", r.veilSpread);
            read(*it, "veil_falloff", r.veilFalloff);
            readEnum(*it, "starburst_engine", kEngineNames, r.starburstEngine);
            read(*it, "starburst_scale_trim", r.starburstScaleTrim);
            read(*it, "starburst_spectral", r.starburstSpectral);
            read(*it, "starburst_grid", r.starburstGrid);
            read(*it, "gate_standoff_mm", r.gateStandoffMm);
            read(*it, "gate_roughness_rad", r.gateRoughnessRad);
            readEnum(*it, "gate_lobe", kLobeNames, r.gateLobe);
            read(*it, "gate_groove_aniso", r.gateGrooveAniso);
            read(*it, "gate_groove_angle_deg", r.gateGrooveAngleDeg);
            read(*it, "hurb", r.hurb);
            readEnum(*it, "hurb_kick", kKickNames, r.hurbKick);
            if (const auto m = it->find("matte_box"); m != it->end()) {
                read(*m, "on", r.matteBox.on);
                read(*m, "depth_mm", r.matteBox.depthMm);
                read(*m, "top_mm", r.matteBox.topMm);
                read(*m, "bottom_mm", r.matteBox.bottomMm);
                read(*m, "left_mm", r.matteBox.leftMm);
                read(*m, "right_mm", r.matteBox.rightMm);
            }
            if (const auto q = it->find("quality"); q != it->end()) {
                readEnum(*q, "preset", kQualityNames, r.quality.preset);
                read(*q, "ray_grid", r.quality.rayGrid);
                read(*q, "spectral_samples", r.quality.spectralSamples);
                read(*q, "width", r.quality.width);
            }
        }
    } catch (const BadName& e) {
        if (error) *error = e.what;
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
    const Json* node = find(j, path);
    if (!node) return std::nullopt;
    return *node;
}

bool setSetting(SystemSettings& s, const std::string& path, const Json& value, std::string* error) {
    Json j = toJson(s);
    Json* node = find(j, path);
    if (!node) {
        if (error) *error = "no setting \"" + path + "\"";
        return false;
    }
    std::string why;
    if (!sameKind(*node, value, why)) {
        if (error) *error = path + ": " + why;
        return false;
    }
    merge(*node, value);
    SystemSettings next = s;
    if (!fromJson(j, next, error)) return false;
    s = std::move(next);
    return true;
}

bool applySensorPreset(SensorSettings& s, const std::string& name) {
    for (const auto& p : kSensorPresets) {
        if (name != p.name) continue;
        s = {p.name, p.widthMm, p.heightMm};
        return true;
    }
    return false;
}

FlareQuality settledQuality(const QualitySettings& q, int viewerWidth) {
    const int width = std::clamp(viewerWidth, 64, kSettledMaxWidth);
    const int grid = settledRayGrid(width);
    switch (q.preset) {
        case QualityPreset::Draft:
            return {width, std::max(64, grid / 2), 4};
        case QualityPreset::High:
            return {width, std::min(2048, grid * 4 / 3), 16};
        case QualityPreset::Custom:
            return {q.width > 0 ? q.width : width, q.rayGrid, q.spectralSamples};
        case QualityPreset::Mid:
            break;
    }
    return {width, grid, kSettled.spectralSamples};
}

const char* qualityPresetName(QualityPreset p) {
    return nameOf(kQualityNames, p);
}

}  // namespace gl::design
