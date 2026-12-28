#include "ghostlight/settings/settings_json.h"

#include <sstream>

namespace ghostlight::settings {

namespace {

// The JSON object a dotted id lives in, made if missing, and its last part.
Json& slot(Json& root, const std::string& id) {
    Json* node = &root;
    std::stringstream ss(id);
    std::string key;
    while (std::getline(ss, key, '.')) node = &(*node)[key];
    return *node;
}

// The value a dotted id names in `j`, or null when any part is missing.
const Json* lookup(const Json& j, const std::string& id) {
    const Json* node = &j;
    std::stringstream ss(id);
    std::string key;
    while (std::getline(ss, key, '.')) {
        const auto it = node->find(key);  // end() on a non-object
        if (it == node->end()) return nullptr;
        node = &*it;
    }
    return node;
}

}  // namespace

bool RenderSettings::operator==(const RenderSettings& o) const {
    return source == o.source && sourceStops == o.sourceStops && colour == o.colour &&
           ghosts == o.ghosts && veil == o.veil && starburst == o.starburst && edge == o.edge &&
           veilSpread == o.veilSpread && veilFalloff == o.veilFalloff &&
           starburstEngine == o.starburstEngine && starburstScaleTrim == o.starburstScaleTrim &&
           starburstSpectral == o.starburstSpectral && starburstGrid == o.starburstGrid &&
           gateStandoffMm == o.gateStandoffMm && gateRoughnessRad == o.gateRoughnessRad &&
           gateLobe == o.gateLobe && gateGrooveAniso == o.gateGrooveAniso &&
           gateGrooveAngleDeg == o.gateGrooveAngleDeg && hurb == o.hurb &&
           hurbKick == o.hurbKick && matteBox == o.matteBox && quality == o.quality;
}

RenderSettings RenderSettings::renderedPart() const {
    // Solo and gain back to their defaults on every flare type.
    Settings s;
    s.render = *this;
    for (const Param& p : registry().params) {
        FlareType* f = p.ref<FlareType>(s);
        if (!f) continue;
        f->solo = p.defaultValue.value("solo", false);
        f->gain = p.defaultValue.value("gain", 1.0f);
    }
    return s.render;
}

void clampSettings(Settings& s) {
    for (const Param& p : registry().params) p.clamp(s);
}

Json toJson(const Settings& s) {
    Json j = Json::object();
    for (const Param& p : registry().params) slot(j, p.id) = p.get(s);
    return j;
}

void readJson(const Json& j, Settings& s) {
    for (const Param& p : registry().params)
        if (const Json* v = lookup(j, p.id)) p.set(s, *v);
}

bool fromJson(const Json& j, Settings& out, std::string* error) {
    Settings s = out;
    try {
        readJson(j, s);
    } catch (const UnknownName& e) {
        if (error) *error = e.what();
        return false;
    } catch (const Json::exception& e) {
        if (error) *error = e.what();
        return false;
    }
    clampSettings(s);
    out = std::move(s);
    return true;
}

namespace json_path {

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

}  // namespace json_path

std::optional<Json> getSetting(const Settings& s, const std::string& path) {
    Json j = toJson(s);
    const Json* node = json_path::find(j, path);
    if (!node) return std::nullopt;
    return *node;
}

bool setSetting(Settings& s, const std::string& path, const Json& value, std::string* error) {
    Json j = toJson(s);
    Json* node = json_path::find(j, path);
    if (!node) {
        if (error) *error = "no setting \"" + path + "\"";
        return false;
    }
    std::string why;
    if (!json_path::sameKind(*node, value, why)) {
        if (error) *error = path + ": " + why;
        return false;
    }
    json_path::merge(*node, value);
    Settings next = s;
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

}  // namespace ghostlight::settings
