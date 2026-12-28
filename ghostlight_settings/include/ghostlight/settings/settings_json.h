#pragma once

// Saving, loading and range-limiting Settings, all through the registry: a
// setting's JSON name is its id ("render.matte_box.depth_mm" is
// {"render": {"matte_box": {"depth_mm": ...}}}), choices are saved by name.

#include "ghostlight/settings/registry.h"
#include "ghostlight/settings/types.h"

#include <optional>
#include <string>

namespace ghostlight::settings {

// Brings every value inside its limits.
void clampSettings(Settings& s);

// The whole set as JSON.
Json toJson(const Settings& s);
// Reads what `j` names into `s`; missing keys keep their values. Throws on a
// wrong type (nlohmann's error) or an unknown choice name (UnknownName).
// Doesn't clamp.
void readJson(const Json& j, Settings& s);
// Back from JSON, then clamped. False with `error` set on a wrong type or an
// unknown name; `s` is unchanged then.
bool fromJson(const Json& j, Settings& s, std::string* error = nullptr);

// One value by id or deeper path, e.g. "render.matte_box.depth_mm" or
// "lens.f_stop.value".
std::optional<Json> getSetting(const Settings& s, const std::string& path);
// Sets one value by path, then clamps. False with `error` set for an unknown
// path or a value of the wrong kind.
bool setSetting(Settings& s, const std::string& path, const Json& value,
                std::string* error = nullptr);

// Sets the sensor to a named preset. False if there is none by that name.
bool applySensorPreset(SensorSettings& s, const std::string& name);

// The pieces getSetting and setSetting are made of, for a host whose
// settings hold more than Settings (the Designer's analysis lists).
namespace json_path {
// The value at a dotted `path` inside `root`, or null.
Json* find(Json& root, const std::string& path);
// Whether `want` may replace `have`: numbers are interchangeable, objects
// must only name keys that exist, lists can be replaced wholesale.
bool sameKind(const Json& have, const Json& want, std::string& why);
// `want` written over `have`, objects key by key.
void merge(Json& have, const Json& want);
}  // namespace json_path

}  // namespace ghostlight::settings
