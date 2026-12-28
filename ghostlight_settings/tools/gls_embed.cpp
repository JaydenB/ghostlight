// gls_embed: parameters.jsonc -> two generated headers, at build time.
//
//   parameters_defaults.h  every setting's default and limits as constants,
//                          which the settings structs start from, and the
//                          sensor presets. So a default lives only in the
//                          JSON file.
//   parameters_text.h      the file itself, which the registry reads.
//
// It also checks the file: a mistake fails the build here, naming the row,
// rather than showing up as a strange panel.
//
//   gls_embed <parameters.jsonc> <output folder>
#include "nlohmann/json.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using Json = nlohmann::json;

namespace {

std::vector<std::string> g_errors;
std::set<std::string> g_ids;
std::ostringstream g_defaults;  // the body of namespace defaults
std::ostringstream g_limits;    // the body of namespace limits

void fail(const std::string& where, const std::string& what) {
    g_errors.push_back(where + ": " + what);
}

std::string ident(const std::string& id) {
    std::string out = id;
    for (char& c : out)
        if (c == '.') c = '_';
    return out;
}

// A float literal that reads back as exactly the float the struct held when
// the value was written in code (`0.12f`).
std::string floatLit(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(static_cast<float>(v)));
    std::string s = buf;
    if (s.find_first_of(".en") == std::string::npos) s += ".0";
    return s + "f";
}

std::string intLit(long long v) {
    return std::to_string(v);
}

std::string strLit(const std::string& v) {
    std::string out = "\"";
    for (char c : v) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

bool isInt(const Json& v) {
    return v.is_number_integer() || (v.is_number_float() && std::floor(v.get<double>()) == v.get<double>());
}

bool pair(const Json& p, const std::string& key, const std::string& where) {
    const auto it = p.find(key);
    if (it == p.end()) return false;
    if (!it->is_array() || it->size() != 2 || !(*it)[0].is_number() || !(*it)[1].is_number() ||
        (*it)[0].get<double>() > (*it)[1].get<double>()) {
        fail(where, "\"" + key + "\" must be [min, max]");
        return false;
    }
    return true;
}

void emitLimits(const Json& p, const std::string& name, bool asInt) {
    const auto& l = p["limits"];
    if (asInt) {
        g_limits << "inline constexpr int " << name << "_min = " << intLit(l[0].get<long long>()) << ";\n";
        g_limits << "inline constexpr int " << name << "_max = " << intLit(l[1].get<long long>()) << ";\n";
    } else {
        g_limits << "inline constexpr float " << name << "_min = " << floatLit(l[0].get<double>()) << ";\n";
        g_limits << "inline constexpr float " << name << "_max = " << floatLit(l[1].get<double>()) << ";\n";
    }
}

void checkInRange(const Json& p, double v, const std::string& where) {
    if (!p.contains("limits")) return;
    const double lo = p["limits"][0].get<double>(), hi = p["limits"][1].get<double>();
    if (v < lo || v > hi) fail(where, "default is outside \"limits\"");
}

void setting(const Json& p, const std::string& at) {
    if (!p.contains("id") || !p["id"].is_string()) return fail(at, "a setting needs a text \"id\"");
    const std::string id = p["id"];
    const std::string where = at + " (" + id + ")";
    if (!g_ids.insert(id).second) fail(where, "this id is declared twice");
    if (!p.contains("label") || !p["label"].is_string()) fail(where, "needs a \"label\"");
    if (!p.contains("type") || !p["type"].is_string()) return fail(where, "needs a \"type\"");
    if (!p.contains("default")) return fail(where, "needs a \"default\"");
    const std::string type = p["type"];
    const Json& d = p["default"];
    const std::string n = ident(id);
    const bool limits = pair(p, "limits", where);
    pair(p, "slider", where);

    if (type == "bool") {
        if (!d.is_boolean()) return fail(where, "default must be true or false");
        g_defaults << "inline constexpr bool " << n << " = " << (d.get<bool>() ? "true" : "false") << ";\n";
    } else if (type == "int") {
        if (!isInt(d)) return fail(where, "default must be a whole number");
        g_defaults << "inline constexpr int " << n << " = " << intLit(d.get<long long>()) << ";\n";
        if (p.contains("options")) {
            const auto& o = p["options"];
            if (!o.is_array() || o.empty()) return fail(where, "\"options\" must be a list of numbers");
            bool found = false;
            g_limits << "inline constexpr int " << n << "_options[] = {";
            for (std::size_t i = 0; i < o.size(); ++i) {
                if (!isInt(o[i])) fail(where, "\"options\" must be whole numbers");
                g_limits << (i ? ", " : "") << intLit(o[i].get<long long>());
                found |= o[i].get<long long>() == d.get<long long>();
            }
            g_limits << "};\n";
            if (!found) fail(where, "default is not one of the \"options\"");
        } else if (!limits) {
            fail(where, "an int needs \"limits\" or \"options\"");
        } else {
            emitLimits(p, n, true);
            checkInRange(p, d.get<double>(), where);
        }
    } else if (type == "float") {
        if (!d.is_number()) return fail(where, "default must be a number");
        if (!limits) return fail(where, "a float needs \"limits\"");
        g_defaults << "inline constexpr float " << n << " = " << floatLit(d.get<double>()) << ";\n";
        emitLimits(p, n, false);
        checkInRange(p, d.get<double>(), where);
    } else if (type == "choice") {
        const auto it = p.find("choices");
        if (it == p.end() || !it->is_array() || it->empty()) return fail(where, "a choice needs \"choices\"");
        if (!d.is_string()) return fail(where, "default must be one of the choices' names");
        bool found = false;
        std::set<std::string> names;
        for (const auto& c : *it) {
            if (!c.contains("name") || !c.contains("label")) {
                fail(where, "each choice needs a \"name\" and a \"label\"");
                continue;
            }
            if (!names.insert(c["name"].get<std::string>()).second) fail(where, "a choice name repeats");
            found |= c["name"] == d;
        }
        if (!found) fail(where, "default is not one of the choices' names");
        g_defaults << "inline constexpr const char* " << n << " = " << strLit(d) << ";\n";
    } else if (type == "colour") {
        if (!d.is_array() || d.size() != 3) return fail(where, "default must be [r, g, b]");
        if (!limits) return fail(where, "a colour needs \"limits\"");
        g_defaults << "inline constexpr float " << n << "[3] = {" << floatLit(d[0].get<double>()) << ", "
                   << floatLit(d[1].get<double>()) << ", " << floatLit(d[2].get<double>()) << "};\n";
        emitLimits(p, n, false);
    } else if (type == "text" || type == "path") {
        if (!d.is_string()) return fail(where, "default must be text");
        g_defaults << "inline constexpr const char* " << n << " = " << strLit(d) << ";\n";
    } else if (type == "flare_type") {
        if (!d.is_object() || !d.contains("on") || !d.contains("solo") || !d.contains("gain"))
            return fail(where, "default must be { \"on\", \"solo\", \"gain\" }");
        if (!limits) return fail(where, "a flare_type needs \"limits\" (its gain's)");
        g_defaults << "inline constexpr bool " << n << "_on = " << (d["on"].get<bool>() ? "true" : "false") << ";\n";
        g_defaults << "inline constexpr bool " << n << "_solo = " << (d["solo"].get<bool>() ? "true" : "false") << ";\n";
        g_defaults << "inline constexpr float " << n << "_gain = " << floatLit(d["gain"].get<double>()) << ";\n";
        emitLimits(p, n, false);
    } else if (type == "override") {
        const std::string vt = p.value("value_type", "");
        if (vt != "int" && vt != "float") return fail(where, "an override needs \"value_type\": int or float");
        if (!d.is_object() || !d.contains("on") || !d.contains("value"))
            return fail(where, "default must be { \"on\", \"value\" }");
        if (!limits) return fail(where, "an override needs \"limits\"");
        g_defaults << "inline constexpr bool " << n << "_on = " << (d["on"].get<bool>() ? "true" : "false") << ";\n";
        if (vt == "int")
            g_defaults << "inline constexpr int " << n << "_value = " << intLit(d["value"].get<long long>()) << ";\n";
        else
            g_defaults << "inline constexpr float " << n << "_value = " << floatLit(d["value"].get<double>()) << ";\n";
        emitLimits(p, n, vt == "int");
        checkInRange(p, d["value"].get<double>(), where);
    } else {
        fail(where, "unknown type \"" + type + "\"");
    }
}

void row(const Json& r, const std::string& at) {
    if (r.contains("id")) return setting(r, at);
    if (r.contains("placeholder")) {
        if (!r.contains("label")) fail(at, "a placeholder needs a \"label\"");
        return;
    }
    if (r.contains("widget")) {
        if (r.contains("settings"))
            for (std::size_t i = 0; i < r["settings"].size(); ++i)
                setting(r["settings"][i], at + " setting " + std::to_string(i + 1));
        return;
    }
    if (r.contains("inline")) {
        for (std::size_t i = 0; i < r["inline"].size(); ++i)
            setting(r["inline"][i], at + " item " + std::to_string(i + 1));
        return;
    }
    fail(at, "a row needs an \"id\", a \"placeholder\", a \"widget\" or \"inline\"");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: gls_embed <parameters.jsonc> <output folder>\n";
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << argv[1] << ": can't open\n";
        return 1;
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Json doc;
    try {
        doc = Json::parse(text, nullptr, true, /*ignore_comments=*/true);
    } catch (const Json::parse_error& e) {
        std::cerr << argv[1] << ": " << e.what() << "\n";
        return 1;
    }

    std::ostringstream presets;
    try {
        for (std::size_t t = 0; t < doc.at("tabs").size(); ++t) {
            const Json& tab = doc["tabs"][t];
            const std::string tn = "tab \"" + tab.value("name", std::to_string(t + 1)) + "\"";
            if (!tab.contains("name")) fail(tn, "needs a \"name\"");
            if (tab.contains("widget")) continue;
            if (!tab.contains("sections")) {
                fail(tn, "needs \"sections\" or a \"widget\"");
                continue;
            }
            for (std::size_t s = 0; s < tab["sections"].size(); ++s) {
                const Json& sec = tab["sections"][s];
                const std::string sn = tn + " section " + std::to_string(s + 1);
                if (!sec.contains("rows")) continue;
                for (std::size_t r = 0; r < sec["rows"].size(); ++r)
                    row(sec["rows"][r], sn + " row " + std::to_string(r + 1));
            }
        }
        for (const auto& p : doc.at("sensor_presets")) {
            presets << "    {" << strLit(p.at("name")) << ", " << floatLit(p.at("width_mm").get<double>())
                    << ", " << floatLit(p.at("height_mm").get<double>()) << "},\n";
        }
    } catch (const Json::exception& e) {
        fail(argv[1], e.what());
    }
    if (!g_errors.empty()) {
        for (const auto& e : g_errors) std::cerr << argv[1] << ": error: " << e << "\n";
        return 1;
    }

    const std::string dir = argv[2];
    {
        std::ofstream out(dir + "/parameters_defaults.h", std::ios::binary);
        out << "// Generated from ghostlight_settings/parameters.jsonc by gls_embed. Don't edit:\n"
               "// change the JSON file and rebuild.\n"
               "#pragma once\n\n"
               "namespace ghostlight::settings::generated {\n\n"
               "namespace defaults {\n"
            << g_defaults.str()
            << "}  // namespace defaults\n\n"
               "namespace limits {\n"
            << g_limits.str()
            << "}  // namespace limits\n\n"
               "struct SensorPresetRow {\n"
               "    const char* name;\n"
               "    float widthMm;\n"
               "    float heightMm;\n"
               "};\n"
               "inline constexpr SensorPresetRow sensor_presets[] = {\n"
            << presets.str()
            << "};\n\n"
               "}  // namespace ghostlight::settings::generated\n";
        if (!out) return 1;
    }
    {
        std::ofstream out(dir + "/parameters_text.h", std::ios::binary);
        out << "// Generated from ghostlight_settings/parameters.jsonc by gls_embed. Don't edit.\n"
               "#pragma once\n\n"
               "namespace ghostlight::settings::generated {\n\n"
               "inline constexpr char kParametersJson[] = {";
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (i % 16 == 0) out << "\n   ";
            char hex[16];
            std::snprintf(hex, sizeof(hex), " '\\x%02x',", static_cast<unsigned char>(text[i]));
            out << hex;
        }
        out << "\n    0};\n"
               "inline constexpr unsigned long kParametersJsonSize = "
            << text.size()
            << ";\n\n"
               "}  // namespace ghostlight::settings::generated\n";
        if (!out) return 1;
    }
    return 0;
}
