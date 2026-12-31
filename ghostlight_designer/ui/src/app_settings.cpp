#include "gl/ui/app_settings.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>

namespace gl::ui {

namespace {

std::string toUtf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::filesystem::path fromUtf8(const std::string& s) {
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

}  // namespace

std::filesystem::path AppSettings::folder() {
#ifdef _WIN32
    if (const char* appData = std::getenv("APPDATA"); appData && *appData)
        return std::filesystem::path(appData) / "Ghostlight" / "Ghostlight Designer";
#endif
    if (const char* home = std::getenv("HOME"); home && *home)
        return std::filesystem::path(home) / ".config" / "Ghostlight" / "Ghostlight Designer";
    return std::filesystem::current_path() / "ghostlight_settings";
}

AppSettings AppSettings::load(const std::filesystem::path& file) {
    AppSettings s;
    std::ifstream in(file, std::ios::binary);
    if (!in) return s;
    try {
        const auto j = nlohmann::json::parse(in);
        for (const auto& r : j.value("recent_files", nlohmann::json::array()))
            if (r.is_string() && s.recentFiles.size() < kMaxRecent)
                s.recentFiles.push_back(fromUtf8(r.get<std::string>()));
        s.lastOpenDir = fromUtf8(j.value("last_open_dir", std::string()));
        s.gainStops = j.value("gain_stops", 0.0f);
        s.hdr = j.value("hdr", true);
    } catch (const std::exception&) {
        return AppSettings{};  // a broken file is not worth refusing to start over
    }
    return s;
}

bool AppSettings::save(const std::filesystem::path& file) const {
    nlohmann::json j;
    j["recent_files"] = nlohmann::json::array();
    for (const auto& r : recentFiles) j["recent_files"].push_back(toUtf8(r));
    j["last_open_dir"] = toUtf8(lastOpenDir);
    j["gain_stops"] = gainStops;
    j["hdr"] = hdr;
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out << j.dump(2) << "\n";
    return static_cast<bool>(out);
}

void AppSettings::addRecent(const std::filesystem::path& path) {
    removeRecent(path);
    recentFiles.insert(recentFiles.begin(), path);
    if (recentFiles.size() > kMaxRecent) recentFiles.resize(kMaxRecent);
}

void AppSettings::removeRecent(const std::filesystem::path& path) {
    std::error_code ec;
    recentFiles.erase(std::remove_if(recentFiles.begin(), recentFiles.end(),
                                     [&](const std::filesystem::path& p) {
                                         return p == path ||
                                                std::filesystem::equivalent(p, path, ec);
                                     }),
                      recentFiles.end());
}

}  // namespace gl::ui
