#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace gl::ui {

// Per-user preferences, what the old Designer kept in QSettings. There is no
// project or session file: the .lens file is the only document.
struct AppSettings {
    static constexpr std::size_t kMaxRecent = 10;

    std::vector<std::filesystem::path> recentFiles;  // newest first
    std::filesystem::path lastOpenDir;
    float gainStops = 0.0f;  // the viewer's gain on top of auto exposure
    bool hdr = true;         // show the picture in HDR where the display can

    // %APPDATA%\Ghostlight\Ghostlight Designer, the old Designer's folder, so
    // a user glass catalogue there (materials\user.json) still loads.
    static std::filesystem::path folder();
    static std::filesystem::path defaultFile() { return folder() / "settings.json"; }

    // Missing or unreadable files give the defaults.
    static AppSettings load(const std::filesystem::path& file);
    bool save(const std::filesystem::path& file) const;

    // Moves `path` to the front of the recent list.
    void addRecent(const std::filesystem::path& path);
    void removeRecent(const std::filesystem::path& path);
};

}  // namespace gl::ui
