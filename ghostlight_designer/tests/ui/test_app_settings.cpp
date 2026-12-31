// Per-user settings: recent files, last folder and gain survive a restart.
#include <doctest/doctest.h>

#include "gl/ui/app_settings.h"

#include <fstream>

using gl::ui::AppSettings;

TEST_CASE("Settings save and load, and a broken file gives the defaults") {
    const auto file = std::filesystem::temp_directory_path() / "gl_settings_test" / "settings.json";
    std::filesystem::remove_all(file.parent_path());
    CHECK(AppSettings::load(file).recentFiles.empty());  // missing file

    AppSettings s;
    s.addRecent("C:/lenses/a.lens");
    s.addRecent("C:/lenses/b.lens");
    s.addRecent("C:/lenses/a.lens");  // moves to the front, no duplicate
    s.lastOpenDir = "C:/lenses";
    s.gainStops = 1.5f;
    CHECK(s.hdr);  // on unless switched off
    s.hdr = false;
    REQUIRE(s.save(file));
    const AppSettings back = AppSettings::load(file);
    REQUIRE(back.recentFiles.size() == 2);
    CHECK(back.recentFiles[0] == std::filesystem::path("C:/lenses/a.lens"));
    CHECK(back.lastOpenDir == std::filesystem::path("C:/lenses"));
    CHECK(back.gainStops == 1.5f);
    CHECK_FALSE(back.hdr);

    std::ofstream(file) << "{ broken";
    CHECK(AppSettings::load(file).recentFiles.empty());
    std::filesystem::remove_all(file.parent_path());
}

TEST_CASE("The recent list keeps the newest ten") {
    AppSettings s;
    for (int i = 0; i < 15; ++i) s.addRecent("lens" + std::to_string(i) + ".lens");
    CHECK(s.recentFiles.size() == AppSettings::kMaxRecent);
    CHECK(s.recentFiles.front() == std::filesystem::path("lens14.lens"));
    s.removeRecent("lens14.lens");
    CHECK(s.recentFiles.front() == std::filesystem::path("lens13.lens"));
}

TEST_CASE("Settings live in the old Designer's folder") {
    const auto folder = AppSettings::folder().generic_string();
    CHECK(folder.find("Ghostlight/Ghostlight Designer") != std::string::npos);
}
