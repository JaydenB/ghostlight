// frame.dump writes what tools/compare_frame.py needs to re-render a frame
// through the Python binding: the config by binding names, and .npy planes.
#include <doctest/doctest.h>

#include "gl/design/flare_dump.h"
#include "gl/design/flare_settings.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

using namespace gl::design;

TEST_CASE("The dumped config names every field the app sets, enums by name") {
    FlareRequest r;
    r.render.starburst.on = r.render.veil.on = r.render.edge.on = true;
    r.filter.mode = GhostFilter::Mode::EXCLUDE;
    r.filter.pairs = {{2, 5}};
    r.quality = {640, 300, 10};
    const auto j = flareConfigToJson(buildFlareConfig(r));
    CHECK(j["ray_grid"] == 300);
    CHECK(j["output_cs"] == "ACESCG");
    CHECK(j["flare_gain"] == kFlareGain);
    CHECK(j["ghost_filter"]["mode"] == "EXCLUDE");
    CHECK(j["ghost_filter"]["pairs"].dump() == "[[2,5]]");
    CHECK(j["diffraction"]["starburst"] == true);
    CHECK(j["diffraction"]["starburst_engine"] == "SPRITE");
    CHECK(j["diffraction"]["scale_trim"] == 8.0f);
    CHECK(j["diffraction"]["matte_box"]["enabled"] == false);
    CHECK(j["gate"]["enabled"] == true);
    CHECK(j["gate"]["lobe"] == "GROOVED");
    CHECK(j["collect_stats"] == false);
}

TEST_CASE("A plane is written as a NumPy .npy file") {
    const auto file = std::filesystem::temp_directory_path() / "gl_npy_test.npy";
    const std::vector<float> data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    REQUIRE(writeNpy(file, 3, 2, data));
    CHECK_FALSE(writeNpy(file.string() + "x", 4, 2, data));  // size mismatch

    std::ifstream in(file, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    REQUIRE(bytes.size() > 10);
    CHECK(bytes.substr(0, 6) == "\x93NUMPY");
    const std::size_t headerLen =
        static_cast<unsigned char>(bytes[8]) | (static_cast<unsigned char>(bytes[9]) << 8);
    CHECK((10 + headerLen) % 64 == 0);
    const std::string header = bytes.substr(10, headerLen);
    CHECK(header.find("'shape': (2, 3)") != std::string::npos);
    CHECK(header.back() == '\n');
    REQUIRE(bytes.size() == 10 + headerLen + data.size() * sizeof(float));
    float last = 0.0f;
    std::memcpy(&last, bytes.data() + bytes.size() - sizeof(float), sizeof(float));
    CHECK(last == 6.0f);
}
