// Characterisation of the lens overrides before they were reshaped (aperture
// size and shape, front texture by path) and moved into ghostlight_settings:
// for every lens in lenses/, the stop and front surface each override gives,
// and the lens's widest f-number as the Designer and the core each work it
// out. tests/golden/lens_overrides.json was written by this test from the old
// code; later code must give the same surfaces. Delete the file to record it
// again (the test then fails once, so a re-record is never silent).
#include <doctest/doctest.h>

#include "gl/design/lens_document.h"
#include "gl/design/lens_metrics.h"
#include "gl/design/lens_overrides.h"
#include "test_lenses.h"

#include "lens_calibration.h"
#include "optical_system.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

using namespace gl::design;
using JsonDoc = nlohmann::json;

namespace {

// The override cases, written against whichever LensOverrides is current.
// Only this function and apply() change when the settings change shape.
enum class Case { StopDown, TooWide, Shape7, ShapeRound, Texture, Everything };
constexpr Case kCases[] = {Case::StopDown, Case::TooWide, Case::Shape7,
                           Case::ShapeRound, Case::Texture, Case::Everything};
const char* caseName(Case c) {
    switch (c) {
        case Case::StopDown: return "stop_down";
        case Case::TooWide: return "too_wide";
        case Case::Shape7: return "shape_7";
        case Case::ShapeRound: return "shape_round";
        case Case::Texture: return "texture";
        case Case::Everything: return "everything";
    }
    return "?";
}

LensOverrides overridesFor(Case c, double widest) {
    LensOverrides o;
    const bool all = c == Case::Everything;
    if (c == Case::StopDown || all) o.fStop = {true, static_cast<float>(widest * 2.0)};
    if (c == Case::TooWide) o.fStop = {true, static_cast<float>(widest * 0.5)};
    if (c == Case::Shape7 || all) {
        o.blades = {true, 7};
        o.rotationDeg = {true, 20.0f};
        o.curvature = {true, 0.3f};
    }
    if (c == Case::ShapeRound) {
        o.blades = {true, 0};
        o.rotationDeg = {true, 0.0f};
        o.curvature = {true, 0.0f};
    }
    if (c == Case::Texture || all) {
        o.texture = true;
        o.texturePath = "front_dust.png";
        o.textureSemiDiameterMm = all ? 9.0f : 0.0f;
    }
    return o;
}

OpticalSystem apply(const OpticalSystem& sys, const LensOverrides& o, const ApertureImage* tex) {
    return applyLensOverrides(sys, o, tex);
}

// A small grey ramp standing in for a loaded image.
ApertureImage testImage() {
    ApertureImage img;
    img.width = 8;
    img.height = 6;
    img.pixels.resize(48);
    for (std::size_t i = 0; i < img.pixels.size(); ++i) img.pixels[i] = static_cast<float>(i) / 47.0f;
    return img;
}

JsonDoc surfaceJson(const Surface& s) {
    return {{"semi_aperture", s.semi_aperture},
            {"aperture_semi_diameter", s.aperture_semi_diameter},
            {"aperture_shape", static_cast<int>(s.aperture_shape)},
            {"aperture_blades", s.aperture_blades},
            {"aperture_rotation_rad", s.aperture_rotation_rad},
            {"aperture_curvature", s.aperture_curvature}};
}

JsonDoc resultJson(const OpticalSystem& sys) {
    JsonDoc j;
    const auto stop = std::find_if(sys.surfaces.begin(), sys.surfaces.end(),
                                   [](const Surface& s) { return s.is_stop; });
    j["stop"] = stop == sys.surfaces.end() ? JsonDoc() : surfaceJson(*stop);
    j["front"] = surfaceJson(sys.surfaces.front());
    if (!sys.aperture_images.empty() && !sys.aperture_images.front().pixels.empty())
        j["front_image_semi_diameter"] = sys.aperture_images.front().semi_diameter;
    return j;
}

}  // namespace

TEST_CASE("Lens overrides match the characterisation recorded before the reshape") {
    const ApertureImage image = testImage();
    JsonDoc now = JsonDoc::object();
    double worst = 0.0;
    std::string worstLens;
    for (const auto& path : gl::test::libraryLenses()) {
        const auto doc = LensDocument::open(path);
        if (!doc) continue;
        const OpticalSystem& sys = *doc->snapshot()->system;
        const std::string name = std::filesystem::relative(path, gl::test::lensDir()).generic_string();
        JsonDoc row;
        const double designer = fNumber(sys);
        const double core = calibrate_lens(sys).f_number_y;
        row["f_number_designer"] = designer;
        row["f_number_core"] = core;
        if (designer > 0.0 && core > 0.0) {
            const double rel = std::abs(core - designer) / designer;
            if (rel > worst) {
                worst = rel;
                worstLens = name;
            }
        }
        if (designer > 0.0 && std::any_of(sys.surfaces.begin(), sys.surfaces.end(),
                                          [](const Surface& s) { return s.is_stop; }))
            for (Case c : kCases)
                row["cases"][caseName(c)] = resultJson(apply(sys, overridesFor(c, designer), &image));
        now[name] = row;
    }
    MESSAGE("f-number, Designer vs core calibration: largest relative difference " << worst
                                                                                  << " (" << worstLens << ")");

    const auto file = std::filesystem::path(GL_GOLDEN_DIR) / "lens_overrides.json";
    if (!std::filesystem::exists(file)) {
        std::ofstream(file) << now.dump(1) << "\n";
        FAIL("recorded " << file.string() << "; run again to compare");
    }
    JsonDoc golden;
    std::ifstream(file) >> golden;
    const JsonDoc diff = JsonDoc::diff(golden, now);
    CHECK_MESSAGE(diff.empty(), diff.dump(1));
}
