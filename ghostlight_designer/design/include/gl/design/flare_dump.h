#pragma once

#include "nlohmann/json.hpp"

#include "render_config.h"

#include <filesystem>
#include <string>
#include <vector>

namespace gl::design {

// Every field of a PointFlareConfig, named as the Python binding names them,
// with enums by their binding names ("ACESCG", "SPRITE"). The colour-space
// matrices and baffles are left out: the app never sets them.
// tools/compare_frame.py sets each one on a fresh ghostlight.PointFlareConfig.
nlohmann::ordered_json flareConfigToJson(const PointFlareConfig& cfg);

// One float32 plane as a NumPy .npy file (version 1.0, C order, shape
// height x width).
bool writeNpy(const std::filesystem::path& file, int width, int height,
              const std::vector<float>& data);

}  // namespace gl::design
