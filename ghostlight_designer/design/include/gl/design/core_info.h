#pragma once

#include <cstddef>
#include <filesystem>

namespace gl::design {

// What a quick look at a lens file tells us. Only here to prove the core links.
struct LensProbe {
    bool loaded = false;
    std::size_t surfaceCount = 0;
    bool onAxisReached = false;  // the axial ray reached the sensor
    double onAxisX = 0.0;        // landing position on the sensor, mm
    double onAxisY = 0.0;
};

// Loads the lens through the core and traces the axial ray on the CPU.
LensProbe probeLens(const std::filesystem::path& lensFile);

}  // namespace gl::design
