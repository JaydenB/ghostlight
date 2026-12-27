#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct OpticalSystem;

namespace gl::design {

// One element of the lens as authored in the .lens file. The core's loader
// flattens elements away, so the document keeps this alongside.
struct ElementInfo {
    std::string id;
    std::string name;
    std::vector<std::string> surfaceIds;
    int firstSurface = 0;   // index of its first surface in OpticalSystem::surfaces
    bool isStop = false;    // holds the aperture stop
    bool hasGlass = false;  // has at least one glass material (a lens, not just an iris)
};

// Immutable view of the lens at one revision, read by worker threads.
struct LensSnapshot {
    std::uint64_t revision = 0;
    std::filesystem::path path;
    std::string name;
    std::shared_ptr<const OpticalSystem> system;
    std::shared_ptr<const OpticalSystem> original;  // as opened, for "before" numbers
    std::shared_ptr<const std::vector<ElementInfo>> elements;

    // Index of the surface with this UUID, or -1.
    int surfaceIndex(std::string_view id) const;
    // Index of the element with this UUID, or -1.
    int elementIndex(std::string_view id) const;
    // Index of the element holding surface `surface`, or -1.
    int elementOfSurface(int surface) const;
};

}  // namespace gl::design

namespace gl {
using LensPtr = std::shared_ptr<const design::LensSnapshot>;
}
