#pragma once

#include "gl/design/lens_json.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct OpticalSystem;

namespace gl::design {

// An element's transform as authored, read the way the core's loader reads it
// (as floats). Position z is resolved: absolute even when the file says
// `relative_to_preceding`. This is before the pivot rig moves anything.
struct ElementPose {
    float pos[3] = {0, 0, 0};
    float rotDeg[3] = {0, 0, 0};  // tilt x, tilt y, roll
    float pivot[3] = {0, 0, 0};   // centre of rotation, from the first vertex
};

// One element of the lens as authored in the .lens file. The core's loader
// flattens elements away, so the document keeps this alongside.
struct ElementInfo {
    std::string id;
    std::string name;
    std::vector<std::string> surfaceIds;
    int firstSurface = 0;   // index of its first surface in OpticalSystem::surfaces
    bool isStop = false;    // holds the aperture stop
    bool hasGlass = false;  // has at least one glass material (a lens, not just an iris)
    ElementPose pose;
};

// One entry of the file's `pivots` rig, with element ids turned into indices.
struct RigPivot {
    std::vector<int> elements;
    bool manual = false;
    float point[3] = {0, 0, 0};
    float offPos[3] = {0, 0, 0};
    float offRotDeg[3] = {0, 0, 0};
};

// What the drag path needs to place surfaces without reloading the file.
struct LensLayout {
    std::vector<ElementInfo> elements;
    std::vector<RigPivot> pivots;
};

// Reads the layout from the JSON and checks it against the loaded system
// (same surfaces, same order). Empty if they disagree.
std::optional<LensLayout> readLayout(const Json& doc, const OpticalSystem& system);

// Immutable view of the lens at one revision, read by worker threads.
struct LensSnapshot {
    std::uint64_t revision = 0;  // unique across documents: a new lens is a new revision
    std::filesystem::path path;  // empty for a lens never saved
    std::string name;
    std::shared_ptr<const OpticalSystem> system;
    std::shared_ptr<const OpticalSystem> original;  // as opened, for "before" numbers
    // The lens's own system when System Properties' lens overrides are on
    // (then `system` is the overridden copy every panel analyses); null when
    // they're off. Editors show these numbers: they are what gets saved.
    std::shared_ptr<const OpticalSystem> authored;
    std::shared_ptr<const LensLayout> layout;
    std::shared_ptr<const std::vector<ElementInfo>> elements;  // points into layout
    // The .lens JSON as last committed. During a drag the system and layout
    // move ahead of it; numbers that can be dragged are read from those.
    std::shared_ptr<const Json> json;

    const OpticalSystem& authoredSystem() const { return authored ? *authored : *system; }

    // Index of the surface with this UUID, or -1.
    int surfaceIndex(std::string_view id) const;
    // Index of the element with this UUID, or -1.
    int elementIndex(std::string_view id) const;
    // Index of the element holding surface `surface`, or -1.
    int elementOfSurface(int surface) const;
};

// A revision no snapshot has had yet, counted across every document in the
// process, so anything keyed on revision (renders, panel jobs) sees a change
// even when a new lens is opened.
std::uint64_t nextRevision();

}  // namespace gl::design

namespace gl {
using LensPtr = std::shared_ptr<const design::LensSnapshot>;
}
