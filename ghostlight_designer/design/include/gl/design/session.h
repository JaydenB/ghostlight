#pragma once

#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace gl::design {

// A ghost, named by the two surfaces it bounces between (front first).
struct GhostId {
    std::string surfA;
    std::string surfB;
    bool empty() const { return surfA.empty(); }
    bool operator==(const GhostId&) const = default;
};

// What is selected in the Optical Design Editor, by UUID. Properties shows it.
struct Selection {
    std::string element;  // the element, or the one holding the surface
    std::string surface;  // empty when a whole element is selected
    int material = -1;    // a material row: the glass after surface `material`
    bool empty() const { return element.empty(); }
    // Selecting is UI state only: it never reruns panel jobs.
    bool operator==(const Selection&) const { return true; }
};

// Shared state that isn't part of the lens. UI thread only; jobs copy what
// they need. Nothing here is saved; it resets when another lens opens.
struct Session {
    // Light position as a fraction of the frame, 0.5 = centre, y down.
    float lightX = 0.75f;
    float lightY = 0.25f;

    GhostId picked;
    Selection selection;
    std::vector<GhostId> pins;
    std::set<std::string> lockedElements;  // element UUIDs the ghost solver leaves alone
    bool keepFocalLength = true;
    bool keepSharp = true;

    // The picture format on the sensor, mm (the mockup's 16:9 crop of full
    // frame). System Setup edits it from milestone 5.
    float formatWidthMm = 36.0f;
    float formatHeightMm = 20.25f;

    float gainStops = 0.0f;  // added on top of auto exposure
    bool dragging = false;   // a drag is in progress: render at preview quality

    bool operator==(const Session&) const = default;

    bool isPinned(const GhostId& g) const {
        return std::find(pins.begin(), pins.end(), g) != pins.end();
    }
};

}  // namespace gl::design
