#pragma once

#include "gl/design/system_settings.h"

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

// Which flare passes beside the ghosts are on (System Properties' flare
// types). A pass that is off is never rendered.
struct FlarePasses {
    bool starburst = false;
    bool veil = false;
    bool gate = false;
    bool operator==(const FlarePasses&) const = default;
};

// Which layer of the flare picture the viewer shows.
enum class FlareLayer { All, Ghosts, Starburst, Veil, Gate };

// Viewer and viewport state that only changes what is drawn. Like Selection,
// it never reruns panel jobs or the render.
struct ViewState {
    FlareLayer layer = FlareLayer::All;
    std::string systemTab;  // System Properties' tab to bring to the front (system.tab)
    bool operator==(const ViewState&) const { return true; }
};

// Shared state that isn't part of the lens. UI thread only; jobs copy what
// they need. Nothing here is saved.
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

    // System Properties: lens overrides, sensor, wavelengths and fields, and
    // the render settings (the light's shape and level, flare types, tuning,
    // quality). Every panel reads these.
    SystemSettings system;

    // Ghosts shown, by surface UUID pairs: any Solo shows only those; Off
    // hides one. Both empty = every ghost.
    std::vector<GhostId> soloGhosts;
    std::vector<GhostId> offGhosts;

    ViewState view;

    float gainStops = 0.0f;  // added on top of auto exposure
    bool dragging = false;   // a drag is in progress: render at preview quality

    bool operator==(const Session&) const = default;

    float formatWidthMm() const { return system.sensor.widthMm; }
    float formatHeightMm() const { return system.sensor.heightMm; }
    // The passes System Properties has on.
    FlarePasses passes() const {
        const auto& r = system.render;
        return {r.starburst.on, r.veil.on, r.edge.on};
    }

    bool isPinned(const GhostId& g) const {
        return std::find(pins.begin(), pins.end(), g) != pins.end();
    }
    bool isSolo(const GhostId& g) const {
        return std::find(soloGhosts.begin(), soloGhosts.end(), g) != soloGhosts.end();
    }
    bool isOff(const GhostId& g) const {
        return std::find(offGhosts.begin(), offGhosts.end(), g) != offGhosts.end();
    }
};

}  // namespace gl::design
