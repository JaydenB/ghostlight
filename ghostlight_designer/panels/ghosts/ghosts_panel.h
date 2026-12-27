#pragma once

#include "gl/ui/panel.h"

namespace gl::panels {

// Ghosts: the visible ghosts, brightest first (the renderer's ghost survey),
// each with Solo and Off. Solo shows only the solo ghosts; Off hides one.
// Clicking a name picks the ghost in the viewer.
class GhostsPanel final : public Panel {
public:
    const char* title() const override { return "Ghosts"; }
    void draw(PanelContext& cx) override;

private:
    bool showDimGhosts_ = false;
};

}  // namespace gl::panels
