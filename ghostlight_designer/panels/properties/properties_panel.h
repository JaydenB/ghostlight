#pragma once

#include "gl/ui/panel.h"

namespace gl::panels {

// Milestone 1 slice of Properties: the "What it cost" card and the solver's
// keep switches.
class PropertiesPanel final : public Panel {
public:
    const char* title() const override { return "Properties"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;
};

}  // namespace gl::panels
