#pragma once

#include "gl/ui/panel.h"

#include <optional>
#include <string>

namespace gl::panels {

// Properties: what is selected in the Optical Design Editor (a surface, a
// lens, its glass or the iris), then the "What it cost" card and the solver's
// keep switches.
class PropertiesPanel final : public Panel {
public:
    const char* title() const override { return "Properties"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;

private:
    void selectionCard(PanelContext& cx);
    void surfaceCard(PanelContext& cx, int surface);
    void apertureRows(PanelContext& cx, int surface);
    void elementCard(PanelContext& cx, int element);
    void glassRows(PanelContext& cx, int element, int index);
    void lensCard(PanelContext& cx);
    void popups(PanelContext& cx);

    struct GlassTarget {
        std::string element;
        int index = 0;
        std::string current;
    };
    std::optional<GlassTarget> openGlass_, glass_;
    std::optional<std::string> openCoating_, coating_;  // surface id
    double coatingClear_ = 10.0;
    char nameText_[128] = {};
    std::string nameFor_;  // whose name nameText_ holds
};

}  // namespace gl::panels
