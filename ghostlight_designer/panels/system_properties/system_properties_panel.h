#pragma once

#include "gl/ui/panel.h"

#include <cstdint>
#include <string>

namespace gl::panels {

// System Properties: the settings every panel shares (design/system_settings.h),
// laid out like the Nuke node's property panel (branch nuke-plugin): its
// tabs, sections, lowercase labels with units, and on / solo / gain rows.
// Knobs the Nuke build has and this engine doesn't are shown greyed out.
// Lens overrides are marked as overriding the lens file, apart from the
// render settings. Everything here is held in memory only.
class SystemPropertiesPanel final : public Panel {
public:
    const char* title() const override { return "System Properties"; }
    void draw(PanelContext& cx) override;

private:
    void ghostLightTab(PanelContext& cx);
    void apertureTab(PanelContext& cx);
    void sourceScatterTab(PanelContext& cx);
    void edgeFlareTab(PanelContext& cx);
    void barrelTab(PanelContext& cx);
    void matteBoxTab(PanelContext& cx);
    void pairsTab(PanelContext& cx);
    void qualityTab(PanelContext& cx);
    void analysisTab(PanelContext& cx);

    void lensInfo(PanelContext& cx);

    // The lens's own numbers, worked out once per revision.
    std::uint64_t infoRevision_ = 0;
    double ownFNumber_ = 0.0;
    double fNumber_ = 0.0;
    double focal_ = 0.0;
    std::string appliedTab_;  // the tab last selected from session.view.systemTab
};

}  // namespace gl::panels
