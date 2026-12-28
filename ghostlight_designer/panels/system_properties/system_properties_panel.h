#pragma once

#include "gl/ui/panel.h"

#include <cstdint>
#include <string>

namespace ghostlight::settings {
struct Param;
struct Row;
struct Tab;
}  // namespace ghostlight::settings

namespace gl::panels {

// System Properties: the settings every panel shares (design/system_settings.h),
// laid out like the Nuke node's property panel (branch nuke-plugin): its
// tabs, sections, lowercase labels with units, and on / solo / gain rows.
// The layout, labels, tips and ranges are ghostlight_settings/parameters.jsonc,
// drawn top to bottom; knobs the Nuke build has and this engine doesn't are
// its placeholders, shown greyed out. Lens overrides are marked as
// overriding the lens file, apart from the render settings. Everything here
// is held in memory only.
class SystemPropertiesPanel final : public Panel {
public:
    const char* title() const override { return "System Properties"; }
    void draw(PanelContext& cx) override;

private:
    // A tab from parameters.jsonc, and its rows.
    void drawTab(PanelContext& cx, const ghostlight::settings::Tab& t);
    void drawRow(PanelContext& cx, const ghostlight::settings::Row& row, bool flareTypes);
    void settingRow(PanelContext& cx, const ghostlight::settings::Param& p);
    bool overrideSettingRow(PanelContext& cx, const ghostlight::settings::Param& p);
    void inlineRow(PanelContext& cx, const ghostlight::settings::Row& row);
    // The rows drawn by hand: the lens, the light's position, the film back,
    // the front texture, the render device.
    void widgetRow(PanelContext& cx, const ghostlight::settings::Row& row);
    std::string lensValueText(PanelContext& cx, const std::string& what) const;

    // Tabs drawn by hand.
    void pairsTab(PanelContext& cx);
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
