#include "register.h"

#include "ghosts/ghosts_panel.h"
#include "optical_design_editor/optical_design_editor_panel.h"
#include "properties/properties_panel.h"
#include "source_flare/source_flare_panel.h"
#include "spot_diagram/spot_diagram_panel.h"
#include "system_properties/system_properties_panel.h"
#include "viewport/viewport_panel.h"

#include <memory>

namespace gl {

void registerPanels(PanelRegistry& registry) {
    registry.add("source_flare", [] { return std::make_unique<panels::SourceFlarePanel>(); });
    registry.add(
        "optical_design_editor",
        [] { return std::make_unique<panels::OpticalDesignEditorPanel>(); },
        PanelRegistry::Area::Bottom);
    registry.add(
        "spot_diagram", [] { return std::make_unique<panels::SpotDiagramPanel>(); },
        PanelRegistry::Area::Middle);
    registry.add(
        "section", [] { return std::make_unique<panels::ViewportPanel>(); },
        PanelRegistry::Area::Middle);
    registry.add(
        "properties", [] { return std::make_unique<panels::PropertiesPanel>(); },
        PanelRegistry::Area::Right);
    registry.add(
        "ghosts", [] { return std::make_unique<panels::GhostsPanel>(); },
        PanelRegistry::Area::RightLower);
    registry.add(
        "system_properties", [] { return std::make_unique<panels::SystemPropertiesPanel>(); },
        PanelRegistry::Area::Right);
}

}  // namespace gl
