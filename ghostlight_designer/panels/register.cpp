#include "register.h"

#include "lens_tree/lens_tree_panel.h"
#include "properties/properties_panel.h"
#include "source_flare/source_flare_panel.h"
#include "spot_diagram/spot_diagram_panel.h"

#include <memory>

namespace gl {

void registerPanels(PanelRegistry& registry) {
    registry.add("source_flare", [] { return std::make_unique<panels::SourceFlarePanel>(); });
    registry.add(
        "lens_tree", [] { return std::make_unique<panels::LensTreePanel>(); },
        PanelRegistry::Area::Bottom);
    registry.add(
        "spot_diagram", [] { return std::make_unique<panels::SpotDiagramPanel>(); },
        PanelRegistry::Area::Middle);
    registry.add(
        "properties", [] { return std::make_unique<panels::PropertiesPanel>(); },
        PanelRegistry::Area::Right);
}

}  // namespace gl
