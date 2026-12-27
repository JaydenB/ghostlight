#pragma once

#include "gl/ui/panel_registry.h"

namespace gl {

// Adds every built-in panel. A new panel is a new folder plus one line here.
void registerPanels(PanelRegistry& registry);

}  // namespace gl
