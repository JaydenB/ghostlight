#pragma once

// Popups shared by the Optical Design Editor and Properties: the glass picker
// and the coating editor, with the old Designer's choices and rules.
// Open one with ImGui::OpenPopup(id), then call it every frame with the same
// id in the same ID scope. Only one is open at a time.

#include "gl/design/catalogues.h"
#include "gl/design/lens_json.h"
#include "gl/design/lens_structure.h"

#include <optional>
#include <string>

namespace gl::ui {

// Search the catalogue by vendor and text. Returns the chosen glass's key
// on the frame it is clicked.
std::optional<std::string> glassPicker(const char* id, const design::MaterialCatalogue& catalogue,
                                       const std::string& currentKey);

// The Designer combo of a material row: each vendor, plus Custom. Picking a
// vendor takes its first glass; picking Custom makes a lens-only glass with
// the current nd and Vd (crown glass if none), as the old Designer did.
// Returns the edit to apply.
std::optional<design::StructuralEdit> glassDesignerCombo(const char* id,
                                                         const design::GlassInfo& glass,
                                                         const design::MaterialCatalogue& catalogue,
                                                         const std::string& element, int index);
// The edit that sets a Custom glass's nd and Vd.
design::StructuralEdit customGlassEdit(const std::string& element, int index,
                                       const std::string& key, double nd, double vd);

// The coating of one surface: presets, the model, and that model's values
// (tables with CSV import, layer stacks, tint, attenuator). Returns the new
// coating modifier when OK is pressed; the caller makes it one undo step.
std::optional<design::Json> coatingEditor(const char* id, const design::Json& current,
                                          const design::CoatingCatalogue& presets,
                                          double clearRadius);

}  // namespace gl::ui
