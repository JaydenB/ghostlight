#pragma once

#include <imgui.h>

// The only fixed colours in the app: ones that carry meaning, such as ghost
// tints, the light, the iris and selected glass. Everything else uses ImGui's
// default style until the styling milestone (M9).
namespace gl::colors {

inline constexpr ImU32 kLight = IM_COL32(255, 160, 40, 255);        // the light handle
inline constexpr ImU32 kViewerBackground = IM_COL32(0, 0, 0, 255);  // behind the picture
inline constexpr ImU32 kFormatEdge = IM_COL32(110, 110, 110, 255);  // picture edge
inline constexpr ImU32 kGhostRing = IM_COL32(80, 220, 255, 255);    // picked ghost
inline constexpr ImU32 kGhostHover = IM_COL32(80, 220, 255, 110);   // ghost under the mouse
inline constexpr ImU32 kWarning = IM_COL32(240, 90, 80, 255);       // a cost past its limit
inline constexpr ImU32 kWavelengthF = IM_COL32(90, 140, 255, 255);  // 486 nm, blue
inline constexpr ImU32 kWavelengthD = IM_COL32(230, 220, 70, 255);  // 588 nm, yellow
inline constexpr ImU32 kWavelengthC = IM_COL32(255, 90, 80, 255);   // 656 nm, red
inline constexpr ImU32 kGhostRowHighlight =
    IM_COL32(80, 220, 255, 40);  // surfaces of the picked ghost

}  // namespace gl::colors
