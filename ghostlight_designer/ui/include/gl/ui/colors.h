#pragma once

#include <imgui.h>

// The only fixed colours in the app: ones that carry meaning, such as ghost
// tints, the light, the iris and selected glass. Everything else uses ImGui's
// default style until the styling milestone (M9).
namespace gl::colors {

inline constexpr ImU32 kLight = IM_COL32(255, 160, 40, 255);          // the light handle
inline constexpr ImU32 kViewerBackground = IM_COL32(0, 0, 0, 255);    // behind the picture
inline constexpr ImU32 kFormatEdge = IM_COL32(110, 110, 110, 255);    // picture edge
inline constexpr ImU32 kGhostRing = IM_COL32(80, 220, 255, 255);      // picked ghost
inline constexpr ImU32 kGhostHover = IM_COL32(80, 220, 255, 110);     // ghost under the mouse
inline constexpr ImU32 kSourceOutline = IM_COL32(255, 170, 60, 200);  // an extended light's shape
inline constexpr ImU32 kWarning = IM_COL32(240, 90, 80, 255);         // a cost past its limit
inline constexpr ImU32 kWavelengthF = IM_COL32(90, 140, 255, 255);    // 486 nm, blue
inline constexpr ImU32 kWavelengthD = IM_COL32(230, 220, 70, 255);    // 588 nm, yellow
inline constexpr ImU32 kWavelengthC = IM_COL32(255, 90, 80, 255);     // 656 nm, red
inline constexpr ImU32 kGhostRowHighlight =
    IM_COL32(80, 220, 255, 40);  // surfaces of the picked ghost

// The viewport (simple versions of the old viewport's rules).
inline constexpr ImU32 kLensSelected = IM_COL32(255, 140, 26, 255);  // selected lens or face
inline constexpr ImU32 kLensHovered = IM_COL32(242, 230, 89, 255);   // under the mouse
inline constexpr ImU32 kLensOutline = IM_COL32(200, 205, 215, 255);  // a face's edge in section
inline constexpr ImU32 kIris = IM_COL32(150, 150, 150, 255);         // iris blades
inline constexpr ImU32 kSensor = IM_COL32(230, 210, 80, 255);        // the sensor plane
inline constexpr ImU32 kSoloAccent = IM_COL32(255, 140, 26, 255);    // lenses with solo ghosts

// A wavelength's colour for rays and spots: the F, d and C colours above at
// their lines, blended between them and on towards violet and deep red.
inline ImU32 wavelengthColour(float nm) {
    struct Stop {
        float nm;
        ImU32 col;
    };
    static constexpr Stop kStops[] = {{400.0f, IM_COL32(160, 90, 255, 255)},
                                      {486.13f, kWavelengthF},
                                      {530.0f, IM_COL32(90, 220, 120, 255)},
                                      {587.56f, kWavelengthD},
                                      {656.27f, kWavelengthC},
                                      {750.0f, IM_COL32(170, 40, 40, 255)}};
    if (nm <= kStops[0].nm) return kStops[0].col;
    for (int i = 1; i < 6; ++i) {
        if (nm > kStops[i].nm) continue;
        const float t = (nm - kStops[i - 1].nm) / (kStops[i].nm - kStops[i - 1].nm);
        const ImVec4 a = ImGui::ColorConvertU32ToFloat4(kStops[i - 1].col);
        const ImVec4 b = ImGui::ColorConvertU32ToFloat4(kStops[i].col);
        return ImGui::ColorConvertFloat4ToU32(
            ImVec4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, 1.0f));
    }
    return kStops[5].col;
}

// Glass tint from its index, blue for crown to warm for dense flint, as the
// old viewport did (smoothstep over n = 1.45 to 1.85).
inline ImU32 glassTint(double ior, float alpha) {
    double t = (ior - 1.45) / 0.40;
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    t = t * t * (3.0 - 2.0 * t);
    const float r = static_cast<float>(0.40 + (0.80 - 0.40) * t);
    const float g = static_cast<float>(0.575 + (0.75 - 0.575) * t);
    const float b = static_cast<float>(0.875 + (0.80 - 0.875) * t);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, alpha));
}

// `a` moved towards `b` by `t` (0..1), keeping `a`'s alpha.
inline ImU32 blend(ImU32 a, ImU32 b, float t) {
    const ImVec4 x = ImGui::ColorConvertU32ToFloat4(a), y = ImGui::ColorConvertU32ToFloat4(b);
    return ImGui::ColorConvertFloat4ToU32(
        ImVec4(x.x + (y.x - x.x) * t, x.y + (y.y - x.y) * t, x.z + (y.z - x.z) * t, x.w));
}

// The same colour with another alpha.
inline ImU32 withAlpha(ImU32 c, float alpha) {
    ImVec4 v = ImGui::ColorConvertU32ToFloat4(c);
    v.w = alpha;
    return ImGui::ColorConvertFloat4ToU32(v);
}

}  // namespace gl::colors
