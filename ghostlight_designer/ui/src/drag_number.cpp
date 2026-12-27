#include "gl/ui/drag_number.h"

#include "gl/design/math_expr.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>

namespace gl::ui {

namespace {
// Only one field is typed into at a time.
ImGuiID g_typing = 0;
bool g_focusPending = false;
char g_text[96] = {};
}  // namespace

DragNumberEvent dragNumber(const char* id, double value, float speed, double min, double max,
                           const char* format, float width) {
    DragNumberEvent ev;
    ev.value = value;
    const ImGuiID gid = ImGui::GetID(id);
    ImGui::SetNextItemWidth(width);

    if (g_typing == gid) {
        if (g_focusPending) {
            ImGui::SetKeyboardFocusHere();
            g_focusPending = false;
        }
        // Its own ID: the drag field's is still active from the click.
        ImGui::PushID(id);
        const bool enter = ImGui::InputText(
            "##typing", g_text, sizeof(g_text),
            ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
        if (enter) {
            if (const auto v = design::evalMath(g_text)) {
                ev.value = std::clamp(*v, min, max);
                ev.changed = ev.value != value;
                ev.typed = ev.changed;
            }
            g_typing = 0;
        } else if (ImGui::IsItemDeactivated() || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            g_typing = 0;  // clicked away or Esc: keep the old value
        }
        ImGui::PopID();
        return ev;
    }

    double v = value;
    const bool changed = ImGui::DragScalar(id, ImGuiDataType_Double, &v, speed, &min, &max, format,
                                           ImGuiSliderFlags_NoInput | ImGuiSliderFlags_AlwaysClamp);
    ev.started = ImGui::IsItemActivated();
    const bool hovered = ImGui::IsItemHovered();
    const ImGuiIO& io = ImGui::GetIO();
    if (hovered && ((io.KeyCtrl && ImGui::IsMouseClicked(0)) || ImGui::IsMouseDoubleClicked(0))) {
        // Switch to typing. The drag this click began ends here, unchanged.
        g_typing = gid;
        g_focusPending = true;
        std::snprintf(g_text, sizeof(g_text), "%.6g", value);
        ev.ended = true;
        ev.changed = false;
        return ev;
    }
    ev.changed = changed && v != value;
    ev.value = v;
    ev.ended = ImGui::IsItemDeactivated();
    return ev;
}

}  // namespace gl::ui
