#include "properties_panel.h"

#include "gl/design/lens_cost.h"
#include "gl/ui/colors.h"

#include <imgui.h>

#include <cstdio>

namespace gl::panels {

namespace {

void blurText(char* buf, size_t n, double um) {
    if (um > design::kBlurBlockedUm) {
        std::snprintf(buf, n, "blocked");
    } else {
        std::snprintf(buf, n, "%.0f um", um);
    }
}

void row(const char* label, const char* was, const char* now, bool warn, const char* tip) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(label);
    if (tip) ImGui::SetItemTooltip("%s", tip);
    ImGui::TableNextColumn();
    ImGui::TextDisabled("%s", was);
    ImGui::TableNextColumn();
    if (warn) {
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors::kWarning), "%s", now);
    } else {
        ImGui::TextUnformatted(now);
    }
}

}  // namespace

Job PropertiesPanel::job(const JobInputs& in) const {
    if (!in.lens) return {};
    // Only the lens matters here; the light and the rest of the session don't.
    return [lens = in.lens]() -> std::any { return design::costCard(*lens); };
}

void PropertiesPanel::draw(PanelContext& cx) {
    auto& s = cx.session();

    ImGui::SeparatorText("What it cost");
    const auto* c = cx.resultAs<design::CostCard>();
    if (!c || !c->now.ok) {
        ImGui::TextDisabled(cx.lens() ? "Measuring..." : "No lens open");
    } else {
        if (c->touching) {
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors::kWarning),
                               "two lenses touch");
        } else {
            ImGui::TextDisabled(c->changed ? "before, now" : "nothing changed yet");
        }
        if (ImGui::BeginTable("cost", 3, ImGuiTableFlags_SizingStretchProp)) {
            char was[32];
            char now[32];
            const bool anamorphic = std::abs(c->now.focalX / c->now.focalY - 1.0) > 0.01;
            if (anamorphic) {
                std::snprintf(was, sizeof(was), "%.1f / %.1f mm", c->was.focalX, c->was.focalY);
                std::snprintf(now, sizeof(now), "%.1f / %.1f mm", c->now.focalX, c->now.focalY);
            } else {
                std::snprintf(was, sizeof(was), "%.1f mm", c->was.focalY);
                std::snprintf(now, sizeof(now), "%.1f mm", c->now.focalY);
            }
            row("Focal length", was, now, c->focalWarning,
                anamorphic ? "Horizontal / vertical effective focal length"
                           : "Effective focal length");
            blurText(was, sizeof(was), c->was.blurCentreUm);
            blurText(now, sizeof(now), c->now.blurCentreUm);
            row("Blur, centre", was, now, c->blurCentreWarning,
                "RMS spot size in the middle of the picture, at best focus");
            blurText(was, sizeof(was), c->was.blurSideUm);
            blurText(now, sizeof(now), c->now.blurSideUm);
            row("Blur, off to the side", was, now, c->blurSideWarning,
                "RMS spot size 10 degrees to the side, on the sensor");
            std::snprintf(was, sizeof(was), "%.1f mm", c->was.lengthMm);
            std::snprintf(now, sizeof(now), "%.1f mm", c->now.lengthMm);
            row("Lens length", was, now, false, "Front glass to the sensor");
            ImGui::EndTable();
        }
    }

    ImGui::SeparatorText("When dragging a ghost");
    ImGui::Checkbox("Keep focal length", &s.keepFocalLength);
    ImGui::SetItemTooltip("The glass may move, but the effective focal length stays put");
    ImGui::Checkbox("Keep it sharp", &s.keepSharp);
    ImGui::SetItemTooltip("Hold the blur in the centre and at the side near where it was");
}

}  // namespace gl::panels
