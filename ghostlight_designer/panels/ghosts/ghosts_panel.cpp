#include "ghosts_panel.h"

#include "gl/design/ghost_geometry.h"
#include "gl/ui/commands.h"
#include "gl/ui/services.h"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace gl::panels {

namespace {
constexpr size_t kShown = 8;  // the brightest; the rest behind "N dimmer ghosts"
}  // namespace

void GhostsPanel::draw(PanelContext& cx) {
    auto& s = cx.session();
    const auto ctx = cx.services().flareContext();
    const LensPtr lens = cx.lens();
    if (!lens || !ctx || ctx->lensPath != lens->path.string() || ctx->ghosts.empty()) {
        ImGui::TextDisabled(lens ? "Waiting for the first settled frame..." : "No lens open");
        return;
    }
    ImGui::TextDisabled("Brightest first, for the light where it is now");
    if (!ImGui::BeginTable("ghosts", 4, ImGuiTableFlags_SizingStretchProp)) return;
    ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 4.0f);
    ImGui::TableSetupColumn("light", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("solo", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("off", ImGuiTableColumnFlags_WidthFixed);
    const size_t n = showDimGhosts_ ? ctx->ghosts.size() : std::min(kShown, ctx->ghosts.size());
    for (size_t k = 0; k < n; ++k) {
        const auto& g = ctx->ghosts[k];
        const int a = lens->surfaceIndex(g.idA), b = lens->surfaceIndex(g.idB);
        if (a < 0 || b < 0) continue;  // a surface was removed since the survey
        const design::GhostId id{g.idA, g.idB};
        const nlohmann::json args{{"a", g.idA}, {"b", g.idB}};
        ImGui::PushID(static_cast<int>(k));
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        const bool picked = s.picked == id;
        if (ImGui::Selectable(design::ghostLabel(a, b).c_str(), picked))
            s.picked = picked ? design::GhostId{} : id;
        ImGui::TableNextColumn();
        const bool off = s.isOff(id), solo = s.isSolo(id);
        const bool hidden = off || (!s.soloGhosts.empty() && !solo);
        ImGui::BeginDisabled(hidden);
        ImGui::ProgressBar(g.brightness, ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 0.6f), "");
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("%.0f%% of the brightest ghost%s", g.brightness * 100.0f,
                              hidden ? " (hidden)" : "");
        const auto toggle = [&](const char* text, bool on, const char* cmd, const char* region) {
            if (on)
                ImGui::PushStyleColor(ImGuiCol_Button,
                                      ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
            if (ImGui::SmallButton(text)) cx.commands().run(cmd, args);
            if (on) ImGui::PopStyleColor();
            const std::string r = std::string(region) + std::to_string(k);
            cx.markRegion(r.c_str(), ImGui::GetItemRectMin().x, ImGui::GetItemRectMin().y,
                          ImGui::GetItemRectSize().x, ImGui::GetItemRectSize().y);
        };
        ImGui::TableNextColumn();
        toggle("Solo", solo, "ghost.solo", "solo_");
        ImGui::TableNextColumn();
        toggle("Off", off, "ghost.off", "off_");
        ImGui::PopID();
    }
    ImGui::EndTable();
    if (ctx->ghosts.size() > kShown) {
        const std::string more =
            showDimGhosts_ ? std::string("Hide dim ghosts")
                           : std::to_string(ctx->ghosts.size() - kShown) + " dimmer ghosts";
        if (ImGui::SmallButton(more.c_str())) showDimGhosts_ = !showDimGhosts_;
    }
}

}  // namespace gl::panels
