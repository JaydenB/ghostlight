#include "lens_tree_panel.h"

#include "gl/design/lens_edit.h"
#include "gl/ui/colors.h"
#include "gl/ui/drag_number.h"

#include "optical_system.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gl::panels {

namespace {

constexpr int kRadius = 0;
constexpr int kGap = 1;

bool inPickedGhost(const design::Session& s, const std::string& surfaceId) {
    return !s.picked.empty() && (s.picked.surfA == surfaceId || s.picked.surfB == surfaceId);
}

}  // namespace

Job LensTreePanel::job(const JobInputs& in) const {
    if (!in.lens) return {};
    return [lens = in.lens, flare = in.flare]() -> std::any {
        LensTreeData d;
        const auto& ids = lens->system->surface_ids;
        std::vector<double> share(ids.size(), 0.0);
        if (flare && flare->lensPath == lens->path.string()) {
            for (const auto& g : flare->ghosts) {
                const int a = lens->surfaceIndex(g.idA);
                const int b = lens->surfaceIndex(g.idB);
                if (a >= 0) share[a] += g.brightness;
                if (b >= 0) share[b] += g.brightness;
            }
        }
        const double most = *std::max_element(share.begin(), share.end());
        d.ghostLight.resize(ids.size(), 0.0f);
        if (most > 0.0)
            for (size_t i = 0; i < ids.size(); ++i)
                d.ghostLight[i] = static_cast<float>(std::sqrt(share[i] / most));
        return d;
    };
}

void LensTreePanel::numberCell(PanelContext& cx, const char* id, int kind,
                               const std::string& surfaceId, double value, float speed, double min,
                               const char* format, const char* label) {
    const auto ev = ui::dragNumber(id, value, speed, min, 1e6, format);
    const design::LensEdit::Kind k =
        kind == kRadius ? design::LensEdit::Kind::Radius : design::LensEdit::Kind::Gap;
    const std::string what = std::string(label) + (kind == kRadius ? " radius" : " gap");
    if (ev.typed) {
        cx.edit("Set " + what, {{k, surfaceId, ev.value}});
        return;
    }
    if (ev.started) cx.beginGesture("Drag " + what);
    if (ev.changed) cx.updateGesture({{k, surfaceId, ev.value}});
    if (ev.ended) cx.endGesture(true);
}

void LensTreePanel::drawSurface(PanelContext& cx, int i, const std::vector<float>& ghostLight) {
    const auto lens = cx.lens();
    const Surface& s = lens->system->surfaces[i];
    const std::string& id = lens->system->surface_ids[i];
    ImGui::PushID(id.c_str());
    ImGui::TableNextRow();
    if (inPickedGhost(cx.session(), id))
        ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, colors::kGhostRowHighlight);

    char label[32];
    std::snprintf(label, sizeof(label), "Surface %d", i + 1);
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx(s.is_stop ? "Iris" : label, ImGuiTreeNodeFlags_Leaf |
                                                      ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                                      ImGuiTreeNodeFlags_SpanFullWidth);

    // Cells are named for --script: radius_<n>, gap_<n> (n counts from 1).
    auto mark = [&](const char* what) {
        char name[32];
        std::snprintf(name, sizeof(name), "%s_%d", what, i + 1);
        const ImVec2 a = ImGui::GetItemRectMin();
        const ImVec2 b = ImGui::GetItemRectMax();
        cx.markRegion(name, a.x, a.y, b.x - a.x, b.y - a.y);
    };
    ImGui::TableNextColumn();
    if (s.radius == 0.0f) {
        ImGui::TextDisabled("flat");
    } else {
        numberCell(cx, "##radius", kRadius, id, s.radius, 0.05f, -1e6, "%.3f", label);
        mark("radius");
    }
    ImGui::TableNextColumn();
    numberCell(cx, "##gap", kGap, id, s.thickness, 0.01f, 0.0, "%.3f", label);
    mark("gap");
    ImGui::TableNextColumn();
    ImGui::Text("%.2f", s.semi_aperture);
    ImGui::TableNextColumn();
    if (s.ior > 1.001f) {
        ImGui::Text("nd %.4f", s.ior);
    } else {
        ImGui::TextDisabled("air");
    }
    ImGui::TableNextColumn();
    if (i < static_cast<int>(ghostLight.size()) && ghostLight[i] > 0.0f) {
        ImGui::ProgressBar(ghostLight[i], ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 0.6f), "");
        ImGui::SetItemTooltip("How much ghost light bounces off this surface");
    }
    ImGui::TableNextColumn();
    ImGui::PopID();
}

void LensTreePanel::drawElement(PanelContext& cx, int e, const std::vector<float>& ghostLight) {
    const auto lens = cx.lens();
    const auto& el = (*lens->elements)[e];
    auto& s = cx.session();
    // The iris shows as its surface row only.
    if (!el.hasGlass && el.surfaceIds.size() == 1) {
        drawSurface(cx, el.firstSurface, ghostLight);
        return;
    }
    ImGui::PushID(el.id.c_str());
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (expandAll_ != 0) ImGui::SetNextItemOpen(expandAll_ > 0);
    const bool locked = s.lockedElements.count(el.id) > 0;
    const std::string name = "Lens " + el.name + (locked ? "  (locked)" : "");
    const bool open = ImGui::TreeNodeEx(
        name.c_str(), ImGuiTreeNodeFlags_SpanFullWidth | ImGuiTreeNodeFlags_DefaultOpen);
    for (int c = 0; c < 6; ++c) ImGui::TableNextColumn();
    bool lock = locked;
    if (ImGui::Checkbox("##lock", &lock)) {
        if (lock) {
            s.lockedElements.insert(el.id);
        } else {
            s.lockedElements.erase(el.id);
        }
    }
    ImGui::SetItemTooltip("Locked lenses stay put when you drag a ghost");
    if (open) {
        for (size_t k = 0; k < el.surfaceIds.size(); ++k)
            drawSurface(cx, el.firstSurface + static_cast<int>(k), ghostLight);
        ImGui::TreePop();
    }
    ImGui::PopID();
}

void LensTreePanel::draw(PanelContext& cx) {
    const auto lens = cx.lens();
    if (!lens) {
        ImGui::TextDisabled("No lens open");
        return;
    }
    ImGui::TextUnformatted(lens->name.c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Expand all")) expandAll_ = 1;
    ImGui::SameLine();
    if (ImGui::SmallButton("Collapse all")) expandAll_ = -1;

    static const std::vector<float> none;
    const auto* data = cx.resultAs<LensTreeData>();
    const auto& ghostLight = data ? data->ghostLight : none;

    const ImGuiTableFlags flags = ImGuiTableFlags_Resizable | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollY |
                                  ImGuiTableFlags_SizingFixedFit;
    if (!ImGui::BeginTable("lens", 7, flags)) return;
    const float em = ImGui::GetFontSize();
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Radius", ImGuiTableColumnFlags_WidthFixed, 6.5f * em);
    ImGui::TableSetupColumn("Gap after", ImGuiTableColumnFlags_WidthFixed, 6.5f * em);
    ImGui::TableSetupColumn("Clear radius", ImGuiTableColumnFlags_WidthFixed, 6.0f * em);
    ImGui::TableSetupColumn("Material", ImGuiTableColumnFlags_WidthFixed, 6.0f * em);
    ImGui::TableSetupColumn("Ghost light", ImGuiTableColumnFlags_WidthFixed, 5.0f * em);
    ImGui::TableSetupColumn("Lock", ImGuiTableColumnFlags_WidthFixed, 2.5f * em);
    ImGui::TableHeadersRow();

    // Front and rear groups are derived from the stop; they aren't in the file.
    const auto& els = *lens->elements;
    int stop = -1;
    for (int i = 0; i < static_cast<int>(els.size()); ++i)
        if (els[i].isStop) stop = i;
    auto group = [&](const char* name, int from, int to) {
        if (from >= to) return;
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        if (expandAll_ != 0) ImGui::SetNextItemOpen(expandAll_ > 0);
        const bool open = ImGui::TreeNodeEx(
            name, ImGuiTreeNodeFlags_SpanFullWidth | ImGuiTreeNodeFlags_DefaultOpen);
        if (open) {
            for (int i = from; i < to; ++i) drawElement(cx, i, ghostLight);
            ImGui::TreePop();
        }
    };
    if (stop < 0) {
        group("Lens", 0, static_cast<int>(els.size()));
    } else {
        group("Front group", 0, stop);
        drawElement(cx, stop, ghostLight);
        group("Rear group", stop + 1, static_cast<int>(els.size()));
    }

    // Sensor.
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx("Sensor", ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                    ImGuiTreeNodeFlags_SpanFullWidth);
    ImGui::TableNextColumn();
    ImGui::TableNextColumn();
    ImGui::TableNextColumn();
    ImGui::Text("%.1f x %.2f", cx.session().formatWidthMm, cx.session().formatHeightMm);

    ImGui::EndTable();
    expandAll_ = 0;
}

}  // namespace gl::panels
