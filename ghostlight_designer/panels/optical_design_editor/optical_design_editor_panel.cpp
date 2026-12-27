#include "optical_design_editor_panel.h"

#include "gl/design/catalogues.h"
#include "gl/design/coating_model.h"
#include "gl/design/lens_edit.h"
#include "gl/design/lens_structure.h"
#include "gl/ui/colors.h"
#include "gl/ui/commands.h"
#include "gl/ui/drag_number.h"
#include "gl/ui/pickers.h"
#include "gl/ui/services.h"

#include "optical_system.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>

namespace gl::panels {

namespace {

using design::LensEdit;

constexpr const char* kGlassPopup = "Choose glass##ode";
constexpr const char* kCoatingPopup = "Coating##ode";
constexpr int kColumns = 8;

bool inPickedGhost(const design::Session& s, const std::string& surfaceId) {
    return !s.picked.empty() && (s.picked.surfA == surfaceId || s.picked.surfB == surfaceId);
}

const design::Json& elementJson(const LensPtr& lens, int e) {
    return (*lens->json)["optical_system"][e];
}

std::string glassKey(const design::Json& el, int index) {
    const auto& mats = el["materials"];
    if (index < 0 || index >= static_cast<int>(mats.size())) return {};
    return mats[index].value("glass", std::string());
}

// Cells are named for --script: "radius_<n>", "gap_<n>", "clear_<n>" (n counts from 1).
void markCell(PanelContext& cx, const char* what, int n) {
    char name[32];
    std::snprintf(name, sizeof name, "%s_%d", what, n);
    const ImVec2 a = ImGui::GetItemRectMin();
    const ImVec2 b = ImGui::GetItemRectMax();
    cx.markRegion(name, a.x, a.y, b.x - a.x, b.y - a.y);
}

bool isIris(const design::ElementInfo& el) {
    return !el.hasGlass && el.surfaceIds.size() == 1;
}

}  // namespace

Job OpticalDesignEditorPanel::job(const JobInputs& in) const {
    if (!in.lens || !jobGate_.changed({in.lens->revision, in.flare})) return {};
    return [lens = in.lens, flare = in.flare]() -> std::any {
        DesignEditorData d;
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
        const double most = share.empty() ? 0.0 : *std::max_element(share.begin(), share.end());
        d.ghostLight.resize(ids.size(), 0.0f);
        if (most > 0.0)
            for (size_t i = 0; i < ids.size(); ++i)
                d.ghostLight[i] = static_cast<float>(std::sqrt(share[i] / most));
        return d;
    };
}

void OpticalDesignEditorPanel::numberCell(PanelContext& cx, const char* id, int kind,
                                          const std::string& surfaceId, double value, float speed,
                                          double min, const char* format, const std::string& what) {
    const auto ev = ui::dragNumber(id, value, speed, min, 1e6, format);
    const auto k = static_cast<LensEdit::Kind>(kind);
    if (ev.typed) {
        cx.edit("Set " + what, design::LensDelta{{k, surfaceId, ev.value}});
        return;
    }
    if (ev.started) cx.beginGesture("Drag " + what);
    if (ev.changed) cx.updateGesture({{k, surfaceId, ev.value}});
    if (ev.ended) cx.endGesture(true);
}

void OpticalDesignEditorPanel::toolbar(PanelContext& cx) {
    auto& cmds = cx.commands();
    auto button = [&](const char* label, const char* command, const char* tip) {
        const Command* c = cmds.find(command);
        const bool enabled = c && (!c->enabled || c->enabled());
        ImGui::BeginDisabled(!enabled);
        if (ImGui::SmallButton(label)) cmds.run(command);
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("%s", tip);
        ImGui::SameLine();
    };
    button("Add lens", "lens.addElement",
           "Add a lens after the selected one (Front if nothing is selected)");
    button("Add iris", "lens.addIris", "Add an iris after the selected lens");
    button("Add surface", "lens.addSurface", "Add a surface after the selected one");
    button("Duplicate", "lens.duplicate", "Copy the selected lens");
    button("Up", "lens.moveUp", "Move the selected lens towards the light");
    button("Down", "lens.moveDown", "Move the selected lens towards the sensor");
    button("Delete", "lens.delete", "Delete the selected lens or surface (Delete key)");
    ImGui::SameLine(0, ImGui::GetFontSize());
    if (ImGui::SmallButton("Expand all")) expandAll_ = 1;
    ImGui::SameLine();
    if (ImGui::SmallButton("Collapse all")) expandAll_ = -1;
}

void OpticalDesignEditorPanel::elementMenu(PanelContext& cx, int e) {
    const auto lens = cx.lens();
    const auto& el = (*lens->elements)[e];
    auto& cmds = cx.commands();
    auto& sel = cx.session().selection;
    if (!ImGui::BeginPopupContextItem("element menu")) return;
    sel = {el.id, isIris(el) ? el.surfaceIds.front() : std::string(), -1};
    if (ImGui::MenuItem("Add lens after")) cmds.run("lens.addElement");
    if (ImGui::MenuItem("Add lens before")) cmds.run("lens.addElement", {{"before", true}});
    if (ImGui::MenuItem("Add iris after")) cmds.run("lens.addIris");
    if (ImGui::MenuItem("Duplicate")) cmds.run("lens.duplicate");
    ImGui::Separator();
    if (ImGui::MenuItem("Move towards the light", nullptr, false, e > 0)) cmds.run("lens.moveUp");
    if (ImGui::MenuItem("Move towards the sensor", nullptr, false,
                        e + 1 < static_cast<int>(lens->elements->size())))
        cmds.run("lens.moveDown");
    if (ImGui::MenuItem("Rename")) {
        renaming_ = el.id;
        std::snprintf(renameText_, sizeof renameText_, "%s", el.name.c_str());
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Delete", "Delete", false, lens->elements->size() > 1))
        cx.edit("Delete " + (isIris(el) ? std::string("iris") : "lens " + el.name),
                design::DeleteElement{el.id});
    ImGui::EndPopup();
}

void OpticalDesignEditorPanel::surfaceMenu(PanelContext& cx, int i) {
    const auto lens = cx.lens();
    const std::string& id = lens->system->surface_ids[i];
    const Surface& s = lens->authoredSystem().surfaces[i];
    const int e = lens->elementOfSurface(i);
    if (e < 0) return;
    const auto& el = (*lens->elements)[e];
    auto& sel = cx.session().selection;
    if (!ImGui::BeginPopupContextItem("surface menu")) return;
    sel = {el.id, id, -1};
    char label[48];
    std::snprintf(label, sizeof label, "surface %d", i + 1);
    if (ImGui::MenuItem("Add surface after")) cx.commands().run("lens.addSurface");
    if (ImGui::MenuItem("Delete surface", nullptr, false, el.surfaceIds.size() > 1))
        cx.edit(std::string("Delete ") + label, design::DeleteSurface{id});
    ImGui::Separator();
    if (ImGui::MenuItem("Make this the iris (aperture stop)", nullptr, s.is_stop, !s.is_stop))
        cx.edit("Set aperture stop", design::SetStop{id});
    if (ImGui::MenuItem("Turn off", nullptr, !s.is_active))
        cx.edit(std::string(s.is_active ? "Turn off " : "Turn on ") + label,
                design::SetActive{id, !s.is_active});
    ImGui::SetItemTooltip("An off surface lets rays straight through and makes no ghosts");
    if (ImGui::BeginMenu("Coating preset")) {
        for (const auto& p : cx.services().coatings().all()) {
            if (ImGui::MenuItem(p.displayName.c_str()))
                cx.edit("Apply coating " + p.displayName, design::SetCoating{id, p.payload});
            if (!p.description.empty()) ImGui::SetItemTooltip("%s", p.description.c_str());
        }
        ImGui::EndMenu();
    }
    ImGui::EndPopup();
}

void OpticalDesignEditorPanel::drawSurface(PanelContext& cx, int i, bool asIris) {
    const auto lens = cx.lens();
    const Surface& s = lens->authoredSystem().surfaces[i];
    const std::string& id = lens->system->surface_ids[i];
    const int e = lens->elementOfSurface(i);
    const auto& el = (*lens->elements)[e];
    auto& session = cx.session();
    const auto& elJson = elementJson(lens, e);
    const int k = i - el.firstSurface;
    const design::Json& surfJson = elJson["surfaces"][k];

    ImGui::PushID(id.c_str());
    ImGui::TableNextRow();
    if (inPickedGhost(session, id))
        ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, colors::kGhostRowHighlight);

    char label[48];
    std::snprintf(label, sizeof label, "Surface %d", i + 1);
    const std::string name = asIris ? "Iris" : s.is_stop ? std::string(label) + " (iris)" : label;
    ImGui::TableNextColumn();
    const bool selected = session.selection.surface == id;
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
                               ImGuiTreeNodeFlags_SpanFullWidth;
    if (selected) flags |= ImGuiTreeNodeFlags_Selected;
    if (!s.is_active)
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TreeNodeEx(name.c_str(), flags);
    if (!s.is_active) ImGui::PopStyleColor();
    if (ImGui::IsItemClicked()) session.selection = {el.id, id, -1};
    if (asIris)
        elementMenu(cx, e);
    else
        surfaceMenu(cx, i);
    if (!s.is_active) ImGui::SetItemTooltip("Turned off: rays pass straight through");

    const std::string what =
        asIris ? std::string("iris") : std::string("surface ") + std::to_string(i + 1);
    ImGui::TableNextColumn();
    numberCell(cx, "##radius", static_cast<int>(LensEdit::Kind::Radius), id, s.radius, 0.05f, -1e6,
               s.radius == 0.0f ? "flat" : "%.3f", what + " radius");
    ImGui::SetItemTooltip("Radius of curvature, mm (0 = flat). Drag, or double-click to type");
    markCell(cx, "radius", i + 1);

    ImGui::TableNextColumn();
    const double gap = design::gapAfter(*lens->system, *lens->layout, id);
    numberCell(cx, "##gap", static_cast<int>(LensEdit::Kind::Gap), id, gap, 0.01f, 0.0, "%.3f",
               what + " gap");
    markCell(cx, "gap", i + 1);

    ImGui::TableNextColumn();
    numberCell(cx, "##clear", static_cast<int>(LensEdit::Kind::ClearRadius), id, s.semi_aperture,
               0.01f, 0.01, "%.2f", what + " clear radius");
    markCell(cx, "clear", i + 1);
    // System Properties' lens overrides change this surface for every panel;
    // the cell keeps the lens file's own value.
    if (lens->authored) {
        const Surface& used = lens->system->surfaces[i];
        if (used.semi_aperture != s.semi_aperture || used.aperture_shape != s.aperture_shape ||
            used.aperture_blades != s.aperture_blades ||
            used.aperture_rotation_rad != s.aperture_rotation_rad ||
            used.aperture_curvature != s.aperture_curvature) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(1.0f, 0.67f, 0.24f, 1.0f), "override");
            ImGui::SetItemTooltip(
                "System Properties overrides this surface (clear radius %.2f mm in use). The "
                "lens file keeps the value shown.",
                used.semi_aperture);
        }
    }

    // The glass after this surface.
    ImGui::TableNextColumn();
    if (k < static_cast<int>(elJson["materials"].size())) {
        const auto g =
            design::describeGlass(*lens->json, cx.services().materials(), glassKey(elJson, k));
        if (g.air) {
            ImGui::TextDisabled("air");
        } else {
            ImGui::TextUnformatted(g.name.c_str());
            if (g.nd)
                ImGui::SetItemTooltip("%s: nd %.4f, Vd %.2f", g.key.c_str(), *g.nd,
                                      g.vd.value_or(0.0));
        }
    } else {
        ImGui::TextDisabled("air");
    }

    ImGui::TableNextColumn();
    const design::Json coating = design::modifierOf(surfJson, "coating");
    const std::string text = design::coatingCellText(coating);
    if (ImGui::Selectable(text.c_str())) {
        session.selection = {el.id, id, -1};
        openCoating_ = CoatingTarget{id, s.semi_aperture};
    }
    ImGui::SetItemTooltip("Click to change this surface's coating");
    markCell(cx, "coating", i + 1);

    ImGui::TableNextColumn();
    if (i < static_cast<int>(ghostLight_.size()) && ghostLight_[i] > 0.0f) {
        ImGui::ProgressBar(ghostLight_[i], ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 0.6f), "");
        ImGui::SetItemTooltip("How much ghost light bounces off this surface");
    }
    ImGui::TableNextColumn();
    if (asIris) {
        bool lock = session.lockedElements.count(el.id) > 0;
        if (ImGui::Checkbox("##lock", &lock)) {
            if (lock)
                session.lockedElements.insert(el.id);
            else
                session.lockedElements.erase(el.id);
        }
        ImGui::SetItemTooltip("Locked parts stay put when you drag a ghost");
    }
    ImGui::PopID();
}

void OpticalDesignEditorPanel::drawMaterial(PanelContext& cx, int e, int index) {
    const auto lens = cx.lens();
    const auto& el = (*lens->elements)[e];
    const auto& elJson = elementJson(lens, e);
    const auto& cat = cx.services().materials();
    auto& session = cx.session();
    const std::string key = glassKey(elJson, index);
    const auto g = design::describeGlass(*lens->json, cat, key);

    ImGui::PushID(index);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const bool selected = session.selection.element == el.id && session.selection.material == index;
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
                               ImGuiTreeNodeFlags_SpanFullWidth;
    if (selected) flags |= ImGuiTreeNodeFlags_Selected;
    ImGui::TreeNodeEx("Material", flags);
    if (ImGui::IsItemClicked()) session.selection = {el.id, {}, index};

    // Designer | glass (or nd for Custom) | Vd.
    ImGui::TableNextColumn();
    if (auto edit = ui::glassDesignerCombo("##designer", g, cat, el.id, index))
        cx.edit("Set glass designer", *edit);
    ImGui::SetItemTooltip("Which catalogue the glass comes from, or Custom to type its numbers");

    auto customField = [&](const char* id, int field, double value, float speed, const char* fmt) {
        const bool drafting = draftKey_ == key && draftField_ == field;
        const auto ev = ui::dragNumber(id, drafting ? draftValue_ : value, speed,
                                       field == 0 ? 1.0 : 1.0, field == 0 ? 3.0 : 150.0, fmt);
        if (ev.started) {
            draftKey_ = key;
            draftField_ = field;
            draftValue_ = value;
        }
        if (ev.changed) draftValue_ = ev.value;
        if (ev.ended || ev.typed) {
            const double v = ev.typed ? ev.value : draftValue_;
            const double nd = field == 0 ? v : g.nd.value_or(design::kDefaultCustomNd);
            const double vd = field == 1 ? v : g.vd.value_or(design::kDefaultCustomVd);
            if (v != value)
                cx.edit(field == 0 ? "Set nd" : "Set Vd",
                        ui::customGlassEdit(el.id, index, key, nd, vd));
            draftKey_.clear();
            draftField_ = -1;
        }
    };
    ImGui::TableNextColumn();
    if (g.custom) {
        customField("##nd", 0, g.nd.value_or(design::kDefaultCustomNd), 0.0005f, "%.4f");
        ImGui::SetItemTooltip("Refractive index at 587.6 nm (nd)");
    } else if (!g.air) {
        if (ImGui::Button(g.name.c_str(), ImVec2(-FLT_MIN, 0)))
            openGlass_ = GlassTarget{el.id, index, key};
        ImGui::SetItemTooltip("Choose another glass");
        markCell(cx, "glass", el.firstSurface + index + 1);  // named by the surface in front of it
    }
    ImGui::TableNextColumn();
    if (g.custom) {
        customField("##vd", 1, g.vd.value_or(design::kDefaultCustomVd), 0.05f, "%.2f");
        ImGui::SetItemTooltip("Abbe number (Vd): lower spreads colours more");
    } else if (g.nd && g.vd) {
        ImGui::TextDisabled("%.4f / %.1f", *g.nd, *g.vd);
        ImGui::SetItemTooltip("nd / Vd from the catalogue");
    }
    for (int c = 0; c < kColumns - 4; ++c) ImGui::TableNextColumn();
    ImGui::PopID();
}

void OpticalDesignEditorPanel::drawElement(PanelContext& cx, int e) {
    const auto lens = cx.lens();
    const auto& el = (*lens->elements)[e];
    auto& session = cx.session();
    // The iris shows as one row.
    if (isIris(el)) {
        drawSurface(cx, el.firstSurface, true);
        return;
    }
    const auto& elJson = elementJson(lens, e);
    ImGui::PushID(el.id.c_str());
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (expandAll_ != 0) ImGui::SetNextItemOpen(expandAll_ > 0);
    const bool locked = session.lockedElements.count(el.id) > 0;
    bool open;
    if (renaming_ == el.id) {
        open = true;
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::SetKeyboardFocusHere();
        if (ImGui::InputText(
                "##rename", renameText_, sizeof renameText_,
                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll)) {
            if (renameText_ != el.name)
                cx.edit("Rename lens", design::RenameElement{el.id, renameText_});
            renaming_.clear();
        } else if (ImGui::IsItemDeactivated() || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            renaming_.clear();
        }
        ImGui::TreePush(el.id.c_str());
    } else {
        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanFullWidth |
                                   ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_OpenOnArrow |
                                   ImGuiTreeNodeFlags_OpenOnDoubleClick;
        if (session.selection.element == el.id && session.selection.surface.empty() &&
            session.selection.material < 0)
            flags |= ImGuiTreeNodeFlags_Selected;
        const std::string name = "Lens " + el.name + (locked ? "  (locked)" : "");
        open = ImGui::TreeNodeEx("##lens", flags, "%s", name.c_str());
        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen())
            session.selection = {el.id, {}, -1};
        elementMenu(cx, e);
    }
    // Glass of a singlet in the Material column; several for cemented lenses.
    for (int c = 0; c < 4; ++c) ImGui::TableNextColumn();
    {
        std::string glasses;
        const auto& cat = cx.services().materials();
        for (size_t m = 0; m < elJson["materials"].size(); ++m) {
            const auto g =
                design::describeGlass(*lens->json, cat, glassKey(elJson, static_cast<int>(m)));
            if (g.air) continue;
            if (!glasses.empty()) glasses += " + ";
            glasses += g.name;
        }
        ImGui::TextDisabled("%s", glasses.c_str());
    }
    ImGui::TableNextColumn();
    ImGui::TableNextColumn();
    ImGui::TableNextColumn();
    bool lock = locked;
    if (ImGui::Checkbox("##lock", &lock)) {
        if (lock)
            session.lockedElements.insert(el.id);
        else
            session.lockedElements.erase(el.id);
    }
    ImGui::SetItemTooltip("Locked lenses stay put when you drag a ghost");
    if (open) {
        // Glass k sits between surface k and k+1; shown before surface k, as in the mockup.
        const int nMat = static_cast<int>(elJson["materials"].size());
        for (size_t k = 0; k < el.surfaceIds.size(); ++k) {
            if (static_cast<int>(k) < nMat) drawMaterial(cx, e, static_cast<int>(k));
            drawSurface(cx, el.firstSurface + static_cast<int>(k), false);
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

void OpticalDesignEditorPanel::drawGroup(PanelContext& cx, const char* name, int from, int to) {
    if (from >= to) return;
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (expandAll_ != 0) ImGui::SetNextItemOpen(expandAll_ > 0);
    if (ImGui::TreeNodeEx(name,
                          ImGuiTreeNodeFlags_SpanFullWidth | ImGuiTreeNodeFlags_DefaultOpen)) {
        for (int i = from; i < to; ++i) drawElement(cx, i);
        ImGui::TreePop();
    }
}

void OpticalDesignEditorPanel::popups(PanelContext& cx) {
    if (openGlass_) {
        glass_ = openGlass_;
        openGlass_.reset();
        ImGui::OpenPopup(kGlassPopup);
    }
    if (openCoating_) {
        coating_ = openCoating_;
        openCoating_.reset();
        ImGui::OpenPopup(kCoatingPopup);
    }
    const auto lens = cx.lens();
    if (glass_) {
        if (auto key = ui::glassPicker(kGlassPopup, cx.services().materials(), glass_->current)) {
            if (const auto* m = cx.services().materials().byKey(*key))
                cx.edit(
                    "Set glass " + m->displayName,
                    design::SetMaterial{glass_->element, glass_->index, m->key, m->lensEntry()});
            glass_.reset();
        } else if (!ImGui::IsPopupOpen(kGlassPopup)) {
            glass_.reset();
        }
    }
    if (coating_) {
        const auto ref = design::findSurface(*lens->json, coating_->surface);
        design::Json current = nullptr;
        if (ref)
            current = design::modifierOf(
                (*lens->json)["optical_system"][ref.element]["surfaces"][ref.surface], "coating");
        if (auto c = ui::coatingEditor(kCoatingPopup, current, cx.services().coatings(),
                                       coating_->clearRadius)) {
            cx.edit("Set coating", design::SetCoating{coating_->surface, *c});
            coating_.reset();
        } else if (!ImGui::IsPopupOpen(kCoatingPopup)) {
            coating_.reset();
        }
    }
}

void OpticalDesignEditorPanel::draw(PanelContext& cx) {
    const auto lens = cx.lens();
    if (!lens || !lens->json) {
        ImGui::TextDisabled("No lens open");
        return;
    }
    if (const auto* data = cx.resultAs<DesignEditorData>()) ghostLight_ = data->ghostLight;
    if (ghostLight_.size() != lens->system->surfaces.size())
        ghostLight_.assign(lens->system->surfaces.size(), 0.0f);

    toolbar(cx);
    ImGui::NewLine();

    const ImGuiTableFlags flags = ImGuiTableFlags_Resizable | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollX |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("lens", kColumns, flags)) {
        const float em = ImGui::GetFontSize();
        ImGui::TableSetupScrollFreeze(1, 1);
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, 11.0f * em);
        ImGui::TableSetupColumn("Radius", ImGuiTableColumnFlags_WidthFixed, 6.5f * em);
        ImGui::TableSetupColumn("Gap after", ImGuiTableColumnFlags_WidthFixed, 6.5f * em);
        ImGui::TableSetupColumn("Clear radius", ImGuiTableColumnFlags_WidthFixed, 6.0f * em);
        ImGui::TableSetupColumn("Material", ImGuiTableColumnFlags_WidthFixed, 7.0f * em);
        ImGui::TableSetupColumn("Coating", ImGuiTableColumnFlags_WidthFixed, 7.0f * em);
        ImGui::TableSetupColumn("Ghost light", ImGuiTableColumnFlags_WidthFixed, 5.0f * em);
        ImGui::TableSetupColumn("Lock", ImGuiTableColumnFlags_WidthFixed, 2.5f * em);
        ImGui::TableHeadersRow();

        // Front and rear groups are derived from the stop; they aren't in the file.
        const auto& els = *lens->elements;
        int stop = -1;
        for (int i = 0; i < static_cast<int>(els.size()); ++i)
            if (els[i].isStop) stop = i;
        if (stop < 0) {
            drawGroup(cx, "Lens", 0, static_cast<int>(els.size()));
        } else {
            drawGroup(cx, "Front group", 0, stop);
            drawElement(cx, stop);
            drawGroup(cx, "Rear group", stop + 1, static_cast<int>(els.size()));
        }

        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TreeNodeEx("Image sensor", ImGuiTreeNodeFlags_Leaf |
                                              ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                              ImGuiTreeNodeFlags_SpanFullWidth);
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::Text("%.1f x %.2f", cx.session().formatWidthMm(), cx.session().formatHeightMm());
        ImGui::SetItemTooltip("Picture size on the sensor, mm");
        ImGui::EndTable();
    }
    expandAll_ = 0;
    popups(cx);
}

}  // namespace gl::panels
