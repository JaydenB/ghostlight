#include "properties_panel.h"

#include "gl/design/catalogues.h"
#include "gl/design/coating_model.h"
#include "gl/design/lens_cost.h"
#include "gl/design/lens_edit.h"
#include "gl/design/lens_structure.h"
#include "gl/ui/colors.h"
#include "gl/ui/drag_number.h"
#include "gl/ui/pickers.h"
#include "gl/ui/services.h"

#include "optical_system.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <map>

namespace gl::panels {

namespace {

using design::Json;
using design::LensEdit;

constexpr const char* kGlassPopup = "Choose glass##props";
constexpr const char* kCoatingPopup = "Coating##props";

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

// A two-column form: label on the left, control on the right.
bool beginForm(const char* id) {
    if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp)) return false;
    ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 7.0f);
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

void label(const char* text, const char* tip = nullptr) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(text);
    if (tip) ImGui::SetItemTooltip("%s", tip);
    ImGui::TableNextColumn();
}

// A number with a drag path: one undo step per drag.
void valueField(PanelContext& cx, const char* id, LensEdit::Kind kind, const std::string& target,
                double value, float speed, double min, double max, const char* format,
                const std::string& what, int index = 0) {
    const auto ev = ui::dragNumber(id, value, speed, min, max, format);
    if (ev.typed) {
        cx.edit("Set " + what, design::LensDelta{{kind, target, ev.value, index}});
        return;
    }
    if (ev.started) cx.beginGesture("Drag " + what);
    if (ev.changed) cx.updateGesture({{kind, target, ev.value, index}});
    if (ev.ended) cx.endGesture(true);
}

// A number with no drag path (iris shape, a Custom glass): shown live while
// dragged and committed as one edit on release. Returns the value to commit.
std::optional<double> committedField(const char* id, double value, float speed, double min,
                                     double max, const char* format) {
    static std::map<ImGuiID, double> drafts;
    const ImGuiID gid = ImGui::GetID(id);
    const auto it = drafts.find(gid);
    const auto ev =
        ui::dragNumber(id, it != drafts.end() ? it->second : value, speed, min, max, format);
    if (ev.started) drafts[gid] = value;
    if (ev.changed && drafts.count(gid)) drafts[gid] = ev.value;
    if (ev.typed) {
        drafts.erase(gid);
        return ev.value;
    }
    if (ev.ended && drafts.count(gid)) {
        const double v = drafts[gid];
        drafts.erase(gid);
        if (v != value) return v;
    }
    return std::nullopt;
}

const Json* surfaceJson(const LensPtr& lens, const std::string& id) {
    const auto ref = design::findSurface(*lens->json, id);
    if (!ref) return nullptr;
    return &(*lens->json)["optical_system"][ref.element]["surfaces"][ref.surface];
}

}  // namespace

void PropertiesPanel::surfaceCard(PanelContext& cx, int i) {
    const auto lens = cx.lens();
    const Surface& s = lens->system->surfaces[i];
    const std::string& id = lens->system->surface_ids[i];
    const Json* sj = surfaceJson(lens, id);
    if (!sj) return;
    const int e = lens->elementOfSurface(i);
    const auto& el = (*lens->elements)[e];
    const bool iris = !el.hasGlass && el.surfaceIds.size() == 1;
    char title[96];
    if (iris)
        std::snprintf(title, sizeof title, "Iris (surface %d)", i + 1);
    else
        std::snprintf(title, sizeof title, "Surface %d in Lens %s", i + 1, el.name.c_str());
    ImGui::SeparatorText(title);
    const std::string what = iris ? std::string("iris") : "surface " + std::to_string(i + 1);
    if (!beginForm("surface")) return;

    const Json form = sj->value("form", Json::object());
    const std::string type = form.value("type", std::string("sphere"));
    label("Form", "Sphere, asphere (conic and polynomial terms) or cylinder (curved one way only)");
    ImGui::SetNextItemWidth(-FLT_MIN);
    const char* formName = type == "asphere"       ? "Asphere"
                           : type == "cylindrical" ? "Cylinder"
                                                   : "Sphere";
    if (ImGui::BeginCombo("##form", formName)) {
        if (ImGui::Selectable("Sphere", type == "sphere") && type != "sphere")
            cx.edit("Set form", design::SetForm{id, "sphere"});
        if (ImGui::Selectable("Asphere", type == "asphere") && type != "asphere")
            cx.edit("Set form", design::SetForm{id, "asphere"});
        if (ImGui::Selectable("Cylinder", type == "cylindrical") && type != "cylindrical")
            cx.edit("Set form", design::SetForm{id, "cylindrical", "x"});
        ImGui::EndCombo();
    }
    label("Radius", "Radius of curvature, mm (0 = flat)");
    valueField(cx, "##radius", LensEdit::Kind::Radius, id, s.radius, 0.05f, -1e6, 1e6,
               s.radius == 0.0f ? "flat" : "%.3f", what + " radius");
    if (type == "cylindrical") {
        label("Axis", "The direction the cylinder stays straight along");
        const std::string axis = form.value("axis", std::string("x"));
        if (ImGui::RadioButton("X", axis == "x") && axis != "x")
            cx.edit("Set cylinder axis", design::SetForm{id, "cylindrical", "x"});
        ImGui::SameLine();
        if (ImGui::RadioButton("Y", axis == "y") && axis != "y")
            cx.edit("Set cylinder axis", design::SetForm{id, "cylindrical", "y"});
    }
    if (type == "asphere") {
        label("Conic", "Conic constant K: 0 sphere, -1 paraboloid");
        valueField(cx, "##conic", LensEdit::Kind::Conic, id, s.conic_k, 0.01f, -1e6, 1e6, "%.5f",
                   what + " conic");
        label("Terms", "How many polynomial terms, starting at r^4");
        int n = s.n_asphere_terms;
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::InputInt("##terms", &n) && n != s.n_asphere_terms)
            cx.edit("Set asphere term count",
                    design::SetForm{id, "asphere", "x", std::clamp(n, 0, MAX_ASPHERE_TERMS)});
        for (int t = 0; t < s.n_asphere_terms; ++t) {
            char name[16];
            char fid[16];
            std::snprintf(name, sizeof name, "A%d", 4 + 2 * t);
            std::snprintf(fid, sizeof fid, "##a%d", t);
            label(name);
            const double v = s.asphere_terms[t];
            const float speed = static_cast<float>(std::max(1e-12, std::abs(v) * 0.01));
            valueField(cx, fid, LensEdit::Kind::AsphereTerm, id, v, speed, -1e6, 1e6, "%.6e",
                       what + " " + name, t);
        }
    }
    label("Gap after", "Distance to the next surface, mm");
    valueField(cx, "##gap", LensEdit::Kind::Gap, id,
               design::gapAfter(*lens->system, *lens->layout, id), 0.01f, 0.0, 1e6, "%.3f",
               what + " gap");
    label("Clear radius", "Half the clear opening, mm");
    valueField(cx, "##clear", LensEdit::Kind::ClearRadius, id, s.semi_aperture, 0.01f, 0.01, 1e6,
               "%.2f", what + " clear radius");
    label("Coating");
    const Json coating = design::modifierOf(*sj, "coating");
    if (ImGui::Button((design::coatingCellText(coating) + "##coat").c_str(), ImVec2(-FLT_MIN, 0))) {
        openCoating_ = id;
        coatingClear_ = s.semi_aperture;
    }
    ImGui::SetItemTooltip("Change the coating");
    label("On", "Off lets rays straight through and makes no ghosts");
    bool on = s.is_active;
    if (ImGui::Checkbox("##on", &on))
        cx.edit(on ? "Turn on " + what : "Turn off " + what, design::SetActive{id, on});
    ImGui::EndTable();
    if (s.is_stop || design::modifierOf(*sj, "aperture").is_object()) apertureRows(cx, i);
}

void PropertiesPanel::apertureRows(PanelContext& cx, int i) {
    const auto lens = cx.lens();
    const std::string& id = lens->system->surface_ids[i];
    const Json* sj = surfaceJson(lens, id);
    const Json ap = design::modifierOf(*sj, "aperture");
    const std::string shape =
        ap.is_object() ? ap.value("shape", std::string("circular")) : std::string("circular");
    const Json base = ap.is_object() ? ap : Json{{"type", "aperture"}, {"shape", "circular"}};
    auto set = [&](const char* what, Json next) {
        cx.edit(std::string("Set iris ") + what, design::SetAperture{id, std::move(next)});
    };
    ImGui::SeparatorText("Iris shape");
    if (!beginForm("aperture")) return;
    label("Shape");
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (shape == "image") {
        ImGui::TextDisabled("Picture: %s", ap.value("image_path", std::string()).c_str());
    } else if (ImGui::BeginCombo("##shape", shape == "polygon" ? "Blades" : "Round")) {
        if (ImGui::Selectable("Round", shape == "circular") && shape != "circular") {
            Json next = {{"type", "aperture"}, {"shape", "circular"}};
            if (base.contains("aperture_aspect")) next["aperture_aspect"] = base["aperture_aspect"];
            set("shape", next);
        }
        if (ImGui::Selectable("Blades", shape == "polygon") && shape != "polygon") {
            Json next = {{"type", "aperture"}, {"shape", "polygon"}, {"blades", 6}};
            if (base.contains("aperture_aspect")) next["aperture_aspect"] = base["aperture_aspect"];
            set("shape", next);
        }
        ImGui::EndCombo();
    }
    label("Stretch X", "Width over height of the opening (1 = round)");
    if (auto v = committedField("##aspect", base.value("aperture_aspect", 1.0), 0.005f, 0.05, 20.0,
                                "%.3f")) {
        Json next = base;
        next["aperture_aspect"] = *v;
        set("stretch", next);
    }
    if (shape == "polygon") {
        label("Blades");
        int blades = base.value("blades", 6);
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::InputInt("##blades", &blades) && blades >= 3 &&
            blades != base.value("blades", 6)) {
            Json next = base;
            next["blades"] = std::min(blades, 64);
            set("blades", next);
        }
        struct Field {
            const char* key;
            const char* name;
            double min, max;
            float speed;
            const char* tip;
        };
        static const Field fields[] = {
            {"rotation_deg", "Rotation", -360, 360, 0.2f, "Turns the blades, degrees"},
            {"curvature", "Curvature", -1, 1, 0.005f,
             "0 straight blades, +1 round, below 0 scooped in"},
            {"twist", "Twist", -1, 1, 0.005f,
             "Moves the curve along each blade, making them handed"},
            {"notch_deg", "Notch", -45, 45, 0.1f, "A notch in each blade, degrees"},
            {"notch_angle_deg", "Notch width", 0, 45, 0.1f, "How wide the notch is, degrees"},
        };
        for (const auto& f : fields) {
            label(f.name, f.tip);
            char fid[32];
            std::snprintf(fid, sizeof fid, "##%s", f.key);
            if (auto v =
                    committedField(fid, base.value(f.key, 0.0), f.speed, f.min, f.max, "%.3f")) {
                Json next = base;
                next[f.key] = *v;
                set(f.name, next);
            }
        }
    }
    ImGui::EndTable();
}

void PropertiesPanel::glassRows(PanelContext& cx, int e, int index) {
    const auto lens = cx.lens();
    const auto& el = (*lens->elements)[e];
    const Json& mats = (*lens->json)["optical_system"][e]["materials"];
    const std::string key = mats[index].value("glass", std::string());
    const auto& cat = cx.services().materials();
    const auto g = design::describeGlass(*lens->json, cat, key);
    ImGui::PushID(index);
    char name[48];
    if (mats.size() > 1)
        std::snprintf(name, sizeof name, "Glass %d", index + 1);
    else
        std::snprintf(name, sizeof name, "Glass");
    label(name, "Which catalogue the glass comes from, or Custom to type its numbers");
    if (auto edit = ui::glassDesignerCombo("##designer", g, cat, el.id, index))
        cx.edit("Set glass designer", *edit);
    if (g.custom) {
        label("nd", "Refractive index at 587.6 nm");
        if (auto v = committedField("##nd", g.nd.value_or(design::kDefaultCustomNd), 0.0005f, 1.0,
                                    3.0, "%.4f"))
            cx.edit("Set nd", ui::customGlassEdit(el.id, index, key, *v,
                                                  g.vd.value_or(design::kDefaultCustomVd)));
        label("Vd", "Abbe number: lower spreads colours more");
        if (auto v = committedField("##vd", g.vd.value_or(design::kDefaultCustomVd), 0.05f, 1.0,
                                    150.0, "%.2f"))
            cx.edit("Set Vd", ui::customGlassEdit(el.id, index, key,
                                                  g.nd.value_or(design::kDefaultCustomNd), *v));
    } else if (!g.air) {
        label("");
        if (ImGui::Button(g.name.c_str(), ImVec2(-FLT_MIN, 0)))
            openGlass_ = GlassTarget{el.id, index, key};
        ImGui::SetItemTooltip("Choose another glass");
        if (g.nd && g.vd) {
            label("nd / Vd");
            ImGui::TextDisabled("%.4f / %.2f", *g.nd, *g.vd);
        }
    }
    ImGui::PopID();
}

void PropertiesPanel::elementCard(PanelContext& cx, int e) {
    const auto lens = cx.lens();
    const auto& el = (*lens->elements)[e];
    const Json& ej = (*lens->json)["optical_system"][e];
    ImGui::SeparatorText(("Lens " + el.name).c_str());
    if (!beginForm("element")) return;
    label("Name");
    if (nameFor_ != el.id) {
        std::snprintf(nameText_, sizeof nameText_, "%s", el.name.c_str());
        nameFor_ = el.id;
    }
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::InputText("##name", nameText_, sizeof nameText_,
                         ImGuiInputTextFlags_EnterReturnsTrue) &&
        el.name != nameText_)
        cx.edit("Rename lens", design::RenameElement{el.id, nameText_});
    for (int k = 0; k < static_cast<int>(ej["materials"].size()); ++k) glassRows(cx, e, k);
    ImGui::EndTable();

    // Placement becomes editable in milestone 8; shown so it's never a surprise.
    ImGui::SeparatorText("Placement");
    if (!beginForm("placement")) return;
    const auto& p = el.pose;
    label("Shift X, Y");
    ImGui::TextDisabled("%.2f, %.2f mm", p.pos[0], p.pos[1]);
    label("Tilt X, Y");
    ImGui::TextDisabled("%.2f, %.2f deg", p.rotDeg[0], p.rotDeg[1]);
    label("Roll");
    ImGui::TextDisabled("%.2f deg", p.rotDeg[2]);
    label("Turns about");
    if (p.pivot[0] == 0 && p.pivot[1] == 0 && p.pivot[2] == 0)
        ImGui::TextDisabled("front vertex");
    else
        ImGui::TextDisabled("%.2f, %.2f, %.2f mm from the front", p.pivot[0], p.pivot[1],
                            p.pivot[2]);
    label("Moves with");
    std::string with;
    for (const auto& piv : lens->json->value("pivots", Json::array()))
        for (const auto& id : piv.value("elements", Json::array()))
            if (id == el.id)
                with += (with.empty() ? "" : ", ") + piv.value("name", std::string("a rig"));
    ImGui::TextDisabled("%s", with.empty() ? "nothing" : with.c_str());
    ImGui::EndTable();
}

void PropertiesPanel::lensCard(PanelContext& cx) {
    const auto lens = cx.lens();
    ImGui::SeparatorText("Lens");
    if (!beginForm("lens")) return;
    label("Name");
    if (nameFor_ != "#lens" + lens->name) {
        std::snprintf(nameText_, sizeof nameText_, "%s", lens->name.c_str());
        nameFor_ = "#lens" + lens->name;
    }
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::InputText("##lensname", nameText_, sizeof nameText_,
                         ImGuiInputTextFlags_EnterReturnsTrue) &&
        lens->name != nameText_)
        cx.edit("Rename lens", design::RenameLens{nameText_});
    label("File");
    ImGui::TextDisabled(
        "%s", lens->path.empty() ? "not saved yet" : lens->path.filename().string().c_str());
    if (!lens->path.empty()) ImGui::SetItemTooltip("%s", lens->path.string().c_str());
    label("Made of");
    int lenses = 0;
    for (const auto& el : *lens->elements) lenses += el.hasGlass ? 1 : 0;
    ImGui::TextDisabled("%d lenses, %zu surfaces", lenses, lens->system->surfaces.size());
    ImGui::EndTable();
    ImGui::TextDisabled("Select a row in the Optical Design Editor to edit it here.");
}

void PropertiesPanel::selectionCard(PanelContext& cx) {
    const auto lens = cx.lens();
    auto& sel = cx.session().selection;
    const int e = sel.empty() ? -1 : lens->elementIndex(sel.element);
    if (e < 0) {
        sel = {};
        lensCard(cx);
        return;
    }
    if (!sel.surface.empty()) {
        const int i = lens->surfaceIndex(sel.surface);
        if (i >= 0) {
            surfaceCard(cx, i);
            return;
        }
        sel.surface.clear();
    }
    elementCard(cx, e);
}

void PropertiesPanel::popups(PanelContext& cx) {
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
        const Json* sj = surfaceJson(lens, *coating_);
        const Json current = sj ? design::modifierOf(*sj, "coating") : Json(nullptr);
        if (auto c = ui::coatingEditor(kCoatingPopup, current, cx.services().coatings(),
                                       coatingClear_)) {
            cx.edit("Set coating", design::SetCoating{*coating_, *c});
            coating_.reset();
        } else if (!ImGui::IsPopupOpen(kCoatingPopup)) {
            coating_.reset();
        }
    }
}

Job PropertiesPanel::job(const JobInputs& in) const {
    if (!in.lens) return {};
    // Only the lens matters here; the light and the rest of the session don't.
    return [lens = in.lens]() -> std::any { return design::costCard(*lens); };
}

void PropertiesPanel::draw(PanelContext& cx) {
    auto& s = cx.session();
    if (cx.lens() && cx.lens()->json) {
        selectionCard(cx);
        popups(cx);
    }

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
