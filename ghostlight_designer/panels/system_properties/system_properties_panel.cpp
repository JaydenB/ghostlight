#include "system_properties_panel.h"

#include "gl/design/lens_metrics.h"
#include "gl/design/system_settings.h"
#include "gl/ui/colors.h"
#include "gl/ui/commands.h"
#include "gl/ui/drag_number.h"
#include "gl/ui/file_dialog.h"
#include "gl/ui/services.h"

#include "ghostlight/settings/registry.h"

#include "optical_system.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace gl::panels {

namespace {

using design::FlareType;
using design::SystemSettings;
namespace gls = ghostlight::settings;

constexpr const char* kNotHere =
    "Not in this engine: the Nuke build has it, the Designer's core doesn't.";
constexpr ImU32 kOverrideTag = IM_COL32(255, 170, 60, 255);  // "overrides the lens"

float em() {
    return ImGui::GetFontSize();
}

// The Nuke panel's layout: a fixed column of right-aligned lowercase labels,
// values to the right. Every row sits inside one of these tables.
bool beginRows(const char* id) {
    if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp)) return false;
    const float labelW = std::min(em() * 10.0f, ImGui::GetContentRegionAvail().x * 0.45f);
    ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, labelW);
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

void rowLabel(const char* text, const char* tip = nullptr) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    const float w = ImGui::CalcTextSize(text).x;
    const float col = ImGui::GetContentRegionAvail().x;
    if (w < col) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + col - w);
    ImGui::TextUnformatted(text);
    if (tip) ImGui::SetItemTooltip("%s", tip);
    ImGui::TableNextColumn();
}

// The grey line under a tab's title, as on the Nuke node.
void note(const char* text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", text);
    ImGui::PopTextWrapPos();
}

void notHereTip() {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", kNotHere);
}

// While a slider or drag is held, the viewer renders previews, as when the
// light is dragged; the settled frame follows on release.
void holdDragging(design::Session& s, bool started, bool ended) {
    if (started) s.dragging = true;
    if (ended) s.dragging = false;
}

// A number box and a slider on one row, both on `v`. True when it changed.
bool numberRow(design::Session& s, const char* label, float& v, float min, float max,
               const char* format, const char* tip = nullptr) {
    ImGui::PushID(label);
    rowLabel(label, tip);
    bool changed = false;
    const auto ev = ui::dragNumber("##n", v, (max - min) / 400.0f, min, max, format, em() * 4.5f);
    holdDragging(s, ev.started, ev.ended || ev.typed);
    if (ev.changed) {
        v = static_cast<float>(ev.value);
        changed = true;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-FLT_MIN);
    float t = v;
    if (ImGui::SliderFloat("##s", &t, min, max, "")) {
        v = t;
        changed = true;
    }
    holdDragging(s, ImGui::IsItemActivated(), ImGui::IsItemDeactivated());
    ImGui::PopID();
    return changed;
}

bool intRow(design::Session& s, const char* label, int& v, int min, int max,
            const char* tip = nullptr) {
    float f = static_cast<float>(v);
    if (!numberRow(s, label, f, static_cast<float>(min), static_cast<float>(max), "%.0f", tip))
        return false;
    v = static_cast<int>(std::lround(f));
    return true;
}

// A knob the Nuke build has and this engine doesn't: shown, greyed.
void greyRow(const char* label, const char* value) {
    ImGui::PushID(label);
    rowLabel(label);
    ImGui::BeginDisabled();
    ImGui::SetNextItemWidth(-FLT_MIN);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s", value);
    ImGui::InputText("##grey", buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
    ImGui::EndDisabled();
    notHereTip();
    ImGui::PopID();
}

bool combo(const char* id, int& index, const char* const* names, int count) {
    bool changed = false;
    ImGui::SetNextItemWidth(std::min(em() * 12.0f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo(id, names[index])) {
        for (int i = 0; i < count; ++i)
            if (ImGui::Selectable(names[i], i == index)) {
                index = i;
                changed = true;
            }
        ImGui::EndCombo();
    }
    return changed;
}

// The Flare types list: [on] name | solo | gain, as on the Nuke node.
bool beginFlareRows() {
    if (!ImGui::BeginTable("types", 3, ImGuiTableFlags_SizingStretchProp)) return false;
    ImGui::TableSetupColumn("type", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("solo", ImGuiTableColumnFlags_WidthFixed, em() * 3.6f);
    ImGui::TableSetupColumn("gain", ImGuiTableColumnFlags_WidthFixed, em() * 6.5f);
    return true;
}

bool flareRow(const char* label, FlareType& f, const char* tip) {
    ImGui::PushID(label);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    bool changed = ImGui::Checkbox(label, &f.on);
    if (tip) ImGui::SetItemTooltip("%s", tip);
    ImGui::TableNextColumn();
    changed |= ImGui::Checkbox("solo", &f.solo);
    ImGui::SetItemTooltip("Only the soloed flare types are shown. Renders nothing new.");
    ImGui::TableNextColumn();
    ImGui::BeginDisabled(!f.on);
    const auto ev = ui::dragNumber("##gain", f.gain, 0.01f, 0.0, 100.0, "gain %.2f");
    ImGui::SetItemTooltip("Its brightness; 1 = as traced. Renders nothing new.");
    ImGui::EndDisabled();
    if (ev.changed) {
        f.gain = static_cast<float>(ev.value);
        changed = true;
    }
    ImGui::PopID();
    return changed;
}

void greyFlareRow(const char* label) {
    ImGui::PushID(label);
    ImGui::TableNextRow();
    ImGui::BeginDisabled();
    bool off = false;
    ImGui::TableNextColumn();
    ImGui::Checkbox(label, &off);
    notHereTip();
    ImGui::TableNextColumn();
    ImGui::Checkbox("solo", &off);
    ImGui::TableNextColumn();
    ImGui::TextUnformatted("gain 1.00");
    ImGui::EndDisabled();
    ImGui::PopID();
}

// One lens override: [tick] value, the lens's own value beside it, and a tag
// while it's on, so it reads as a change to the lens, not a render setting.
template <class Draw>
bool overrideRow(const char* label, const char* tip, bool& on, const char* own, Draw draw) {
    ImGui::PushID(label);
    rowLabel(label, tip);
    bool changed = ImGui::Checkbox("##on", &on);
    ImGui::SetItemTooltip("Override the lens file's value. The .lens file isn't changed.");
    ImGui::SameLine();
    char tag[64];
    std::snprintf(tag, sizeof(tag), on ? "override (lens %s)" : "lens %s", own);
    const float tagW = ImGui::CalcTextSize(tag).x + ImGui::GetStyle().ItemSpacing.x;
    const float width = std::max(em() * 3.0f, ImGui::GetContentRegionAvail().x - tagW);
    ImGui::BeginDisabled(!on);
    changed |= draw(width);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (on)
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kOverrideTag), "%s", tag);
    else
        ImGui::TextDisabled("%s", tag);
    ImGui::SetItemTooltip(on ? "Every panel uses this value instead of the lens file's."
                             : "The lens file's own value, in use now.");
    ImGui::PopID();
    return changed;
}

const Surface* stopOf(const OpticalSystem& sys) {
    for (const auto& s : sys.surfaces)
        if (s.is_stop) return &s;
    return nullptr;
}

bool tab(const char* name, const std::string& select) {
    const ImGuiTabItemFlags flags = select == name ? ImGuiTabItemFlags_SetSelected : 0;
    return ImGui::BeginTabItem(name, nullptr, flags);
}


// A choice's drop-down, in parameters.jsonc's order. True when it changed.
bool choiceCombo(const gls::Param& p, int& index) {
    std::vector<const char*> labels;
    for (const auto& c : p.choices) labels.push_back(c.label.c_str());
    if (labels.empty()) return false;
    return combo("##choice", index, labels.data(), static_cast<int>(labels.size()));
}

// An int that only takes a few values (the starburst grid).
bool optionsCombo(const gls::Param& p, int& v) {
    std::vector<std::string> text;
    std::vector<const char*> labels;
    int index = 0;
    for (std::size_t i = 0; i < p.options.size(); ++i) {
        text.push_back(std::to_string(p.options[i]));
        if (p.options[i] == v) index = static_cast<int>(i);
    }
    for (const auto& t : text) labels.push_back(t.c_str());
    if (!combo("##options", index, labels.data(), static_cast<int>(labels.size()))) return false;
    v = p.options[index];
    return true;
}

// A file: its name and a Choose... button. True when a file was chosen.
bool pathControl(std::string& path, const std::string& fileTypes) {
    const std::string name = path.empty() ? std::string("no image")
                                          : std::filesystem::path(path).filename().string();
    ImGui::TextUnformatted(name.c_str());
    ImGui::SameLine();
    if (!ImGui::SmallButton("Choose...")) return false;
    const auto chosen = ui::openFileDialog("Image", fileTypes.c_str());
    if (!chosen) return false;
    path = chosen->string();
    return true;
}

// The quality numbers a preset works out, shown while Custom is off.
int settledShown(const gls::Param& p, const SystemSettings& set) {
    const design::FlareQuality q = design::settledQuality(set.render.quality, 960);
    if (p.id == "render.quality.ray_grid") return q.rayGrid;
    if (p.id == "render.quality.spectral_samples") return q.spectralSamples;
    return 0;  // the width: the viewer's size
}

// "set_on_change": typing a film back size makes the preset Custom.
void applyChangeRules(const gls::Param& p, gls::Settings& set) {
    for (const auto& [id, value] : p.setOnChange)
        if (const gls::Param* other = gls::registry().find(id)) {
            try {
                other->set(set, value);
            } catch (const std::exception&) {
                // A wrong value in parameters.jsonc: leave the setting alone.
            }
        }
}

}  // namespace

// The tabs, sections and rows come from ghostlight_settings/parameters.jsonc,
// in its order; only the widget rows and the Pairs and Analysis tabs are
// drawn by hand here.
void SystemPropertiesPanel::draw(PanelContext& cx) {
    auto& s = cx.session();
    const SystemSettings before = s.system;

    // A script (or another panel) can bring a tab to the front.
    std::string select;
    if (s.view.systemTab != appliedTab_) {
        select = s.view.systemTab;
        appliedTab_ = s.view.systemTab;
    }

    if (ImGui::Button("Reset all")) cx.commands().run("system.reset");
    ImGui::SetItemTooltip("Every system setting back to its default. Nothing here is saved.");
    lensInfo(cx);

    if (ImGui::BeginTabBar("system", ImGuiTabBarFlags_FittingPolicyScroll)) {
        for (const gls::Tab& t : gls::registry().tabs) {
            if (!tab(t.name.c_str(), select)) continue;
            if (t.widget == "pairs")
                pairsTab(cx);
            else if (t.widget == "analysis")
                analysisTab(cx);
            else
                drawTab(cx, t);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    if (!(s.system == before)) design::clampSettings(s.system);
}

void SystemPropertiesPanel::lensInfo(PanelContext& cx) {
    const LensPtr lens = cx.lens();
    if (!lens) {
        ImGui::TextDisabled("no lens open");
        return;
    }
    if (lens->revision != infoRevision_) {
        infoRevision_ = lens->revision;
        const auto f =
            design::paraxialFocalLength(*lens->system, cx.session().system.analysis.primaryNm());
        focal_ = f.ok ? std::abs(f.y) : 0.0;
        fNumber_ = design::fNumber(*lens->system);
        ownFNumber_ = design::fNumber(lens->authoredSystem());
    }
    const auto ctx = cx.services().flareContext();
    const int ghosts = ctx ? static_cast<int>(ctx->ghosts.size()) : 0;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%.1f mm  f/%.2g  %zu surfaces  %d ghosts ranked", focal_, fNumber_,
                        lens->system->surfaces.size(), ghosts);
    ImGui::PopTextWrapPos();
    if (lens->authored) {
        ImGui::SameLine();
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kOverrideTag), "lens overrides on");
    }
}

void SystemPropertiesPanel::drawTab(PanelContext& cx, const gls::Tab& t) {
    const SystemSettings& set = cx.session().system;
    for (std::size_t i = 0; i < t.sections.size(); ++i) {
        const gls::Section& sec = t.sections[i];
        if (!gls::holds(sec.visibleWhen, set)) continue;
        ImGui::PushID(static_cast<int>(i));
        if (!sec.title.empty()) ImGui::SeparatorText(sec.title.c_str());
        if (!sec.note.empty()) note(sec.note.c_str());
        const bool flareTypes = sec.layout == "flare_types";
        if (!sec.rows.empty() && (flareTypes ? beginFlareRows() : beginRows("rows"))) {
            ImGui::BeginDisabled(!gls::holds(sec.enabledWhen, set));
            for (const gls::Row& row : sec.rows) drawRow(cx, row, flareTypes);
            ImGui::EndDisabled();
            ImGui::EndTable();
        }
        ImGui::PopID();
    }
}

void SystemPropertiesPanel::drawRow(PanelContext& cx, const gls::Row& row, bool flareTypes) {
    switch (row.kind) {
        case gls::Row::Kind::Placeholder:
            if (flareTypes)
                greyFlareRow(row.label.c_str());
            else
                greyRow(row.label.c_str(), row.placeholder.c_str());
            break;
        case gls::Row::Kind::Setting:
            if (gls::holds(row.param->visibleWhen, cx.session().system)) settingRow(cx, *row.param);
            break;
        case gls::Row::Kind::Inline:
            inlineRow(cx, row);
            break;
        case gls::Row::Kind::Widget:
            widgetRow(cx, row);
            break;
    }
}

void SystemPropertiesPanel::settingRow(PanelContext& cx, const gls::Param& p) {
    auto& s = cx.session();
    auto& set = s.system;
    const char* label = p.labelFor(set).c_str();
    const char* tip = p.tip.empty() ? nullptr : p.tip.c_str();
    const bool enabled = gls::holds(p.enabledWhen, set);
    const auto lo = static_cast<float>(p.sliderMin), hi = static_cast<float>(p.sliderMax);
    bool changed = false;
    ImGui::PushID(p.id.c_str());
    ImGui::BeginDisabled(!enabled);
    switch (p.type) {
        case gls::ParamType::Float:
            changed = numberRow(s, label, *p.ref<float>(set), lo, hi, p.format.c_str(), tip);
            break;
        case gls::ParamType::Int: {
            int& v = *p.ref<int>(set);
            if (!p.options.empty()) {
                rowLabel(label, tip);
                changed = optionsCombo(p, v);
                break;
            }
            int shown = !enabled && p.whenDisabledShow == "settled" ? settledShown(p, set) : v;
            if (intRow(s, label, shown, static_cast<int>(p.sliderMin), static_cast<int>(p.sliderMax),
                       tip)) {
                v = shown;
                changed = true;
            }
            break;
        }
        case gls::ParamType::Bool:
            if (!p.lensValue.empty()) {
                // A tick that overrides the lens: the lens's own value beside it.
                const std::string own = lensValueText(cx, p.lensValue);
                changed = overrideRow(label, tip, *p.ref<bool>(set), own.c_str(),
                                      [](float) { return false; });
                break;
            }
            rowLabel(label, tip);
            changed = ImGui::Checkbox("##v", p.ref<bool>(set));
            break;
        case gls::ParamType::Choice: {
            rowLabel(label, tip);
            int index = p.choiceIndex(set);
            if (choiceCombo(p, index)) {
                p.setChoiceIndex(set, index);
                changed = true;
            }
            break;
        }
        case gls::ParamType::Colour:
            rowLabel(label, tip);
            ImGui::SetNextItemWidth(-FLT_MIN);
            changed = ImGui::ColorEdit3("##c", p.ref<gls::Colour>(set)->data(),
                                        ImGuiColorEditFlags_Float);
            break;
        case gls::ParamType::Text:
            rowLabel(label, tip);
            ImGui::TextUnformatted(p.ref<std::string>(set)->c_str());
            break;
        case gls::ParamType::Path:
            rowLabel(label, tip);
            changed = pathControl(*p.ref<std::string>(set), p.fileTypes);
            break;
        case gls::ParamType::FlareType:
            changed = flareRow(label, *p.ref<FlareType>(set), tip);
            break;
        case gls::ParamType::Override:
            changed = overrideSettingRow(cx, p);
            break;
    }
    ImGui::EndDisabled();
    ImGui::PopID();
    if (changed) applyChangeRules(p, set);
}

bool SystemPropertiesPanel::overrideSettingRow(PanelContext& cx, const gls::Param& p) {
    auto& s = cx.session();
    const std::string own = lensValueText(cx, p.lensValue);
    const char* label = p.labelFor(s.system).c_str();
    const char* tip = p.tip.empty() ? nullptr : p.tip.c_str();
    const auto speed = static_cast<float>(p.step > 0.0 ? p.step : (p.max - p.min) / 400.0);
    if (auto* o = p.ref<gls::Override<float>>(s.system))
        return overrideRow(label, tip, o->on, own.c_str(), [&](float w) {
            const auto ev = ui::dragNumber("##v", o->value, speed, p.min, p.max, p.format.c_str(), w);
            holdDragging(s, ev.started, ev.ended || ev.typed);
            if (ev.changed) o->value = static_cast<float>(ev.value);
            return ev.changed;
        });
    if (auto* o = p.ref<gls::Override<int>>(s.system))
        return overrideRow(label, tip, o->on, own.c_str(), [&](float w) {
            const auto ev = ui::dragNumber("##v", o->value, speed, p.min, p.max, p.format.c_str(), w);
            holdDragging(s, ev.started, ev.ended || ev.typed);
            if (ev.changed) o->value = static_cast<int>(std::lround(ev.value));
            return ev.changed;
        });
    return false;
}

// "lens_value": the lens file's own value, shown beside an override.
std::string SystemPropertiesPanel::lensValueText(PanelContext& cx, const std::string& what) const {
    const LensPtr lens = cx.lens();
    const Surface* stop = lens ? stopOf(lens->authoredSystem()) : nullptr;
    char buf[48] = "";
    if (what == "f_number")
        std::snprintf(buf, sizeof(buf), "f/%.2g", ownFNumber_);
    else if (what == "shape" && stop) {
        const int blades = stop->aperture_shape == APERTURE_POLYGON ? stop->aperture_blades : 0;
        char count[16] = "round";
        if (blades > 0) std::snprintf(count, sizeof(count), "%d blades", blades);
        std::snprintf(buf, sizeof(buf), "%s, %.1f deg, %.2f", count,
                      stop->aperture_rotation_rad * 180.0 / 3.14159265358979,
                      stop->aperture_curvature);
    }
    return buf;
}

// Several settings on one line: a tick and its drop-down (edge diffraction).
void SystemPropertiesPanel::inlineRow(PanelContext& cx, const gls::Row& row) {
    auto& set = cx.session().system;
    rowLabel(row.label.c_str(), row.tip.empty() ? nullptr : row.tip.c_str());
    for (std::size_t i = 0; i < row.params.size(); ++i) {
        const gls::Param& p = *row.params[i];
        if (i > 0) ImGui::SameLine();
        ImGui::PushID(p.id.c_str());
        ImGui::BeginDisabled(!gls::holds(p.enabledWhen, set));
        bool changed = false;
        if (bool* b = p.ref<bool>(set)) {
            changed = ImGui::Checkbox("##v", b);
        } else if (p.type == gls::ParamType::Choice) {
            int index = p.choiceIndex(set);
            if (choiceCombo(p, index)) {
                p.setChoiceIndex(set, index);
                changed = true;
            }
        }
        ImGui::EndDisabled();
        ImGui::PopID();
        if (changed) applyChangeRules(p, set);
    }
}

void SystemPropertiesPanel::widgetRow(PanelContext& cx, const gls::Row& row) {
    auto& s = cx.session();
    auto& cmds = cx.commands();
    const char* label = row.label.c_str();
    const char* tip = row.tip.empty() ? nullptr : row.tip.c_str();

    if (row.widget == "lens_picker") {
        rowLabel(label, tip);
        const LensPtr lens = cx.lens();
        if (ImGui::SmallButton("Open...")) cmds.run("file.open");
        ImGui::SameLine();
        ImGui::TextUnformatted(lens ? lens->name.c_str() : "none");
    } else if (row.widget == "light_position") {
        // Centred coordinates, as the viewer's status line: 0,0 is the middle.
        // The light's position is the session's, not a setting.
        float x = (s.lightX - 0.5f) * 2.0f, y = (0.5f - s.lightY) * 2.0f;
        if (numberRow(s, "light x", x, -2.0f, 2.0f, "%.2f", "-1 is the left edge, +1 the right"))
            cmds.run("light.set", {{"x", x * 0.5f + 0.5f}});
        if (numberRow(s, "light y", y, -2.0f, 2.0f, "%.2f", "-1 is the bottom edge, +1 the top"))
            cmds.run("light.set", {{"y", 0.5f - y * 0.5f}});
    } else if (row.widget == "film_back") {
        auto& sensor = s.system.sensor;
        rowLabel(label, tip);
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##sensor", sensor.preset.c_str())) {
            for (const auto& p : design::kSensorPresets) {
                char item[64];
                std::snprintf(item, sizeof(item), "%s  %.2f x %.2f", p.name, p.widthMm, p.heightMm);
                if (ImGui::Selectable(item, sensor.preset == p.name))
                    design::applySensorPreset(sensor, p.name);
            }
            ImGui::EndCombo();
        }
    } else if (row.widget == "front_texture") {
        // No tick: a file overrides the lens's front glass, Clear goes back to it.
        auto& o = s.system.lens;
        const std::string types = row.params.empty() ? std::string() : row.params[0]->fileTypes;
        rowLabel(label, tip);
        if (o.texturePath.empty()) {
            ImGui::TextDisabled("lens's own");
            ImGui::SameLine();
            if (ImGui::SmallButton("Choose...")) {
                if (const auto chosen = ui::openFileDialog("Image", types.c_str()))
                    o.texturePath = chosen->string();
            }
        } else {
            pathControl(o.texturePath, types);
            ImGui::SameLine();
            if (ImGui::SmallButton("Clear")) o.texturePath.clear();
            ImGui::SetItemTooltip("Back to the lens's own front glass");
            ImGui::SameLine();
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kOverrideTag), "overrides lens");
        }
    } else if (row.widget == "render_device") {
        rowLabel(label, tip);
#if GL_HAVE_CUDA && defined(__APPLE__)
        ImGui::TextUnformatted("GPU (Metal)");
#elif GL_HAVE_CUDA
        ImGui::TextUnformatted("GPU (CUDA)");
#else
        ImGui::TextDisabled("no GPU in this build");
#endif
    } else {
        greyRow(label, ("no widget \"" + row.widget + "\"").c_str());
    }
}

void SystemPropertiesPanel::pairsTab(PanelContext& cx) {
    auto& s = cx.session();
    const auto ctx = cx.services().flareContext();
    const LensPtr lens = cx.lens();
    if (ImGui::Button("all on")) cx.commands().run("ghost.showAll");
    ImGui::SameLine();
    if (ImGui::Button("all off") && ctx) {
        s.soloGhosts.clear();
        s.offGhosts.clear();
        for (const auto& g : ctx->ghosts) s.offGhosts.push_back({g.idA, g.idB});
    }
    note(
        "Each ghost: the two surfaces it bounces between, and its share of the ghost light. The "
        "same as the Ghosts panel's Off.");
    if (!ctx || !lens || ctx->ghosts.empty()) {
        ImGui::TextDisabled("Waiting for the ghost ranking");
        return;
    }
    double total = 0.0;
    for (const auto& g : ctx->ghosts) total += g.brightness;
    if (ImGui::BeginTable("pairs", 4, ImGuiTableFlags_SizingStretchSame)) {
        for (const auto& g : ctx->ghosts) {
            const int a = lens->surfaceIndex(g.idA), b = lens->surfaceIndex(g.idB);
            if (a < 0 || b < 0) continue;
            ImGui::TableNextColumn();
            const design::GhostId id{g.idA, g.idB};
            bool on = !s.isOff(id);
            char label[48];
            std::snprintf(label, sizeof(label), "S%d > S%d %.2f%%", b + 1, a + 1,
                          total > 0.0 ? 100.0 * g.brightness / total : 0.0);
            if (ImGui::Checkbox(label, &on))
                cx.commands().run("ghost.off", {{"a", g.idA}, {"b", g.idB}, {"on", !on}});
        }
        ImGui::EndTable();
    }
}

void SystemPropertiesPanel::analysisTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& a = s.system.analysis;
    note(
        "For the spot diagram, the Section view's rays and the paraxial numbers. "
        "The render uses the core's own 400-700 nm spectrum.");

    ImGui::SeparatorText("Wavelengths");
    int remove = -1;
    for (int i = 0; i < static_cast<int>(a.wavelengthsNm.size()); ++i) {
        ImGui::PushID(i);
        ImGui::ColorButton(
            "##c", ImGui::ColorConvertU32ToFloat4(colors::wavelengthColour(a.wavelengthsNm[i])),
            ImGuiColorEditFlags_NoTooltip, ImVec2(em(), em()));
        ImGui::SameLine();
        const auto ev =
            ui::dragNumber("##nm", a.wavelengthsNm[i], 0.5f, 300.0, 1100.0, "%.2f nm", em() * 6.5f);
        if (ev.changed) a.wavelengthsNm[i] = static_cast<float>(ev.value);
        ImGui::SameLine();
        if (ImGui::RadioButton("primary", a.primary == i)) a.primary = i;
        ImGui::SameLine();
        ImGui::BeginDisabled(a.wavelengthsNm.size() <= 1);
        if (ImGui::SmallButton("remove")) remove = i;
        ImGui::EndDisabled();
        ImGui::PopID();
    }
    if (remove >= 0) {
        a.wavelengthsNm.erase(a.wavelengthsNm.begin() + remove);
        if (a.primary >= remove && a.primary > 0) --a.primary;
    }
    if (ImGui::SmallButton("add wavelength") && a.wavelengthsNm.size() < 12)
        a.wavelengthsNm.push_back(550.0f);

    ImGui::SeparatorText("Fields");
    remove = -1;
    for (int i = 0; i < static_cast<int>(a.fields.size()); ++i) {
        ImGui::PushID(i);
        const auto ex =
            ui::dragNumber("##x", a.fields[i].xDeg, 0.1f, -89.0, 89.0, "x %.1f deg", em() * 6.0f);
        if (ex.changed) a.fields[i].xDeg = static_cast<float>(ex.value);
        ImGui::SameLine();
        const auto ey =
            ui::dragNumber("##y", a.fields[i].yDeg, 0.1f, -89.0, 89.0, "y %.1f deg", em() * 6.0f);
        if (ey.changed) a.fields[i].yDeg = static_cast<float>(ey.value);
        ImGui::SameLine();
        ImGui::BeginDisabled(a.fields.size() <= 1);
        if (ImGui::SmallButton("remove")) remove = i;
        ImGui::EndDisabled();
        ImGui::PopID();
    }
    if (remove >= 0) a.fields.erase(a.fields.begin() + remove);
    if (ImGui::SmallButton("add field") && a.fields.size() < 12) a.fields.push_back({0.0f, 10.0f});
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("Largest field: %.1f deg", a.maxFieldDeg());
    ImGui::PopTextWrapPos();
}

}  // namespace gl::panels
