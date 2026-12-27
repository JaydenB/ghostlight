#include "system_properties_panel.h"

#include "gl/design/lens_metrics.h"
#include "gl/design/system_settings.h"
#include "gl/ui/colors.h"
#include "gl/ui/commands.h"
#include "gl/ui/drag_number.h"
#include "gl/ui/file_dialog.h"
#include "gl/ui/services.h"

#include "optical_system.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace gl::panels {

namespace {

using design::FlareType;
using design::SystemSettings;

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
bool overrideRow(const char* label, bool& on, const char* own, Draw draw) {
    ImGui::PushID(label);
    rowLabel(label);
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

}  // namespace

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
        if (tab("GhostLight", select)) {
            ghostLightTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Aperture", select)) {
            apertureTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Source scatter", select)) {
            sourceScatterTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Edge flare", select)) {
            edgeFlareTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Barrel", select)) {
            barrelTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Matte box", select)) {
            matteBoxTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Pairs", select)) {
            pairsTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Quality", select)) {
            qualityTab(cx);
            ImGui::EndTabItem();
        }
        if (tab("Analysis", select)) {
            analysisTab(cx);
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

void SystemPropertiesPanel::ghostLightTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& r = s.system.render;
    auto& cmds = cx.commands();

    if (beginRows("lens")) {
        rowLabel("lens");
        const LensPtr lens = cx.lens();
        if (ImGui::SmallButton("Open...")) cmds.run("file.open");
        ImGui::SameLine();
        ImGui::TextUnformatted(lens ? lens->name.c_str() : "none");
        greyRow("coatings", "as in the lens data");
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Source");
    if (beginRows("source")) {
        greyRow("source", "xy position");
        // Centred coordinates, as the viewer's status line: 0,0 is the middle.
        float x = (s.lightX - 0.5f) * 2.0f, y = (0.5f - s.lightY) * 2.0f;
        if (numberRow(s, "light x", x, -2.0f, 2.0f, "%.2f", "-1 is the left edge, +1 the right"))
            cmds.run("light.set", {{"x", x * 0.5f + 0.5f}});
        if (numberRow(s, "light y", y, -2.0f, 2.0f, "%.2f", "-1 is the bottom edge, +1 the top"))
            cmds.run("light.set", {{"y", 0.5f - y * 0.5f}});

        rowLabel("shape", "A point, or a patch of light this many degrees across");
        int shape = static_cast<int>(r.source.shape);
        static const char* const kShapes[] = {"point", "circle", "rectangle", "square", "polygon"};
        if (combo("##shape", shape, kShapes, 5)) r.source.shape = design::kSourceShapes[shape];
        if (r.source.shape != design::SourceShape::Point) {
            const bool hasHeight = design::sourceShapeHasHeight(r.source.shape);
            numberRow(s, hasHeight ? "width (deg)" : "light size (deg)", r.source.widthDeg,
                      design::kSourceSizeMinDeg, 10.0f, "%.2f");
            if (hasHeight)
                numberRow(s, "height (deg)", r.source.heightDeg, design::kSourceSizeMinDeg, 10.0f,
                          "%.2f");
            if (design::sourceShapeRotates(r.source.shape))
                numberRow(s, "rotation (deg)", r.source.rotationDeg, 0.0f, 360.0f, "%.1f");
            if (design::sourceShapeHasSides(r.source.shape))
                intRow(s, "sides", r.source.sides, design::kSourceSidesMin,
                       design::kSourceSidesMax);
            intRow(s, "samples", r.source.samples, design::kSourceSamplesMin, 256,
                   "Points across the shape; the picture fills in as they render");
        }
        numberRow(s, "exposure", r.sourceStops, -8.0f, 8.0f, "%+.1f",
                  "Stops on top of the standard light");
        rowLabel("colour");
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::ColorEdit3("##colour", r.colour.data(), ImGuiColorEditFlags_Float);
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Flare types");
    note(
        "Tick what to add. gain: its brightness (1 = as traced; renders nothing new). solo: only "
        "the soloed ones show. Details: each type's own tab.");
    if (beginFlareRows()) {
        flareRow("ghosts", r.ghosts, "Light bouncing between two lens surfaces");
        flareRow("veil", r.veil, "The light's soft halo (Source scatter tab)");
        flareRow("starburst", r.starburst, "Diffraction spikes from the iris (Source scatter tab)");
        greyFlareRow("glass marks");
        greyFlareRow("aperture reflection");
        greyFlareRow("pixel diffraction");
        flareRow("edge flare", r.edge,
                 "Light scraping the film gate's edges, when the light is just outside the frame "
                 "(Edge flare tab)");
        greyFlareRow("barrel loops");
        greyFlareRow("barrel loops soft white");
        greyFlareRow("Lip Ring");
        greyFlareRow("Soviet ring");
        greyFlareRow("Soviet ring soft white");
        greyFlareRow("matte box / barn doors");
        ImGui::EndTable();
    }
    if (beginRows("box_preset")) {
        greyRow("preset", "matte box, normal lens (40-65 mm)");
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Camera and aperture");
    if (beginRows("camera")) {
        auto& sensor = s.system.sensor;
        rowLabel("film back", "The sensor's picture area");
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
        if (numberRow(s, "film back width (mm)", sensor.widthMm, 8.0f, 70.0f, "%.2f"))
            sensor.preset = "Custom";
        if (numberRow(s, "film back height (mm)", sensor.heightMm, 5.0f, 50.0f, "%.2f"))
            sensor.preset = "Custom";
        greyRow("IR-cut filter", "dichroic (cyan at an angle)");

        // Lens overrides: changes to the lens as every panel sees it.
        auto& o = s.system.lens;
        const LensPtr lens = cx.lens();
        const Surface* stop = lens ? stopOf(lens->authoredSystem()) : nullptr;
        char own[48];
        std::snprintf(own, sizeof(own), "f/%.2g", ownFNumber_);
        overrideRow("f-stop", o.fStop.on, own, [&](float w) {
            const auto ev = ui::dragNumber("##fstop", o.fStop.value, 0.05f, 0.5, 64.0, "f/%.2g", w);
            holdDragging(s, ev.started, ev.ended || ev.typed);
            if (ev.changed) o.fStop.value = static_cast<float>(ev.value);
            return ev.changed;
        });
        greyRow("focus distance (m)", "infinity  (milestone M7)");
        std::snprintf(own, sizeof(own), "%d",
                      stop && stop->aperture_shape == APERTURE_POLYGON ? stop->aperture_blades : 0);
        overrideRow("blades", o.blades.on, own, [&](float w) {
            const auto ev = ui::dragNumber("##blades", o.blades.value, 0.05f, 0.0, 16.0, "%.0f", w);
            if (ev.changed) o.blades.value = static_cast<int>(std::lround(ev.value));
            return ev.changed;
        });
        std::snprintf(own, sizeof(own), "%.1f deg",
                      stop ? stop->aperture_rotation_rad * 180.0 / 3.14159265358979 : 0.0);
        overrideRow("rotation", o.rotationDeg.on, own, [&](float w) {
            const auto ev =
                ui::dragNumber("##rot", o.rotationDeg.value, 0.5f, -360.0, 360.0, "%.1f deg", w);
            if (ev.changed) o.rotationDeg.value = static_cast<float>(ev.value);
            return ev.changed;
        });
        greyRow("blades close into the round stop", "on");
        ImGui::EndTable();
    }

    ImGui::SeparatorText("In front of the lens");
    if (beginRows("front")) {
        greyRow("hood", "none");
        greyRow("depth (mm)", "100");
        greyRow("clearance (deg)", "0");
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Output");
    if (beginRows("output")) {
        greyRow("output", "plate + flare");
        greyRow("separate layers", "off");
        ImGui::EndTable();
    }
}

void SystemPropertiesPanel::apertureTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& o = s.system.lens;
    auto& r = s.system.render;
    if (beginRows("set")) {
        greyRow("set to", "custom");
        ImGui::EndTable();
    }
    note(
        "Shapes the ghosts (near field) and the starburst. Iris and glass settings override the "
        "lens file in every panel; the .lens file isn't changed.");

    ImGui::SeparatorText("Iris");
    if (beginRows("iris")) {
        const LensPtr lens = cx.lens();
        const Surface* stop = lens ? stopOf(lens->authoredSystem()) : nullptr;
        char own[32];
        std::snprintf(own, sizeof(own), "%.2f", stop ? stop->aperture_curvature : 0.0f);
        overrideRow("blade curvature", o.curvature.on, own, [&](float w) {
            const auto ev =
                ui::dragNumber("##curv", o.curvature.value, 0.01f, -1.0, 1.0, "%.2f", w);
            holdDragging(s, ev.started, ev.ended || ev.typed);
            if (ev.changed) o.curvature.value = static_cast<float>(ev.value);
            return ev.changed;
        });
        greyRow("uneven blades", "0");
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Aperture reflection (the iris's own metal)");
    if (beginRows("ring")) {
        greyRow("metal", "worn blades");
        greyRow("metal wear", "1");
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Glass");
    if (beginRows("glass")) {
        rowLabel("front texture", "A greyscale image on the front glass: dust, marks, smears");
        if (ImGui::Checkbox("##tex", &o.texture) && o.texture && o.texturePath.empty())
            o.texture = false;  // nothing to show without a file
        ImGui::SameLine();
        const std::string name = o.texturePath.empty()
                                     ? std::string("no image")
                                     : std::filesystem::path(o.texturePath).filename().string();
        ImGui::TextUnformatted(name.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Choose...")) {
            if (auto p = ui::openFileDialog("Image", "png,jpg,jpeg,tga,bmp")) {
                o.texturePath = p->string();
                o.texture = true;
            }
        }
        if (o.texture) {
            ImGui::SameLine();
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kOverrideTag), "overrides lens");
        }
        numberRow(s, "texture size (mm)", o.textureSemiDiameterMm, 0.0f, 50.0f, "%.1f",
                  "Half the image's width on the glass; 0 = the front glass's clear radius");
        for (const char* k : {"dust", "scratches", "smear", "hairs", "onion rings"})
            greyRow(k, "0");
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Diffraction in the ghosts");
    if (beginRows("hurb")) {
        rowLabel("edge diffraction",
                 "Ghost light bent at the iris and other edges (HURB); slower, softer edges");
        ImGui::Checkbox("##hurb", &r.hurb);
        ImGui::SameLine();
        int kick = static_cast<int>(r.hurbKick);
        static const char* const kKicks[] = {"lorentzian", "gaussian"};
        ImGui::BeginDisabled(!r.hurb);
        if (combo("##kick", kick, kKicks, 2))
            r.hurbKick = static_cast<design::HurbKickChoice>(kick);
        ImGui::EndDisabled();
        greyRow("ringing", "1");
        ImGui::EndTable();
    }
}

void SystemPropertiesPanel::sourceScatterTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& r = s.system.render;
    note("The light's own halo. On / off and gain: the GhostLight tab.");
    ImGui::SeparatorText("Veil");
    if (beginRows("veil")) {
        ImGui::BeginDisabled(!r.veil.on);
        numberRow(s, "spread", r.veilSpread, 0.01f, 1.0f, "%.3f");
        numberRow(s, "falloff", r.veilFalloff, 1.0f, 3.0f, "%.2f");
        ImGui::EndDisabled();
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Starburst");
    if (beginRows("starburst")) {
        ImGui::BeginDisabled(!r.starburst.on);
        rowLabel("engine", "Sprite: quick. MDFT: exact, no flicker as the light moves.");
        int engine = static_cast<int>(r.starburstEngine);
        static const char* const kEngines[] = {"sprite", "MDFT"};
        if (combo("##engine", engine, kEngines, 2))
            r.starburstEngine = static_cast<design::StarburstEngineChoice>(engine);
        numberRow(s, "scale trim", r.starburstScaleTrim, 1.0f, 50.0f, "%.1f");
        intRow(s, "wavelengths", r.starburstSpectral, 0, 64, "0 = the render's own");
        rowLabel("grid");
        int grid = r.starburstGrid == 512    ? 0
                   : r.starburstGrid == 2048 ? 2
                   : r.starburstGrid == 4096 ? 3
                                             : 1;
        static const char* const kGrids[] = {"512", "1024", "2048", "4096"};
        if (combo("##grid", grid, kGrids, 4)) r.starburstGrid = 512 << grid;
        ImGui::EndDisabled();
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Starburst obstacles");
    if (beginRows("obstacles")) {
        for (const char* k : {"dust", "scratches", "smear", "hairs", "strokes", "crack"})
            greyRow(k, "0");
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Glass marks");
    if (beginRows("marks")) {
        greyRow("marks", "1500");
        greyRow("streak length (%)", "7.5");
        greyRow("mark width (um)", "2");
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Pixel diffraction (grid flare)");
    if (beginRows("pixels")) {
        greyRow("pixel pitch (um)", "5.98");
        greyRow("microlens depth (waves)", "1.15");
        greyRow("photodiode fill", "0.62");
        ImGui::EndTable();
    }
}

void SystemPropertiesPanel::edgeFlareTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& r = s.system.render;
    note(
        "Light scraping the film gate's edges: the core's gate pass. On / off and gain: the "
        "GhostLight tab. It shows when the light sits just outside the frame.");
    ImGui::SeparatorText("Gate");
    if (beginRows("gate")) {
        ImGui::BeginDisabled(!r.edge.on);
        numberRow(s, "standoff (mm)", r.gateStandoffMm, 0.0f, 20.0f, "%.1f",
                  "How far in front of the sensor the gate's edges sit");
        numberRow(s, "roughness (rad)", r.gateRoughnessRad, 0.0f, 0.5f, "%.3f");
        rowLabel("lobe");
        int lobe = static_cast<int>(r.gateLobe);
        static const char* const kLobes[] = {"grooved", "smooth (Cauchy)"};
        if (combo("##lobe", lobe, kLobes, 2))
            r.gateLobe = static_cast<design::GateLobeChoice>(lobe);
        ImGui::BeginDisabled(r.gateLobe != design::GateLobeChoice::Grooved);
        numberRow(s, "groove spread", r.gateGrooveAniso, 0.0f, 1.0f, "%.2f");
        numberRow(s, "groove direction (deg)", r.gateGrooveAngleDeg, -90.0f, 90.0f, "%.0f");
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Walls");
    if (beginRows("walls")) {
        greyRow("finish", "satin black");
        greyRow("texture", "3");
        greyRow("cool / warm", "0");
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Camera body");
    if (beginRows("body")) {
        greyRow("shutter frame", "on");
        greyRow("mount to sensor (mm)", "18");
        greyRow("throat width (mm)", "41");
        ImGui::EndTable();
    }
}

void SystemPropertiesPanel::barrelTab(PanelContext& cx) {
    (void)cx;
    note("The lens's own metal and the front glass's edge. Not in this engine.");
    ImGui::SeparatorText("Barrel loops");
    if (beginRows("loops")) {
        greyRow("metal", "front bezel");
        greyRow("satin (um)", "0.4");
        greyRow("tool marks (um)", "1.8");
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Lip Ring");
    if (beginRows("lip")) {
        greyRow("lip size", "0.83");
        ImGui::EndTable();
    }
    ImGui::SeparatorText("Soviet ring");
    if (beginRows("soviet")) {
        greyRow("bevel", "ground (smooth ring)");
        greyRow("ring size (deg)", "44");
        ImGui::EndTable();
    }
}

void SystemPropertiesPanel::matteBoxTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& m = s.system.render.matteBox;
    note(
        "Flags in front of the lens. In this engine they block light (for every flare type); "
        "they don't flare themselves.");
    if (beginRows("box")) {
        rowLabel("matte box");
        ImGui::Checkbox("##on", &m.on);
        ImGui::BeginDisabled(!m.on);
        numberRow(s, "depth (mm)", m.depthMm, 10.0f, 300.0f, "%.0f",
                  "From the front glass to the flags");
        numberRow(s, "top (mm)", m.topMm, 1.0f, 100.0f, "%.1f", "From the axis to the top flag");
        numberRow(s, "bottom (mm)", m.bottomMm, 1.0f, 100.0f, "%.1f");
        numberRow(s, "left (mm)", m.leftMm, 1.0f, 100.0f, "%.1f");
        numberRow(s, "right (mm)", m.rightMm, 1.0f, 100.0f, "%.1f");
        ImGui::EndDisabled();
        greyRow("walls", "matte box");
        greyRow("wall angle (deg)", "8");
        greyRow("finish", "flocked black");
        ImGui::EndTable();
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

void SystemPropertiesPanel::qualityTab(PanelContext& cx) {
    auto& s = cx.session();
    auto& q = s.system.render.quality;
    if (beginRows("quality")) {
        rowLabel("preset", "The settled frame. Previews while dragging adapt on their own.");
        int preset = static_cast<int>(q.preset);
        static const char* const kPresets[] = {"draft", "mid", "high", "custom"};
        if (combo("##preset", preset, kPresets, 4))
            q.preset = static_cast<design::QualityPreset>(preset);
        const design::FlareQuality now = design::settledQuality(q, 960);
        const bool custom = q.preset == design::QualityPreset::Custom;
        ImGui::BeginDisabled(!custom);
        int grid = custom ? q.rayGrid : now.rayGrid;
        int spectral = custom ? q.spectralSamples : now.spectralSamples;
        int width = custom ? q.width : 0;
        if (intRow(s, "rays", grid, 16, 2048, "Rays across the pupil")) q.rayGrid = grid;
        if (intRow(s, "wavelengths", spectral, 1, 32)) q.spectralSamples = spectral;
        if (intRow(s, "width (px)", width, 0, design::kSettledMaxWidth, "0 = the viewer's size"))
            q.width = width;
        ImGui::EndDisabled();
        rowLabel("render on");
#if GL_HAVE_CUDA
        ImGui::TextUnformatted("GPU (CUDA)");
#else
        ImGui::TextDisabled("no GPU in this build");
#endif
        greyRow("CPU", "off");
        greyRow("colour space", "ACEScg");
        greyRow("ghost paths", "all");
        ImGui::EndTable();
    }
    if (q.preset != design::QualityPreset::Custom)
        note(
            "Draft, mid and high scale the rays and wavelengths with the viewer's size; mid is "
            "the default. Custom uses the numbers as given.");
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
