#include "spot_diagram_panel.h"

#include "gl/design/spot.h"
#include "gl/ui/colors.h"

#include <imgui.h>
#include <implot.h>

#include <cstdio>

namespace gl::panels {

Job SpotDiagramPanel::job(const JobInputs& in) const {
    if (!in.lens) return {};
    return [lens = in.lens]() -> std::any {
        SpotPlotData out;
        for (const auto& f : design::computeSpot(*lens->system)) {
            SpotPlotData::Field p;
            p.raysPassed = f.raysPassed();
            p.raysTotal = f.raysTotal;
            char title[64];
            if (f.hasRms) {
                std::snprintf(title, sizeof(title), "%.0f deg: %.1f um", f.fieldYDeg,
                              f.rmsMm * 1000.0);
            } else {
                std::snprintf(title, sizeof(title), "%.0f deg: blocked", f.fieldYDeg);
            }
            p.title = title;
            for (size_t i = 0; i < f.xs.size(); ++i) {
                const int w = f.wavelength[i];
                if (w < 0 || w > 2) continue;
                p.xs[w].push_back(static_cast<float>((f.xs[i] - f.centroidX) * 1000.0));
                p.ys[w].push_back(static_cast<float>((f.ys[i] - f.centroidY) * 1000.0));
            }
            out.fields.push_back(std::move(p));
        }
        return out;
    };
}

void SpotDiagramPanel::draw(PanelContext& cx) {
    const auto* data = cx.resultAs<SpotPlotData>();
    if (!data || data->fields.empty()) {
        ImGui::TextDisabled(cx.lens() ? "Tracing..." : "No lens open");
        return;
    }
    static const char* kNames[3] = {"F 486 nm", "d 588 nm", "C 656 nm"};
    static const ImU32 kColours[3] = {colors::kWavelengthF, colors::kWavelengthD,
                                      colors::kWavelengthC};
    // Side by side in a wide panel, stacked in a tall one.
    const int n = static_cast<int>(data->fields.size());
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const bool stacked = avail.y > avail.x;
    if (!ImPlot::BeginSubplots("##spots", stacked ? n : 1, stacked ? 1 : n, ImVec2(-1, -1),
                               ImPlotSubplotFlags_NoTitle))
        return;
    for (const auto& f : data->fields) {
        if (ImPlot::BeginPlot(f.title.c_str(), ImVec2(),
                              ImPlotFlags_Equal | ImPlotFlags_NoLegend)) {
            ImPlot::SetupAxes("x (um)", "y (um)", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            for (int w = 0; w < 3; ++w) {
                if (f.xs[w].empty()) continue;
                ImPlotSpec spec;
                spec.Marker = ImPlotMarker_Circle;
                spec.MarkerSize = 2.5f;
                spec.LineColor = ImGui::ColorConvertU32ToFloat4(kColours[w]);
                spec.MarkerFillColor = spec.LineColor;
                ImPlot::PlotScatter(kNames[w], f.xs[w].data(), f.ys[w].data(),
                                    static_cast<int>(f.xs[w].size()), spec);
            }
            ImPlot::EndPlot();
        }
    }
    ImPlot::EndSubplots();
    if (ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        for (const auto& f : data->fields)
            ImGui::Text("%s  (%d of %d rays get through)", f.title.c_str(), f.raysPassed,
                        f.raysTotal);
        ImGui::EndTooltip();
    }
}

}  // namespace gl::panels
