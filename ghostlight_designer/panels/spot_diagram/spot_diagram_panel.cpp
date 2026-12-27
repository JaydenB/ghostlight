#include "spot_diagram_panel.h"

#include "gl/design/spot.h"
#include "gl/design/viewport_rays.h"
#include "gl/ui/colors.h"

#include <imgui.h>
#include <implot.h>

#include <cstdio>

namespace gl::panels {

Job SpotDiagramPanel::job(const JobInputs& in) const {
    if (!in.lens || !jobGate_.changed({in.lens->revision, in.session.system.analysis})) return {};
    return [lens = in.lens, analysis = in.session.system.analysis]() -> std::any {
        design::SpotSpec spec;
        spec.wavelengthsNm = analysis.wavelengthsNm;
        spec.fieldsYDeg.clear();
        for (const auto& f : analysis.fields)
            spec.fieldsYDeg.push_back(
                static_cast<float>(design::fieldInPlane(f) * 180.0 / 3.14159265358979323846));
        SpotPlotData out;
        out.wavelengthsNm = spec.wavelengthsNm;
        const int waves = static_cast<int>(spec.wavelengthsNm.size());
        for (const auto& f : design::computeSpot(*lens->system, spec)) {
            SpotPlotData::Field p;
            p.xs.resize(waves);
            p.ys.resize(waves);
            p.raysPassed = f.raysPassed();
            p.raysTotal = f.raysTotal;
            char title[64];
            if (f.hasRms) {
                std::snprintf(title, sizeof(title), "%.3g deg: %.1f um", f.fieldYDeg,
                              f.rmsMm * 1000.0);
            } else {
                std::snprintf(title, sizeof(title), "%.3g deg: blocked", f.fieldYDeg);
            }
            p.title = title;
            for (size_t i = 0; i < f.xs.size(); ++i) {
                const int w = f.wavelength[i];
                if (w < 0 || w >= waves) continue;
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
            for (std::size_t w = 0; w < f.xs.size(); ++w) {
                if (f.xs[w].empty()) continue;
                const float nm = data->wavelengthsNm[w];
                char name[32];
                std::snprintf(name, sizeof(name), "%.0f nm##%zu", nm, w);
                ImPlotSpec spec;
                spec.Marker = ImPlotMarker_Circle;
                spec.MarkerSize = 2.5f;
                spec.LineColor = ImGui::ColorConvertU32ToFloat4(colors::wavelengthColour(nm));
                spec.MarkerFillColor = spec.LineColor;
                ImPlot::PlotScatter(name, f.xs[w].data(), f.ys[w].data(),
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
