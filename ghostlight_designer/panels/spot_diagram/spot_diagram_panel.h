#pragma once

#include "gl/ui/panel.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gl::panels {

// Spot diagrams at System Properties' fields and wavelengths.
class SpotDiagramPanel final : public Panel {
public:
    const char* title() const override { return "Spot Diagram"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;

private:
    struct JobKey {
        std::uint64_t revision = 0;
        design::AnalysisSettings analysis;
        bool operator==(const JobKey&) const = default;
    };
    JobGate<JobKey> jobGate_;
};

// The job's result, ready to plot: points in um about each field's centroid,
// grouped by wavelength (one list per entry of `wavelengthsNm`).
struct SpotPlotData {
    struct Field {
        std::string title;  // "7 deg: 14 um"
        int raysPassed = 0;
        int raysTotal = 0;
        std::vector<std::vector<float>> xs;
        std::vector<std::vector<float>> ys;
    };
    std::vector<float> wavelengthsNm;
    std::vector<Field> fields;
};

}  // namespace gl::panels
