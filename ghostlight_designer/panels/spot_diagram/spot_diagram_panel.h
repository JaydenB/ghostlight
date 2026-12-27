#pragma once

#include "gl/ui/panel.h"

#include <array>
#include <string>
#include <vector>

namespace gl::panels {

// The one chart panel in milestone 1: spot diagrams at 0, 7 and 14 degrees.
class SpotDiagramPanel final : public Panel {
public:
    const char* title() const override { return "Spot Diagram"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;
};

// The job's result, ready to plot: points in um about each field's centroid,
// grouped by wavelength (F, d, C).
struct SpotPlotData {
    struct Field {
        std::string title;  // "7 deg: 14 um"
        int raysPassed = 0;
        int raysTotal = 0;
        std::array<std::vector<float>, 3> xs;
        std::array<std::vector<float>, 3> ys;
    };
    std::vector<Field> fields;
};

}  // namespace gl::panels
