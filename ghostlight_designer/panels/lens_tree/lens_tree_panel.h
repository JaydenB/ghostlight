#pragma once

#include "gl/ui/panel.h"

#include <string>
#include <vector>

namespace gl::panels {

// Milestone 1 slice of the Optical Design Editor: the lens as a tree, with
// radius and gap as drag fields (typing and maths too), and lens locks for
// the ghost solver.
class LensTreePanel final : public Panel {
public:
    const char* title() const override { return "Optical Design Editor"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;

private:
    void drawElement(PanelContext& cx, int element, const std::vector<float>& ghostLight);
    void drawSurface(PanelContext& cx, int surface, const std::vector<float>& ghostLight);
    void numberCell(PanelContext& cx, const char* id, int kind, const std::string& surfaceId,
                    double value, float speed, double min, const char* format, const char* label);

    int expandAll_ = 0;  // 1 = open every node next frame, -1 = close
};

// The job's result: how much ghost light each surface makes, 0..1 (sqrt of
// its share, as the mockup), indexed like OpticalSystem::surfaces.
struct LensTreeData {
    std::vector<float> ghostLight;
};

}  // namespace gl::panels
