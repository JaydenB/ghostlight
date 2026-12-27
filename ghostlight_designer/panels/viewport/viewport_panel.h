#pragma once

#include "gl/design/lens_shape.h"
#include "gl/design/viewport_rays.h"
#include "gl/ui/panel.h"

#include <imgui.h>

#include <string>
#include <vector>

namespace gl::panels {

// The job's result: the lens's shape and rays, ready to draw.
struct ViewportData {
    std::uint64_t revision = 0;
    design::SectionPlane plane = design::SectionPlane::YZ;
    design::LensSection section;
    design::ViewportRays rays;
    bool ghostRays = false;         // the rays are the picked ghost's
    std::vector<double> fieldsDeg;  // the imaging fans' fields, in the section plane
    std::string rayNote;            // why there are no rays, if there aren't
    std::string ghostLabel;         // "3-8"
    // Info line.
    double focalX = 0.0, focalY = 0.0, fNumber = 0.0, backFocus = 0.0;
    int stopElement = -1;  // elements before it are the front group
    float formatHalfW = 0.0f, formatHalfH = 0.0f;
};

// The lens in section (ImPlot, a y-z or x-z cut, pan and zoom), with imaging
// rays or the picked ghost's bounce. Picks lenses and faces, and follows the
// selection in the Optical Design Editor.
class ViewportPanel final : public Panel {
public:
    const char* title() const override { return "Section"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;

private:
    enum class Pick { Lens, Surface };

    void toolbar(PanelContext& cx);
    void drawSection(PanelContext& cx, const ViewportData& d);
    void infoLine(PanelContext& cx, const ViewportData* d);
    // Hover and clicks on the plot: select on a click, the menu on a right
    // click. `hit` is what is under the mouse.
    void handlePick(PanelContext& cx, const design::ShapeHit& hit, bool hovered);
    void contextMenu(PanelContext& cx);
    design::ShapeHit asPick(const design::ShapeHit& hit) const;

    // What the job reads.
    struct JobKey {
        std::uint64_t revision = 0;
        design::SectionPlane plane = design::SectionPlane::YZ;
        bool ghostRays = false;
        float formatW = 0.0f, formatH = 0.0f;
        design::AnalysisSettings analysis;
        design::GhostId picked;  // these four only matter for ghost rays
        float lightX = 0.0f, lightY = 0.0f;
        std::shared_ptr<const design::FlareContext> flare;
        bool operator==(const JobKey&) const = default;
    };
    JobGate<JobKey> jobGate_;

    design::SectionPlane plane_ = design::SectionPlane::YZ;
    bool ghostRays_ = false;  // show the picked ghost instead of imaging rays
    Pick pick_ = Pick::Surface;
    bool fit_ = true;  // fit the view to the lens on the next frame
    int fitFrames_ = 0;
    std::uint64_t fittedRevision_ = 0;
    std::string fittedPath_;
    design::ShapeHit hover_;
    design::ShapeHit menuHit_;
    ImVec2 pressPos_{};
    bool pressed_ = false;
    bool rightPressed_ = false;
};

}  // namespace gl::panels
