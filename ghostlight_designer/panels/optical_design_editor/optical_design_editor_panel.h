#pragma once

#include "gl/ui/panel.h"

#include <optional>
#include <string>
#include <vector>

namespace gl::panels {

// The lens as a tree you edit in place: groups, lenses, their glass, surfaces,
// the iris and the sensor. Numbers drag or take typed maths; glass and
// coatings open pickers; the right-click menu and toolbar add, remove and
// move lenses and surfaces. Rows follow the old Designer's rules.
class OpticalDesignEditorPanel final : public Panel {
public:
    const char* title() const override { return "Optical Design Editor"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;

private:
    void toolbar(PanelContext& cx);
    void drawGroup(PanelContext& cx, const char* name, int from, int to);
    void drawElement(PanelContext& cx, int element);
    void drawMaterial(PanelContext& cx, int element, int index);
    void drawSurface(PanelContext& cx, int surface, bool asIris);
    void elementMenu(PanelContext& cx, int element);
    void surfaceMenu(PanelContext& cx, int surface);
    void numberCell(PanelContext& cx, const char* id, int kind, const std::string& surfaceId,
                    double value, float speed, double min, const char* format,
                    const std::string& what);
    void popups(PanelContext& cx);

    int expandAll_ = 0;  // 1 = open every node next frame, -1 = close

    // Pickers are opened from inside the table but drawn at the panel's top
    // level, so their popup IDs match.
    struct GlassTarget {
        std::string element;
        int index = 0;
        std::string current;
    };
    struct CoatingTarget {
        std::string surface;
        double clearRadius = 10.0;
    };
    std::optional<GlassTarget> openGlass_, glass_;
    std::optional<CoatingTarget> openCoating_, coating_;
    std::string renaming_;  // element id whose name is being typed
    char renameText_[128] = {};

    // nd / Vd of a Custom glass while its field is dragged; committed on release.
    std::string draftKey_;
    int draftField_ = -1;
    double draftValue_ = 0.0;

    // Ghost light per surface, from the job.
    std::vector<float> ghostLight_;
    // What the job reads: the lens revision and the ghost ranking.
    struct JobKey {
        std::uint64_t revision = 0;
        std::shared_ptr<const design::FlareContext> flare;
        bool operator==(const JobKey&) const = default;
    };
    JobGate<JobKey> jobGate_;
};

// The job's result: how much ghost light each surface makes, 0..1 (sqrt of
// its share, as the mockup), indexed like OpticalSystem::surfaces.
struct DesignEditorData {
    std::vector<float> ghostLight;
};

}  // namespace gl::panels
