#pragma once

#include "ghost_overlay.h"

#include "gl/ui/panel.h"

#include <imgui.h>

namespace gl::panels {

// The flare viewer: the rendered picture, the light handle, the picked ghost's
// ring and size handle, and their drags.
class SourceFlarePanel final : public Panel {
public:
    const char* title() const override { return "Source Flare"; }
    Job job(const JobInputs& in) const override;
    void draw(PanelContext& cx) override;

private:
    enum class Drag { None, Light, Ghost, Size };

    // The picked ghost as drawn while it is dragged (see picked()).
    mutable OverlayGhost dragged_;

    // What the overlay job reads.
    struct OverlayKey {
        std::uint64_t revision = 0;
        float lightX = 0.0f, lightY = 0.0f;
        design::GhostId picked;
        design::SourceSpec source;
        std::shared_ptr<const design::FlareContext> flare;
        bool operator==(const OverlayKey&) const = default;
    };
    JobGate<OverlayKey> jobGate_;

    // Screen mapping for the picture rectangle.
    struct View {
        ImVec2 origin;
        ImVec2 size;
        float halfW = 18.0f;
        float halfH = 10.125f;
        ImVec2 toScreen(float xMm, float yMm) const;
        ImVec2 toMm(ImVec2 screen) const;
        ImVec2 mmPerPixel() const;
    };

    void drawToolbar(PanelContext& cx);
    void drawPicture(PanelContext& cx, const View& v);
    void drawOverlay(PanelContext& cx, const View& v);
    void handleMouse(PanelContext& cx, const View& v);
    void drawStatus(PanelContext& cx);

    const OverlayGhost* picked(PanelContext& cx) const;
    const OverlayGhost* ghostAt(PanelContext& cx, const View& v, ImVec2 mouse) const;

    Drag drag_ = Drag::None;
    bool solving_ = false;  // a ghost drag has started on the solver
    ImVec2 pressMm_{};      // where the press landed, mm
};

}  // namespace gl::panels
