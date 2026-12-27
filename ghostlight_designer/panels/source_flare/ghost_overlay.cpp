#include "ghost_overlay.h"

#include "gl/design/flare_settings.h"
#include "optical_system.h"

namespace gl::panels {

GhostOverlay computeGhostOverlay(const JobInputs& in) {
    GhostOverlay out;
    if (!in.lens || !in.flare || in.flare->lensPath != in.lens->path.string()) return out;
    const OpticalSystem& sys = *in.lens->system;
    const auto& s = in.session;
    out.frameX = s.lightX;
    out.frameY = s.lightY;
    out.halfW = in.flare->halfW;
    out.halfH = in.flare->halfH;

    const auto probe =
        design::aimProbe(sys, in.flare->calibration, {s.lightX, s.lightY, out.halfW, out.halfH});
    if (!probe) return out;
    out.lightX = probe->lightX;
    out.lightY = probe->lightY;

    // The brightest ghosts by the last survey, plus the picked one.
    auto add = [&](int a, int b, float brightness) {
        if (a < 0 || b <= a) return;
        for (const auto& g : out.ghosts)
            if (g.id.surfA == sys.surface_ids[a] && g.id.surfB == sys.surface_ids[b]) return;
        OverlayGhost g;
        g.id = {sys.surface_ids[a], sys.surface_ids[b]};
        g.label = design::ghostLabel(a, b);
        g.footprint = design::measureGhostBundle(sys, probe->angleX, probe->angleY, a, b);
        g.brightness = brightness;
        out.ghosts.push_back(std::move(g));
    };
    int n = 0;
    for (const auto& r : in.flare->ghosts) {
        if (n++ >= kOverlayGhosts) break;
        add(in.lens->surfaceIndex(r.idA), in.lens->surfaceIndex(r.idB), r.brightness);
    }
    if (!s.picked.empty()) {
        float brightness = 0.0f;
        for (const auto& r : in.flare->ghosts)
            if (r.idA == s.picked.surfA && r.idB == s.picked.surfB) brightness = r.brightness;
        add(in.lens->surfaceIndex(s.picked.surfA), in.lens->surfaceIndex(s.picked.surfB),
            brightness);
    }

    // The light's shape, placed as the renderer places its samples.
    out.outline = design::sourceOutlineOnScreen(sys, in.flare->calibration, s.system.render.source,
                                                s.lightX, s.lightY, out.halfW, out.halfH);
    out.ok = true;
    return out;
}

}  // namespace gl::panels
