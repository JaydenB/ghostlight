#include "source_flare_panel.h"

#include "gl/ui/colors.h"
#include "gl/ui/commands.h"
#include "gl/ui/drag_number.h"
#include "gl/ui/services.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace gl::panels {

namespace {

constexpr float kLightRadius = 9.0f;    // handle size, before display scaling
constexpr float kHandleSize = 7.0f;     // half-size of the ghost size handle
constexpr float kGhostMarginMm = 0.3f;  // pick slack around a ghost, as the mockup
constexpr float kDragStartMm = 0.35f;   // a ghost drag starts after this much motion (mockup)
constexpr float kLightMin = -0.5f;      // how far outside the frame the light may go
constexpr float kLightMax = 1.5f;

float scale() {
    return ImGui::GetStyle().FontScaleDpi;
}

// Largest rect of `aspect` that fits in `avail`, centred.
void fit(ImVec2 avail, float aspect, ImVec2& offset, ImVec2& size) {
    size = avail;
    if (avail.x / std::max(avail.y, 1.0f) > aspect) {
        size.x = avail.y * aspect;
    } else {
        size.y = avail.x / aspect;
    }
    offset = ImVec2((avail.x - size.x) * 0.5f, (avail.y - size.y) * 0.5f);
}

ImVec2 lightOnScreen(const design::Session& s, ImVec2 origin, ImVec2 size) {
    return ImVec2(origin.x + s.lightX * size.x, origin.y + s.lightY * size.y);
}

bool commandEnabled(PanelContext& cx, const char* id) {
    const Command* c = cx.commands().find(id);
    return c && (!c->enabled || c->enabled());
}

// A toolbar button that stays lit while `on`.
bool toggleButton(const char* label, bool on) {
    if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
    const bool clicked = ImGui::Button(label);
    if (on) ImGui::PopStyleColor();
    return clicked;
}

// A dashed closed polygon.
void dashedLoop(ImDrawList* dl, const std::vector<ImVec2>& pts, ImU32 col, float thickness,
                float dash) {
    for (size_t i = 0; i < pts.size(); ++i) {
        const ImVec2 a = pts[i], b = pts[(i + 1) % pts.size()];
        const float len = std::hypot(b.x - a.x, b.y - a.y);
        for (float t = 0.0f; t < len; t += 2.0f * dash) {
            const float t1 = std::min(t + dash, len);
            dl->AddLine(ImVec2(a.x + (b.x - a.x) * t / len, a.y + (b.y - a.y) * t / len),
                        ImVec2(a.x + (b.x - a.x) * t1 / len, a.y + (b.y - a.y) * t1 / len), col,
                        thickness);
        }
    }
}

bool near(ImVec2 a, ImVec2 b, float r) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy <= r * r;
}

}  // namespace

ImVec2 SourceFlarePanel::View::toScreen(float xMm, float yMm) const {
    return ImVec2(origin.x + (xMm / (2.0f * halfW) + 0.5f) * size.x,
                  origin.y + (yMm / (2.0f * halfH) + 0.5f) * size.y);
}

ImVec2 SourceFlarePanel::View::toMm(ImVec2 screen) const {
    const ImVec2 mm = mmPerPixel();
    return ImVec2((screen.x - origin.x) * mm.x - halfW, (screen.y - origin.y) * mm.y - halfH);
}

ImVec2 SourceFlarePanel::View::mmPerPixel() const {
    return ImVec2(2.0f * halfW / std::max(size.x, 1.0f), 2.0f * halfH / std::max(size.y, 1.0f));
}

Job SourceFlarePanel::job(const JobInputs& in) const {
    const auto& s = in.session;
    const OverlayKey key{in.lens ? in.lens->revision : 0, s.lightX, s.lightY, s.picked,
                         s.system.render.source,          in.flare};
    if (!jobGate_.changed(key)) return {};
    return [in]() -> std::any { return computeGhostOverlay(in); };
}

const OverlayGhost* SourceFlarePanel::picked(PanelContext& cx) const {
    const auto* ov = cx.resultAs<GhostOverlay>();
    const auto& id = cx.session().picked;
    if (!ov || id.empty()) return nullptr;
    for (const auto& g : ov->ghosts) {
        if (!(g.id == id) || !g.footprint.valid) continue;
        // While it is dragged, the solver's measure of each update is newer
        // than the overlay job's, so the ring and handle keep up with it.
        const GhostDragState& drag = cx.services().ghostDrag();
        if (solving_ && drag.active && drag.footprint.valid) {
            dragged_ = g;
            dragged_.footprint = drag.footprint;
            return &dragged_;
        }
        return &g;
    }
    return nullptr;
}

// The ghost under the mouse; where several overlap, the most concentrated
// (brightness over area), as the mockup does.
const OverlayGhost* SourceFlarePanel::ghostAt(PanelContext& cx, const View& v, ImVec2 mouse) const {
    const auto* ov = cx.resultAs<GhostOverlay>();
    if (!ov || !ov->ok) return nullptr;
    const ImVec2 mm = v.mmPerPixel();
    const float mx = (mouse.x - v.origin.x) * mm.x - v.halfW;
    const float my = (mouse.y - v.origin.y) * mm.y - v.halfH;
    const OverlayGhost* best = nullptr;
    float bestScore = -1.0f;
    for (const auto& g : ov->ghosts) {
        const auto& f = g.footprint;
        if (!f.valid) continue;
        const float dx = (mx - f.cx) / (f.halfX + kGhostMarginMm);
        const float dy = (my - f.cy) / (f.halfY + kGhostMarginMm);
        if (dx * dx + dy * dy > 1.0f) continue;
        const float score = (g.brightness + 1e-6f) / (f.halfX * f.halfY);
        if (score > bestScore) {
            bestScore = score;
            best = &g;
        }
    }
    return best;
}

void SourceFlarePanel::draw(PanelContext& cx) {
    drawToolbar(cx);

    const float statusHeight = ImGui::GetFrameHeightWithSpacing();
    ImVec2 avail = ImGui::GetContentRegionAvail();
    avail.y = std::max(avail.y - statusHeight, 32.0f);
    const FlareImage& img = cx.services().flare();

    // Fit to the format's exact aspect, not the rendered frame's rounded one:
    // the settled size follows this rect, so a rounded aspect would chase itself.
    ImVec2 offset;
    View v;
    v.halfW = cx.session().formatWidthMm() * 0.5f;
    v.halfH = cx.session().formatHeightMm() * 0.5f;
    fit(avail, v.halfW / v.halfH * std::max(img.squeeze, 0.01f), offset, v.size);
    const ImVec2 area = ImGui::GetCursorScreenPos();
    v.origin = ImVec2(area.x + offset.x, area.y + offset.y);

    // Settled frames are rendered at the picture's size in real pixels.
    const float fb = ImGui::GetIO().DisplayFramebufferScale.x;
    cx.services().setViewerPixels(static_cast<int>(v.size.x * fb / std::max(img.squeeze, 0.01f)),
                                  static_cast<int>(v.size.y * fb));

    drawPicture(cx, v);
    drawOverlay(cx, v);
    // Named spots for --script.
    cx.markRegion("picture", v.origin.x, v.origin.y, v.size.x, v.size.y);
    const ImVec2 light = lightOnScreen(cx.session(), v.origin, v.size);
    cx.markRegion("light", light.x - 1, light.y - 1, 2, 2);
    if (const auto* g = picked(cx)) {
        const ImVec2 c = v.toScreen(g->footprint.cx, g->footprint.cy);
        cx.markRegion("picked_ghost", c.x - 1, c.y - 1, 2, 2);
        const ImVec2 h = v.toScreen(g->footprint.cx + g->footprint.halfX, g->footprint.cy);
        cx.markRegion("size_handle", h.x - 1, h.y - 1, 2, 2);
    }
    handleMouse(cx, v);
    ImGui::SetCursorScreenPos(ImVec2(area.x, area.y + avail.y + ImGui::GetStyle().ItemSpacing.y));
    drawStatus(cx);
}

void SourceFlarePanel::drawToolbar(PanelContext& cx) {
    using design::FlareLayer;
    auto& s = cx.session();
    const FlareImage& img = cx.services().flare();

    // Layers: what the picture shows. Switching never re-renders. A pass
    // that is off has no layer, so no button.
    struct LayerButton {
        const char* label;
        const char* name;
        FlareLayer layer;
        bool shown;
    };
    const LayerButton layers[] = {
        {"rgba", "all", FlareLayer::All, true},
        {"ghosts", "ghosts", FlareLayer::Ghosts, true},
        {"starburst", "starburst", FlareLayer::Starburst, s.passes().starburst},
        {"veil", "veil", FlareLayer::Veil, s.passes().veil},
        {"gate", "gate", FlareLayer::Gate, s.passes().gate},
    };
    FlareLayer current = s.view.layer;
    for (const auto& b : layers)
        if (b.layer == current && !b.shown) current = FlareLayer::All;
    for (const auto& b : layers) {
        if (!b.shown) continue;
        if (toggleButton(b.label, current == b.layer))
            cx.commands().run("view.layer", {{"layer", b.name}});
        ImGui::SameLine();
    }

    // Passes beside the ghosts. Off ones are never rendered.
    if (ImGui::Button("Passes")) ImGui::OpenPopup("passes");
    ImGui::SetItemTooltip("Starburst, veil and gate. Their settings come in a later milestone.");
    if (ImGui::BeginPopup("passes")) {
        const std::pair<const char*, bool> passes[] = {{"starburst", s.passes().starburst},
                                                       {"veil", s.passes().veil},
                                                       {"gate", s.passes().gate}};
        for (const auto& [name, on] : passes) {
            bool v = on;
            if (ImGui::Checkbox(name, &v))
                cx.commands().run("view.pass", {{"pass", name}, {"on", v}});
        }
        ImGui::EndPopup();
    }
    ImGui::SameLine();
    cx.markRegion("passes", ImGui::GetItemRectMin().x, ImGui::GetItemRectMin().y,
                  ImGui::GetItemRectSize().x, ImGui::GetItemRectSize().y);

    // Gain on top of auto exposure, in the old Designer's range and steps.
    ImGui::TextUnformatted("gain");
    ImGui::SameLine();
    const auto ev =
        ui::dragNumber("##gain", s.gainStops, 0.05f, -20.0, 90.0, "%+.1f st", 80.0f * scale());
    if (ev.changed) {
        // Drags snap to half stops; typed values are kept as typed.
        const double v = ev.typed ? ev.value : std::round(ev.value * 2.0) / 2.0;
        cx.commands().run("view.gain", {{"stops", v}});
    }
    ImGui::SetItemTooltip("Stops on top of auto exposure (%+.1f). Drag, or Ctrl-click to type.",
                          img.autoStops);
    ImGui::SameLine();
    ImGui::BeginDisabled(!commandEnabled(cx, "view.autoExpose"));
    if (ImGui::Button("Auto")) cx.commands().run("view.autoExpose");
    ImGui::SetItemTooltip("Meter this frame again (never the starburst) and clear the gain");
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Reset")) cx.commands().run("view.resetExposure");
    ImGui::SetItemTooltip("Back to auto exposure");
    ImGui::SameLine();
    if (img.hdrAvailable) {
        if (toggleButton("HDR", img.hdr)) cx.commands().run("view.hdr");
        if (img.hdr)
            ImGui::SetItemTooltip("Highlights up to %.1fx SDR white, what the display can do now",
                                  img.hdrPeakNits / 100.0f);
        else
            ImGui::SetItemTooltip("Show highlights brighter than SDR white");
        ImGui::SameLine();
    }

    ImGui::BeginDisabled(!commandEnabled(cx, "edit.undo"));
    if (ImGui::Button("Undo")) cx.commands().run("edit.undo");
    ImGui::EndDisabled();

    // Show all ghosts, at the right, when any are Solo or Off.
    if (commandEnabled(cx, "ghost.showAll")) {
        const char* label = "Show all ghosts";
        const float w = ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.0f;
        ImGui::SameLine(
            std::max(ImGui::GetContentRegionMax().x - w, ImGui::GetCursorPosX() + 8.0f));
        if (ImGui::Button(label)) cx.commands().run("ghost.showAll");
    }
}

void SourceFlarePanel::drawPicture(PanelContext& cx, const View& v) {
    const FlareImage& img = cx.services().flare();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 end(v.origin.x + v.size.x, v.origin.y + v.size.y);
    dl->AddRectFilled(v.origin, end, colors::kViewerBackground);
    if (img.texture) {
        dl->AddImage(static_cast<ImTextureID>(static_cast<std::uintptr_t>(img.texture)), v.origin,
                     end);
    }
    dl->AddRect(v.origin, end, colors::kFormatEdge);
    if (!img.message.empty()) {
        const float wrap = v.size.x - 20.0f;
        const ImVec2 t = ImGui::CalcTextSize(img.message.c_str(), nullptr, false, wrap);
        dl->AddText(
            nullptr, 0.0f,
            ImVec2(v.origin.x + (v.size.x - t.x) * 0.5f, v.origin.y + (v.size.y - t.y) * 0.5f),
            ImGui::GetColorU32(ImGuiCol_Text), img.message.c_str(), nullptr, wrap);
    }
}

void SourceFlarePanel::drawOverlay(PanelContext& cx, const View& v) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(v.origin, ImVec2(v.origin.x + v.size.x, v.origin.y + v.size.y), true);
    const float px = scale();

    // Hovered ghost: a faint ring, so it is clear what a click would pick.
    if (drag_ == Drag::None && ImGui::IsWindowHovered()) {
        if (const auto* g = ghostAt(cx, v, ImGui::GetIO().MousePos);
            g && !(g->id == cx.session().picked)) {
            const auto& f = g->footprint;
            const ImVec2 c = v.toScreen(f.cx, f.cy);
            const ImVec2 mm = v.mmPerPixel();
            dl->AddEllipse(c, ImVec2(f.halfX / mm.x, f.halfY / mm.y), colors::kGhostHover, 0.0f, 0,
                           1.0f * px);
        }
    }
    // Picked ghost: ring (an ellipse on anamorphic lenses) and size handle.
    if (const auto* g = picked(cx)) {
        const auto& f = g->footprint;
        const ImVec2 c = v.toScreen(f.cx, f.cy);
        const ImVec2 mm = v.mmPerPixel();
        const ImVec2 r(f.halfX / mm.x + 4.0f * px, f.halfY / mm.y + 4.0f * px);
        dl->AddEllipse(c, r, colors::kGhostRing, 0.0f, 0, 1.5f * px);
        const ImVec2 h = v.toScreen(f.cx + f.halfX, f.cy);
        const float hs = kHandleSize * px;
        dl->AddRectFilled(ImVec2(h.x - hs, h.y - hs), ImVec2(h.x + hs, h.y + hs),
                          colors::kGhostRing);
    }
    // An extended light's outline.
    if (const auto* ov = cx.resultAs<GhostOverlay>(); ov && ov->ok && !ov->outline.empty() &&
                                                      ov->frameX == cx.session().lightX &&
                                                      ov->frameY == cx.session().lightY) {
        std::vector<ImVec2> pts;
        for (const auto& p : ov->outline)
            pts.emplace_back(v.origin.x + p[0] * v.size.x, v.origin.y + p[1] * v.size.y);
        dashedLoop(dl, pts, colors::kSourceOutline, 1.0f * px, 4.0f * px);
    }
    dl->PopClipRect();

    // Light handle, drawn last so it stays on top.
    const ImVec2 light = lightOnScreen(cx.session(), v.origin, v.size);
    dl->AddCircle(light, kLightRadius * px, colors::kLight, 0, 2.0f * px);
    dl->AddCircleFilled(light, 2.5f * px, colors::kLight);
}

void SourceFlarePanel::handleMouse(PanelContext& cx, const View& v) {
    auto& s = cx.session();
    ImGui::SetCursorScreenPos(v.origin);
    ImGui::InvisibleButton("##picture", ImVec2(std::max(v.size.x, 1.0f), std::max(v.size.y, 1.0f)));
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float px = scale();
    const ImVec2 light = lightOnScreen(s, v.origin, v.size);
    const OverlayGhost* pickedGhost = picked(cx);

    // Press: size handle first, then the light, then a ghost (as the mockup).
    if (ImGui::IsItemActivated()) {
        bool onHandle = false;
        if (pickedGhost) {
            const auto& f = pickedGhost->footprint;
            onHandle = near(mouse, v.toScreen(f.cx + f.halfX, f.cy), kHandleSize * px * 1.6f);
        }
        if (onHandle) {
            drag_ = Drag::Size;
            const ImVec2 p = v.toMm(mouse);
            cx.services().beginGhostDrag(pickedGhost->id, GhostDragMode::Size, p.x, p.y);
            solving_ = true;
        } else if (near(mouse, light, kLightRadius * px * 1.8f)) {
            drag_ = Drag::Light;
            s.dragging = true;
        } else if (const auto* g = ghostAt(cx, v, mouse)) {
            s.picked = g->id;
            drag_ = Drag::Ghost;
            pressMm_ = v.toMm(mouse);
        } else {
            s.picked = {};
        }
    }
    if (drag_ == Drag::Light && ImGui::IsItemActive()) {
        s.lightX = std::clamp((mouse.x - v.origin.x) / v.size.x, kLightMin, kLightMax);
        s.lightY = std::clamp((mouse.y - v.origin.y) / v.size.y, kLightMin, kLightMax);
    }
    if (drag_ == Drag::Ghost && ImGui::IsItemActive() && !solving_) {
        const ImVec2 p = v.toMm(mouse);
        if (std::hypot(p.x - pressMm_.x, p.y - pressMm_.y) > kDragStartMm) {
            cx.services().beginGhostDrag(s.picked, GhostDragMode::Move, pressMm_.x, pressMm_.y);
            solving_ = true;
        }
    }
    if (solving_ && ImGui::IsItemActive()) {
        const ImVec2 p = v.toMm(mouse);
        cx.services().moveGhostDrag(p.x, p.y);
    }
    if (ImGui::IsItemDeactivated() && drag_ != Drag::None) {
        if (solving_) cx.services().endGhostDrag();
        solving_ = false;
        drag_ = Drag::None;
        s.dragging = false;
    }
    if (ImGui::IsItemHovered() && drag_ == Drag::None &&
        (near(mouse, light, kLightRadius * px * 1.8f) || ghostAt(cx, v, mouse)))
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
}

void SourceFlarePanel::drawStatus(PanelContext& cx) {
    const auto& s = cx.session();
    const FlareImage& img = cx.services().flare();
    const GhostDragState& drag = cx.services().ghostDrag();
    if (drag.active && !drag.message.empty()) {
        ImGui::TextUnformatted(drag.message.c_str());
    } else if (drag.active && drag.outOfReach) {
        ImGui::TextUnformatted("That is as close as this glass can get");
    } else if (const auto* g = picked(cx)) {
        const auto& f = g->footprint;
        if (std::abs(f.halfX / f.halfY - 1.0f) > 0.05f) {
            ImGui::Text("Ghost %s, %.1f x %.1f mm", g->label.c_str(), 2 * f.halfX, 2 * f.halfY);
        } else {
            ImGui::Text("Ghost %s, radius %.1f mm", g->label.c_str(), 0.5f * (f.halfX + f.halfY));
        }
    } else {
        // Centred coordinates: 0,0 is the middle of the frame, +y is up.
        ImGui::Text("Light at %.2f, %.2f", (s.lightX - 0.5f) * 2.0f, (0.5f - s.lightY) * 2.0f);
    }
    if (img.width > 0) {
        char info[160];
        if (img.chunks > 1 && img.chunk < img.chunks) {
            std::snprintf(info, sizeof(info), "rendering %d/%d, %dx%d", img.chunk, img.chunks,
                          img.width, img.height);
        } else if (drag.active && drag.updates > 0) {
            std::snprintf(info, sizeof(info), "%s %dx%d, %.0f ms, solve %.1f ms",
                          img.preview ? "preview" : "settled", img.width, img.height, img.renderMs,
                          drag.solveMs);
        } else {
            std::snprintf(info, sizeof(info), "%s %dx%d, %.0f ms, exposure %+.1f",
                          img.preview ? "preview" : "settled", img.width, img.height, img.renderMs,
                          img.exposureStops);
        }
        const float w = ImGui::CalcTextSize(info).x;
        ImGui::SameLine(std::max(ImGui::GetContentRegionMax().x - w, 200.0f));
        ImGui::TextDisabled("%s", info);
        if (!img.viewName.empty()) ImGui::SetItemTooltip("%s", img.viewName.c_str());
    }
}

}  // namespace gl::panels
