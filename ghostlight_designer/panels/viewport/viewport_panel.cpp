#include "viewport_panel.h"

#include "gl/design/ghost_geometry.h"
#include "gl/design/lens_metrics.h"
#include "gl/design/lens_structure.h"
#include "gl/ui/colors.h"
#include "gl/ui/commands.h"

#include "optical_system.h"

#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace gl::panels {

namespace {

using design::Point2;
using design::Point3;
using design::SectionPlane;
using design::ShapeHit;

constexpr const char* kMenu = "viewport_menu";
constexpr float kPickPixels = 6.0f;   // how near a face the mouse must be to pick it
constexpr float kClickPixels = 4.0f;  // more movement than this is a drag, not a click

float scale() {
    return ImGui::GetStyle().FontScaleDpi;
}

bool toggleButton(const char* label, bool on) {
    if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
    const bool clicked = ImGui::Button(label);
    if (on) ImGui::PopStyleColor();
    return clicked;
}

// Names the last item for --script.
void mark(PanelContext& cx, const char* name) {
    const ImVec2 a = ImGui::GetItemRectMin(), s = ImGui::GetItemRectSize();
    cx.markRegion(name, a.x, a.y, s.x, s.y);
}

// Surfaces that bounce a solo ghost.
std::set<int> soloSurfaces(const design::Session& s, const design::LensSnapshot& lens) {
    std::set<int> out;
    for (const auto& g : s.soloGhosts) {
        out.insert(lens.surfaceIndex(g.surfA));
        out.insert(lens.surfaceIndex(g.surfB));
    }
    out.erase(-1);
    return out;
}

// How a lens or face is drawn: selected beats hovered beats solo beats plain.
struct Look {
    ImU32 fill;
    ImU32 edge;
    float edgeWidth;
};

}  // namespace

Job ViewportPanel::job(const JobInputs& in) const {
    if (!in.lens || !in.lens->elements) return {};
    // Most session changes (the light, the gain, the selection) don't change
    // what this draws; only run again when something it uses did.
    const auto& s = in.session;
    JobKey key{in.lens->revision,  plane_,           ghostRays_, s.formatWidthMm(),
               s.formatHeightMm(), s.system.analysis};
    if (ghostRays_) {
        key.picked = s.picked;
        key.lightX = s.lightX;
        key.lightY = s.lightY;
        key.flare = in.flare;
    }
    if (!jobGate_.changed(key)) return {};
    return [in, plane = plane_, ghost = ghostRays_]() -> std::any {
        ViewportData d;
        const auto& lens = *in.lens;
        const OpticalSystem& sys = *lens.system;
        const auto& elements = *lens.elements;
        const auto& s = in.session;
        d.revision = lens.revision;
        d.plane = plane;
        d.formatHalfW = s.formatWidthMm() * 0.5f;
        d.formatHalfH = s.formatHeightMm() * 0.5f;
        const double formatHalf = plane == SectionPlane::YZ ? d.formatHalfH : d.formatHalfW;

        d.section = design::buildSection(sys, elements, plane, formatHalf);

        if (ghost) {
            d.ghostRays = true;
            const int a = lens.surfaceIndex(s.picked.surfA);
            const int b = lens.surfaceIndex(s.picked.surfB);
            if (s.picked.empty() || a < 0 || b <= a) {
                d.rayNote = "Pick a ghost to see its path";
            } else if (!in.flare || in.flare->lensPath != lens.path.string()) {
                d.rayNote = "Waiting for the first frame";
            } else {
                d.ghostLabel = design::ghostLabel(a, b);
                const auto probe =
                    design::aimProbe(sys, in.flare->calibration,
                                     {s.lightX, s.lightY, in.flare->halfW, in.flare->halfH});
                if (probe)
                    d.rays = design::ghostRays(sys, probe->angleX, probe->angleY, a, b, plane, 9,
                                               s.system.analysis.primaryNm());
                else
                    d.rayNote = "No rays reach the lens from the light";
            }
        } else {
            // System Properties' fields, each in the section plane.
            std::vector<double> fields;
            for (const auto& f : s.system.analysis.fields)
                fields.push_back(design::fieldInPlane(f));
            d.rays = design::imagingRays(sys, plane, fields, s.system.analysis.wavelengthsNm);
            d.fieldsDeg.clear();
            for (const double f : fields) d.fieldsDeg.push_back(f * 180.0 / 3.14159265358979);
        }

        const auto f = design::paraxialFocalLength(sys, s.system.analysis.primaryNm());
        if (f.ok) {
            d.focalX = std::abs(f.x);
            d.focalY = std::abs(f.y);
        }
        d.fNumber = design::fNumber(sys);
        d.backFocus = design::backFocus(sys);
        for (std::size_t e = 0; e < elements.size(); ++e)
            if (elements[e].isStop) {
                d.stopElement = static_cast<int>(e);
                break;
            }
        return d;
    };
}

void ViewportPanel::draw(PanelContext& cx) {
    toolbar(cx);
    const auto* d = cx.resultAs<ViewportData>();
    const LensPtr lens = cx.lens();
    if (!lens) {
        ImGui::TextDisabled("No lens open");
        return;
    }
    // Refit when another lens opens.
    if (lens->path.string() != fittedPath_) {
        fittedPath_ = lens->path.string();
        fit_ = true;
    }
    if (!d) {
        ImGui::TextDisabled("Building...");
        return;
    }
    drawSection(cx, *d);
    contextMenu(cx);
    infoLine(cx, d);
}

void ViewportPanel::toolbar(PanelContext& cx) {
    // Rays: imaging fans, or the picked ghost's bounce.
    if (toggleButton("Imaging", !ghostRays_)) {
        ghostRays_ = false;
        cx.recompute();
    }
    mark(cx, "imaging");
    ImGui::SameLine();
    if (toggleButton("Ghost", ghostRays_)) {
        ghostRays_ = true;
        cx.recompute();
    }
    mark(cx, "ghost");
    ImGui::SetItemTooltip("The picked ghost's path instead of the imaging rays");
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    if (toggleButton("y-z", plane_ == SectionPlane::YZ)) {
        plane_ = SectionPlane::YZ;
        fit_ = true;
        cx.recompute();
    }
    mark(cx, "yz");
    ImGui::SetItemTooltip("Cut through the vertical plane");
    ImGui::SameLine();
    if (toggleButton("x-z", plane_ == SectionPlane::XZ)) {
        plane_ = SectionPlane::XZ;
        fit_ = true;
        cx.recompute();
    }
    mark(cx, "xz");
    ImGui::SetItemTooltip(
        "Cut through the horizontal plane, where an anamorphic's cylinders curve");
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    if (toggleButton("Lens", pick_ == Pick::Lens)) pick_ = Pick::Lens;
    mark(cx, "pick_lens");
    ImGui::SetItemTooltip("Clicks pick whole lenses");
    ImGui::SameLine();
    if (toggleButton("Surface", pick_ == Pick::Surface)) pick_ = Pick::Surface;
    mark(cx, "pick_surface");
    ImGui::SetItemTooltip("Clicks pick single faces");
    ImGui::SameLine();
    if (ImGui::Button("Frame")) fit_ = true;
    ImGui::SetItemTooltip("Fit the whole lens in view");
}

ShapeHit ViewportPanel::asPick(const ShapeHit& hit) const {
    ShapeHit h = hit;
    if (pick_ == Pick::Lens) h.surface = -1;
    return h;
}

void ViewportPanel::handlePick(PanelContext& cx, const ShapeHit& hit, bool hovered) {
    const LensPtr lens = cx.lens();
    hover_ = hovered ? asPick(hit) : ShapeHit{};
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    auto select = [&](const ShapeHit& h) {
        auto& sel = cx.session().selection;
        if (!h || !lens || h.element >= static_cast<int>(lens->elements->size())) {
            sel = {};
            return;
        }
        sel.element = (*lens->elements)[h.element].id;
        sel.surface = h.surface >= 0 ? lens->system->surface_ids[h.surface] : std::string();
        sel.material = -1;
    };
    // A click (press and release without moving) picks; a drag pans or turns.
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        pressed_ = true;
        pressPos_ = mouse;
    }
    if (pressed_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        pressed_ = false;
        if (std::hypot(mouse.x - pressPos_.x, mouse.y - pressPos_.y) <= kClickPixels * scale())
            select(hover_);
    }
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        rightPressed_ = true;
        pressPos_ = mouse;
    }
    if (rightPressed_ && ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
        rightPressed_ = false;
        if (std::hypot(mouse.x - pressPos_.x, mouse.y - pressPos_.y) <= kClickPixels * scale() &&
            hover_) {
            select(hover_);
            menuHit_ = hover_;
            ImGui::OpenPopup(kMenu);
        }
    }
    if (hover_) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
}

void ViewportPanel::contextMenu(PanelContext& cx) {
    if (!ImGui::BeginPopup(kMenu)) return;
    const LensPtr lens = cx.lens();
    const ShapeHit h = menuHit_;
    if (!lens || h.element < 0 || h.element >= static_cast<int>(lens->elements->size())) {
        ImGui::EndPopup();
        return;
    }
    const auto& el = (*lens->elements)[h.element];
    if (h.surface >= 0) {
        ImGui::TextDisabled("Surface %d in %s", h.surface + 1, el.name.c_str());
    } else {
        ImGui::TextDisabled("%s", el.name.c_str());
    }
    ImGui::Separator();
    auto& cmds = cx.commands();
    if (h.surface >= 0) {
        const std::string id = lens->system->surface_ids[h.surface];
        const bool stop = lens->system->surfaces[h.surface].is_stop;
        if (!stop && ImGui::MenuItem("Solo ghosts on this surface"))
            cmds.run("ghost.soloOn", {{"surface", id}});
        const bool active = lens->system->surfaces[h.surface].is_active;
        if (ImGui::MenuItem(active ? "Turn surface off" : "Turn surface on"))
            cx.edit(active ? "Turn surface off" : "Turn surface on",
                    design::SetActive{id, !active});
    }
    if (el.hasGlass && ImGui::MenuItem("Solo ghosts on this lens"))
        cmds.run("ghost.soloOn", {{"element", el.id}});
    if (ImGui::MenuItem("Duplicate lens", nullptr, false, el.hasGlass)) cmds.run("lens.duplicate");
    if (ImGui::MenuItem("Delete")) cmds.run("lens.delete");
    ImGui::Separator();
    if (ImGui::MenuItem("Frame all")) fit_ = true;
    ImGui::EndPopup();
}

void ViewportPanel::drawSection(PanelContext& cx, const ViewportData& d) {
    const LensPtr lens = cx.lens();
    const auto& sec = d.section;
    const auto& s = cx.session();
    const auto solo = soloSurfaces(s, *lens);
    const int selSurface = lens->surfaceIndex(s.selection.surface);
    const int selElement = selSurface < 0 ? lens->elementIndex(s.selection.element) : -1;

    ImVec2 size = ImGui::GetContentRegionAvail();
    size.y = std::max(size.y - ImGui::GetFrameHeightWithSpacing(), 50.0f);
    const ImPlotFlags flags = ImPlotFlags_Equal | ImPlotFlags_NoLegend | ImPlotFlags_NoMenus |
                              ImPlotFlags_NoBoxSelect | ImPlotFlags_NoTitle |
                              ImPlotFlags_NoMouseText;
    if (!ImPlot::BeginPlot("##section", size, flags)) return;
    const ImPlotAxisFlags axis = ImPlotAxisFlags_NoDecorations;
    ImPlot::SetupAxes(nullptr, nullptr, axis, axis);
    if (fit_) {
        // Equal axes: widen whichever range is short for the panel's shape,
        // so the whole lens fits rather than ImPlot trimming one axis.
        const double pad = 0.06 * (sec.maxZ - sec.minZ) + 2.0;
        double z0 = sec.minZ - pad, z1 = sec.maxZ + pad;
        double halfT = sec.maxT * 1.3;
        const double aspect = std::max(size.x, 1.0f) / std::max(size.y, 1.0f);
        if ((z1 - z0) / (2.0 * halfT) > aspect) {
            halfT = (z1 - z0) / aspect * 0.5;
        } else {
            const double grow = (2.0 * halfT * aspect - (z1 - z0)) * 0.5;
            z0 -= grow;
            z1 += grow;
        }
        ImPlot::SetupAxesLimits(z0, z1, -halfT, halfT, ImPlotCond_Always);
        if (++fitFrames_ >= 2) {  // twice: the first frame of a new tab can have a stale size
            fit_ = false;
            fitFrames_ = 0;
        }
    }
    ImPlot::SetupFinish();

    ImDrawList* dl = ImPlot::GetPlotDrawList();
    ImPlot::PushPlotClipRect();
    const float px = scale();
    const auto P = [](const Point2& p) { return ImPlot::PlotToPixels(p[0], p[1]); };

    // The optical axis.
    dl->AddLine(P({sec.minZ - 1e3, 0.0}), P({sec.maxZ + 1e3, 0.0}),
                ImGui::GetColorU32(ImGuiCol_TextDisabled, 0.5f), 1.0f);

    std::vector<ImVec2> buf;
    for (const auto& se : sec.elements) {
        bool hasSolo = false;
        for (const auto& c : se.curves) hasSolo = hasSolo || solo.count(c.surface);
        const bool elementSelected = se.element == selElement;
        const bool elementHovered = hover_.surface < 0 && hover_.element == se.element;
        // Glass fill.
        ImU32 fill = colors::glassTint(se.meanIor, se.muted ? 0.08f : 0.35f);
        if (hasSolo) fill = colors::blend(fill, colors::kSoloAccent, 0.45f);
        if (elementHovered) fill = colors::withAlpha(colors::kLensHovered, 0.45f);
        if (elementSelected) fill = colors::withAlpha(colors::kLensSelected, 0.55f);
        for (const auto& piece : se.pieces) {
            buf.clear();
            for (const auto& p : piece) buf.push_back(P(p));
            dl->AddConcavePolyFilled(buf.data(), static_cast<int>(buf.size()), fill);
        }
        // Faces and iris blades.
        for (const auto& c : se.curves) {
            buf.clear();
            for (const auto& p : c.pts) buf.push_back(P(p));
            ImU32 col = se.iris ? colors::kIris : colors::kLensOutline;
            float w = (se.iris ? 3.0f : 1.2f) * px;
            if (!lens->system->surfaces[c.surface].is_active) col = colors::withAlpha(col, 0.3f);
            if (hover_.surface == c.surface) {
                col = colors::kLensHovered;
                w = 2.5f * px;
            }
            if (c.surface == selSurface) {
                col = colors::kLensSelected;
                w = 3.0f * px;
            }
            if (elementSelected) col = colors::kLensSelected;
            dl->AddPolyline(buf.data(), static_cast<int>(buf.size()), col, ImDrawFlags_None, w);
        }
        // Points for --script: each face at 60% of its height, each lens in
        // its first glass.
        for (const auto& c : se.curves) {
            if (c.pts.empty()) continue;
            const ImVec2 q = P(c.pts[se.iris ? 0 : c.pts.size() * 4 / 5]);
            const std::string name = "surface_" + std::to_string(c.surface + 1);
            cx.markRegion(name.c_str(), q.x - 1, q.y - 1, 2, 2);
        }
        if (!se.pieces.empty()) {
            const auto& c0 = se.curves.front().pts;
            const auto& c1 = se.curves[1].pts;
            const Point2 mid{(c0[c0.size() / 2][0] + c1[c1.size() / 2][0]) * 0.5, 0.0};
            const ImVec2 q = P(mid);
            const std::string name = "element_" + std::to_string(se.element + 1);
            cx.markRegion(name.c_str(), q.x - 1, q.y - 1, 2, 2);
        }
    }

    // The sensor and the picture's height on it.
    dl->AddLine(P({0.0, -sec.sensorHalf}), P({0.0, sec.sensorHalf}), colors::kSensor, 2.0f * px);

    // Rays.
    for (const auto& r : d.rays.rays) {
        buf.clear();
        for (const auto& p : r.pts)
            buf.push_back(P({p[2], d.plane == SectionPlane::YZ ? p[1] : p[0]}));
        const ImU32 col =
            d.ghostRays ? colors::kGhostRing : colors::wavelengthColour(r.wavelengthNm);
        dl->AddPolyline(buf.data(), static_cast<int>(buf.size()),
                        colors::withAlpha(col, r.reached ? 0.75f : 0.3f), ImDrawFlags_None,
                        1.0f * px);
    }

    // Group labels, from the stop.
    if (d.stopElement >= 0) {
        double frontMin = 1e30, frontMax = -1e30, rearMin = 1e30, rearMax = -1e30;
        for (const auto& se : sec.elements) {
            if (se.element == d.stopElement || se.curves.empty()) continue;
            for (const auto& c : se.curves)
                for (const auto& p : c.pts) {
                    double& lo = se.element < d.stopElement ? frontMin : rearMin;
                    double& hi = se.element < d.stopElement ? frontMax : rearMax;
                    lo = std::min(lo, p[0]);
                    hi = std::max(hi, p[0]);
                }
        }
        const ImU32 text = ImGui::GetColorU32(ImGuiCol_TextDisabled);
        for (const auto& [lo, hi, label] : {std::tuple{frontMin, frontMax, "Front group"},
                                            std::tuple{rearMin, rearMax, "Rear group"}}) {
            if (lo > hi) continue;
            const ImVec2 a = P({lo, sec.maxT * 1.12}), b = P({hi, sec.maxT * 1.12});
            dl->AddLine(a, b, text, 1.0f);
            const ImVec2 t = ImGui::CalcTextSize(label);
            dl->AddText(ImVec2((a.x + b.x - t.x) * 0.5f, a.y - t.y - 2.0f), text, label);
        }
    }
    ImPlot::PopPlotClipRect();

    // Picking: tolerance in plot units from pixels. The plot rect is tested
    // here, not with IsPlotHovered, which lags a frame behind the mouse.
    const ImVec2 pos = ImPlot::GetPlotPos(), sz = ImPlot::GetPlotSize();
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&
                         mouse.x >= pos.x && mouse.y >= pos.y && mouse.x < pos.x + sz.x &&
                         mouse.y < pos.y + sz.y;
    ShapeHit hit;
    if (hovered) {
        const ImPlotPoint m = ImPlot::PixelsToPlot(mouse);
        const ImVec2 a = ImPlot::PlotToPixels(0.0, 0.0), b = ImPlot::PlotToPixels(1.0, 0.0);
        const double pxPerMm = std::max(std::abs(b.x - a.x), 1e-6f);
        hit = design::hitSection(sec, {m.x, m.y}, kPickPixels * px / pxPerMm);
    }
    ImPlot::EndPlot();
    handlePick(cx, hit, hovered);
}

void ViewportPanel::infoLine(PanelContext& cx, const ViewportData* d) {
    (void)cx;
    if (!d) return;
    char text[160];
    if (d->focalX > 0.0 && std::abs(d->focalX / d->focalY - 1.0) > 0.01) {
        std::snprintf(text, sizeof(text), "EFL %.1f / %.1f mm   f/%.1f   back focus %.1f mm",
                      d->focalX, d->focalY, d->fNumber, d->backFocus);
    } else {
        std::snprintf(text, sizeof(text), "EFL %.1f mm   f/%.1f   back focus %.1f mm", d->focalY,
                      d->fNumber, d->backFocus);
    }
    std::string note;
    if (d->ghostRays) {
        note = !d->rayNote.empty() ? d->rayNote : "Ghost " + d->ghostLabel;
    } else {
        note = "Imaging:";
        char buf[32];
        for (std::size_t i = 0; i < d->fieldsDeg.size(); ++i) {
            std::snprintf(buf, sizeof(buf), "%s %.3g", i ? "," : "", d->fieldsDeg[i]);
            note += buf;
        }
        note += " deg";
    }
    const float w = ImGui::CalcTextSize(text).x;
    const float room = ImGui::GetContentRegionAvail().x;
    // The note goes first when both fit; the numbers matter more.
    if (ImGui::CalcTextSize(note.c_str()).x + w + 24.0f <= room) {
        ImGui::TextDisabled("%s", note.c_str());
        ImGui::SameLine(ImGui::GetContentRegionMax().x - w);
    }
    ImGui::TextUnformatted(text);
}

}  // namespace gl::panels
