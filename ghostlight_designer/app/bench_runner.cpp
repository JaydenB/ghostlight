#include "bench_runner.h"

#include "app_window.h"

#include "gl/design/ghost_geometry.h"

#include "optical_system.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>

namespace gl {

namespace {

constexpr int kLightSteps = 120;
constexpr int kGhostSteps = 60;
constexpr double kInputHz = 60.0;      // pointer updates per second, like a real drag
constexpr float kGhostStepMm = 0.04f;  // pointer motion per frame toward the light
constexpr double kPhaseTimeoutS = 60.0;
constexpr double kPi = 3.14159265358979323846;

nlohmann::json stats(std::vector<double> v) {
    if (v.empty()) return nullptr;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    auto pct = [&](double p) {
        return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
    };
    return {{"n", v.size()},
            {"mean", sum / v.size()},
            {"p50", pct(0.5)},
            {"p95", pct(0.95)},
            {"max", v.back()}};
}

template <class F>
std::vector<double> pick(const std::vector<ShownFrame>& frames, bool preview, F field) {
    std::vector<double> out;
    for (const auto& f : frames)
        if (f.preview == preview) out.push_back(field(f));
    return out;
}

// Frames that reached the screen during a drag, summarised.
nlohmann::json dragSummary(const std::vector<ShownFrame>& frames, double seconds) {
    const auto previews = pick(frames, true, [](const ShownFrame& f) { return f.renderMs; });
    nlohmann::json j;
    j["seconds"] = seconds;
    j["frames_shown"] = previews.size();
    j["updates_per_s"] = seconds > 0 ? previews.size() / seconds : 0.0;
    j["render_ms"] = stats(previews);
    j["latency_ms"] = stats(pick(frames, true, [](const ShownFrame& f) { return f.latencyMs; }));
    j["upload_ms"] = stats(pick(frames, true, [](const ShownFrame& f) { return f.uploadMs; }));
    j["view_ms"] = stats(pick(frames, true, [](const ShownFrame& f) { return f.viewMs; }));
    nlohmann::json sizes = nlohmann::json::array();
    for (const auto& f : frames)
        if (f.preview) {
            const std::string s = std::to_string(f.width) + "x" + std::to_string(f.height) +
                                  " grid " + std::to_string(f.rayGrid) + " spectral " +
                                  std::to_string(f.spectralSamples);
            if (std::find(sizes.begin(), sizes.end(), s) == sizes.end()) sizes.push_back(s);
        }
    j["preview_qualities_used"] = sizes;
    return j;
}

nlohmann::json frameJson(const ShownFrame& f) {
    return {{"width", f.width},
            {"height", f.height},
            {"ray_grid", f.rayGrid},
            {"spectral_samples", f.spectralSamples},
            {"render_ms", f.renderMs},
            {"calibrate_ms", f.calibrateMs},
            {"kernel_ms", f.kernelMs},
            {"download_ms", f.downloadMs},
            {"core_upload_ms", f.coreUploadMs},
            {"grid_build_ms", f.gridBuildMs},
            {"ghost_launch_total_ms", f.coreTotalMs},
            {"outside_ghost_launch_ms", f.coreTotalMs >= 0 ? f.renderMs - f.coreTotalMs : -1.0},
            {"texture_upload_ms", f.uploadMs},
            {"view_ms", f.viewMs},
            {"latency_ms", f.latencyMs}};
}

}  // namespace

BenchRunner::BenchRunner(std::vector<std::filesystem::path> lenses, std::filesystem::path out)
    : lenses_(std::move(lenses)), out_(std::move(out)) {
    const std::time_t t = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M", std::localtime(&t));
    result_["when"] = stamp;
    result_["targets"] = {{"light_drag_updates_per_s", {{"spherical", 60}, {"anamorphic", 30}}},
                          {"solver_step_ms", {{"spherical", 5}, {"anamorphic", 12}}},
                          {"settled_after_release_ms", 250},
                          {"ui_stall_ms", 8},
                          {"open_to_first_picture_ms", 500}};
    result_["lenses"] = nlohmann::json::array();
}

double BenchRunner::now() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void BenchRunner::fail(const std::string& why) {
    std::fprintf(stderr, "bench: %s\n", why.c_str());
    current_["error"] = why;
    failed_ = true;
    phase_ = Phase::NextLens;
}

void BenchRunner::startLens(AppWindow& app) {
    current_ = nlohmann::json::object();
    const auto& path = lenses_[lens_];
    current_["lens"] = path.filename().string();
    ghostRank_ = 0;
    app.flare_->clearHistory();
    phaseStart_ = now();
    if (!app.openLens(path)) return fail("could not open " + path.string());
    app.session_.lightX = 0.75f;
    app.session_.lightY = 0.25f;
    app.session_.dragging = false;
    // The Section viewport in front, so its drawing is timed too.
    app.commands_.run("panel.show", {{"title", "Section"}});
    current_["viewport_in_front"] = "Section";
    current_["name"] = app.lens()->name;
    current_["surfaces"] = app.lens()->system->surfaces.size();
    phase_ = Phase::WaitFirst;
}

void BenchRunner::finishLens(AppWindow& app) {
    if (auto* doc = app.document())
        while (doc->undo()) {
        }
    result_["lenses"].push_back(current_);
    ++lens_;
    phase_ = lens_ < lenses_.size() ? Phase::Open : Phase::Done;
}

void BenchRunner::beforeFrame(AppWindow& app, double uiMs) {
    if (finished_) return;
    uiMs_.push_back(uiMs);
    FlareRenderer& flare = *app.flare_;
    design::Session& s = app.session_;
    const double t = now();
    if (phase_ != Phase::Open && phase_ != Phase::Done && phase_ != Phase::NextLens &&
        t - phaseStart_ > kPhaseTimeoutS)
        return fail("timed out in a phase");

    switch (phase_) {
        case Phase::Open:
            startLens(app);
            break;

        case Phase::WaitFirst: {
            // Frames for the previous lens may still arrive; skip them.
            const std::string path = app.lens()->path.string();
            for (const auto& f : flare.history()) {
                if (f.lensPath != path) continue;
                current_["open"]["first_picture_ms"] = (f.shownAt - phaseStart_) * 1000.0;
                current_["open"]["first_frame"] = frameJson(f);
                phase_ = Phase::WaitSettled;
                break;
            }
            break;
        }

        case Phase::WaitSettled:
            if (flare.settled()) {
                current_["open"]["settled_ms"] = (t - phaseStart_) * 1000.0;
                current_["ghosts_ranked"] = flare.context() ? flare.context()->ghosts.size() : 0;
                flare.clearHistory();
                uiMs_.clear();
                frame_ = 0;
                phaseStart_ = t;
                s.dragging = true;
                phase_ = Phase::Light;
            }
            break;

        case Phase::Light: {
            // The light goes once round a circle about the centre, one step per
            // 1/60 s; frames are shown as fast as the renderer manages.
            const int step = static_cast<int>((t - phaseStart_) * kInputHz);
            const double a = 2.0 * kPi * std::min(step, kLightSteps) / kLightSteps;
            s.lightX = static_cast<float>(0.5 + 0.28 * std::cos(a));
            s.lightY = static_cast<float>(0.5 - 0.28 * std::sin(a));
            if (step >= kLightSteps) {
                auto j = dragSummary(flare.history(), t - phaseStart_);
                j["ui_frame_ms"] = stats(uiMs_);
                j["preview_level_at_end"] = flare.previewLevel();
                current_["light_drag"] = j;
                s.dragging = false;
                flare.clearHistory();
                phaseStart_ = t;
                phase_ = Phase::SettleLight;
            }
            break;
        }

        case Phase::SettleLight:
            if (flare.settled()) {
                current_["settled_after_release_ms"] = (t - phaseStart_) * 1000.0;
                for (const auto& f : flare.history())
                    if (!f.preview) current_["settled_frame"] = frameJson(f);
                phaseStart_ = t;
                phase_ = Phase::PrepareGhost;
            }
            break;

        case Phase::PrepareGhost: {
            if (!ghostSetup_) {
                const auto ctx = flare.context();
                if (!ctx || ctx->ghosts.empty()) return fail("no ghosts ranked");
                if (ghostRank_ >= static_cast<int>(ctx->ghosts.size()) || ghostRank_ > 8)
                    return fail("no draggable ghost found");
                const auto lens = app.lens();
                const auto rank = ctx->ghosts[ghostRank_];
                const design::LightPlacement light{s.lightX, s.lightY, s.formatWidthMm() * 0.5f,
                                                   s.formatHeightMm() * 0.5f};
                // Measuring traces rays, so it runs off the UI thread.
                ghostSetup_ = std::async(std::launch::async, [lens, ctx, rank, light] {
                    GhostStart g;
                    const auto probe = design::aimProbe(*lens->system, ctx->calibration, light);
                    if (!probe) return g;
                    const int a = lens->surfaceIndex(rank.idA);
                    const int b = lens->surfaceIndex(rank.idB);
                    const auto fp = design::measureGhostBundle(*lens->system, probe->angleX,
                                                               probe->angleY, a, b);
                    const float l = std::hypot(probe->lightX, probe->lightY);
                    if (!fp.valid || l < 1.0f) return g;
                    g.ok = true;
                    g.label = design::ghostLabel(a, b);
                    g.idA = rank.idA;
                    g.idB = rank.idB;
                    g.cx = fp.cx;
                    g.cy = fp.cy;
                    g.dirX = probe->lightX / l;
                    g.dirY = probe->lightY / l;
                    return g;
                });
                break;
            }
            if (ghostSetup_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) break;
            ghost_ = ghostSetup_->get();
            ghostSetup_.reset();
            if (!ghost_.ok) {
                current_["ghosts_refused"].push_back("rank " + std::to_string(ghostRank_) +
                                                     ": can't be measured from here");
                ++ghostRank_;
                break;
            }
            flare.clearHistory();
            app.ghostDrag_->clearSolveTimes();
            uiMs_.clear();
            frame_ = 0;
            phaseStart_ = t;
            s.picked = {ghost_.idA, ghost_.idB};
            app.beginGhostDrag(s.picked, GhostDragMode::Move, ghost_.cx, ghost_.cy);
            phase_ = Phase::Ghost;
            break;
        }

        case Phase::Ghost: {
            const int step = static_cast<int>((t - phaseStart_) * kInputHz);
            const float d = kGhostStepMm * std::min(step, kGhostSteps);
            app.moveGhostDrag(ghost_.cx + ghost_.dirX * d, ghost_.cy + ghost_.dirY * d);
            const auto& st = app.ghostDragState();
            if (!st.message.empty()) {
                // This ghost can't be dragged from here; try the next brightest.
                std::fprintf(stderr, "bench: ghost %s refused: %s\n", ghost_.label.c_str(),
                             st.message.c_str());
                current_["ghosts_refused"].push_back(ghost_.label + ": " + st.message);
                app.endGhostDrag();
                if (auto* doc = app.document()) doc->undo();
                ++ghostRank_;
                phase_ = Phase::PrepareGhost;
                break;
            }
            if (step >= kGhostSteps) {
                auto j = dragSummary(flare.history(), t - phaseStart_);
                j["ghost"] = ghost_.label;
                j["ghost_rank"] = ghostRank_;
                j["solver_ms"] = stats(app.ghostDrag_->solveTimes());
                j["solver_updates"] = app.ghostDrag_->solveTimes().size();
                j["out_of_reach_at_end"] = st.outOfReach;
                j["fraction_target_and_reached"] = {st.targetFraction, st.fraction};
                j["ui_frame_ms"] = stats(uiMs_);
                current_["ghost_drag"] = j;
                app.endGhostDrag();
                flare.clearHistory();
                phaseStart_ = t;
                phase_ = Phase::SettleGhost;
            }
            break;
        }

        case Phase::SettleGhost:
            if (flare.settled()) {
                current_["settled_after_ghost_drag_ms"] = (t - phaseStart_) * 1000.0;
                // Kernel / copy split: the core's own timers, on a fresh preview
                // and settled frame (collecting them adds an instrumented launch,
                // so the timings above were taken without them).
                flare.setCollectStats(true);
                flare.clearHistory();
                s.lightX += 0.01f;
                phaseStart_ = t;
                phase_ = Phase::SplitSettled;
            }
            break;

        case Phase::SplitSettled:
            if (flare.settled()) {
                nlohmann::json split;
                for (const auto& f : flare.history())
                    split[f.preview ? "preview" : "settled"] = frameJson(f);
                current_["kernel_copy_split"] = split;
                flare.setCollectStats(false);
                phase_ = Phase::NextLens;
            }
            break;

        case Phase::NextLens:
            finishLens(app);
            break;

        case Phase::Done: {
            result_["ok"] = !failed_;
            std::filesystem::create_directories(std::filesystem::absolute(out_).parent_path());
            std::ofstream o(out_);
            o << result_.dump(2) << "\n";
            std::printf("bench written to %s\n", out_.string().c_str());
            finished_ = true;
            break;
        }

        default:
            break;
    }
}

}  // namespace gl
