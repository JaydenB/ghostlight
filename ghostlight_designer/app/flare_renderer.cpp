#include "flare_renderer.h"

#include "gl/design/flare_dump.h"
#include "gl/design/flare_quality.h"
#include "gl/design/lens_json.h"
#include "gl/ui/gl.h"

#include "lens_calibration.h"
#include "optical_system.h"
#if GL_HAVE_CUDA
#include "SourceFlareRenderer.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>

namespace gl {

namespace {

constexpr double kBudgetSphericalMs = 1000.0 / 60.0;
constexpr double kBudgetAnamorphicMs = 1000.0 / 30.0;

// Source samples per core call in a settled frame (the old panel's chunk).
constexpr int kChunkSize = 8;

constexpr float kSurveyCull = 0.01f;  // hide ghosts dimmer than this, relative

static_assert(sizeof(design::SourceOffset) == 3 * sizeof(float),
              "offsets are passed to the core as N x [dx, dy, weight]");

double secondsNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The meter sees ghosts, veil and gate, never the starburst: its core is
// orders of magnitude brighter and would set the exposure on its own.
float meterFrame(const FlareFrame& f) {
    if (f.ghost.empty()) return 0.0f;
    if (f.veil.empty() && f.gate.empty())
        return design::meterAutoStops(f.ghost.r.data(), f.ghost.g.data(), f.ghost.b.data(),
                                      f.ghost.r.size());
    FlarePlanes sum = f.ghost;
    for (const FlarePlanes* p : {&f.veil, &f.gate}) {
        if (p->empty()) continue;
        for (std::size_t i = 0; i < sum.r.size(); ++i) {
            sum.r[i] += p->r[i];
            sum.g[i] += p->g[i];
            sum.b[i] += p->b[i];
        }
    }
    return design::meterAutoStops(sum.r.data(), sum.g.data(), sum.b.data(), sum.r.size());
}

#if GL_HAVE_CUDA
// Renders each ghost into its own small layer; a ghost's brightness is the
// peak of its layer, relative to the brightest. Always every ghost: Solo and
// Off never hide a ghost from the list.
std::vector<design::GhostRank> surveyGhosts(const OpticalSystem& sys, const LensCalibration& cal,
                                            float lightX, float lightY, float halfW, float halfH) {
    const PointFlareConfig cfg = design::buildSurveyConfig(lightX, lightY, halfW, halfH);
    const float offsets[3] = {0.0f, 0.0f, 1.0f};
    FlareBuffers buf;
    std::vector<design::GhostRank> out;
    const int w = design::kSurvey.width;
    if (!render_source_flare(w, design::frameHeight(w, halfW, halfH), offsets, 1, sys, cal, cfg,
                             buf))
        return out;
    float brightest = 0.0f;
    for (const auto& layer : buf.aov_layers) {
        float peak = 0.0f;
        for (const auto* plane : {&layer.r, &layer.g, &layer.b})
            for (float v : *plane) peak = std::max(peak, v);
        design::GhostRank g;
        g.surfA = layer.surf_a;
        g.surfB = layer.surf_b;
        g.idA = sys.surface_ids[layer.surf_a];
        g.idB = sys.surface_ids[layer.surf_b];
        g.brightness = peak;
        brightest = std::max(brightest, peak);
        out.push_back(std::move(g));
    }
    if (brightest <= 0.0f) return {};
    for (auto& g : out) g.brightness /= brightest;
    std::erase_if(out, [](const design::GhostRank& g) { return g.brightness < kSurveyCull; });
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.brightness > b.brightness; });
    return out;
}

void addInto(FlarePlanes& acc, std::vector<float>& r, std::vector<float>& g,
             std::vector<float>& b) {
    if (r.empty()) return;
    if (acc.empty()) {
        acc.r = std::move(r);
        acc.g = std::move(g);
        acc.b = std::move(b);
        return;
    }
    for (std::size_t i = 0; i < acc.r.size(); ++i) {
        acc.r[i] += r[i];
        acc.g[i] += g[i];
        acc.b[i] += b[i];
    }
}

FlarePlanes scaled(const FlarePlanes& p, float k) {
    FlarePlanes out = p;
    for (auto* v : {&out.r, &out.g, &out.b})
        for (float& x : *v) x *= k;
    return out;
}
#endif

}  // namespace

struct FlareRenderer::WorkerState {
    std::uint64_t calibratedRevision = 0;
    bool haveCalibration = false;
    LensCalibration calibration;
    std::string calibratedPath;
    std::uint64_t contextSerial = 0;
    std::shared_ptr<const design::FlareContext> context;  // last one published
};

FlareRenderer::FlareRenderer(std::function<void()> wake)
    : wake_(std::move(wake)),
      state_(std::make_shared<WorkerState>()),
      frames_(std::make_shared<design::ResultSlot<std::shared_ptr<FlareFrame>>>()),
      contexts_(std::make_shared<design::ResultSlot<ContextPtr>>()),
      meters_(std::make_shared<design::ResultSlot<float>>()),
      worker_("render", wake_),
      meter_("meter", wake_),
      previewLevel_(design::kPreviewStart) {}

FlareRenderer::~FlareRenderer() = default;

void FlareRenderer::initGl() {
    if (!display_.init()) image_.message = display_.error();
    image_.viewName = display_.description();
}

void FlareRenderer::setViewerPixels(int width, int height) {
    (void)height;
    viewerWidth_ = std::clamp(width, 64, design::kSettledMaxWidth);
}

bool FlareRenderer::setHdrPeak(float peakNits) {
    if (!display_.ready()) return false;
    return display_.setHdrPeak(peakNits);
}

// The newest request was the settled frame for what is on screen, all its
// chunks have been shown, and the ghost survey for it has arrived.
bool FlareRenderer::settled() const {
    return !lastSubmitPreview_ && !worker_.busy() && last_ && !last_->preview && last_->final() &&
           last_->serial + 1 == nextSerial_ && shownKey_ == settledKey_ && context_ &&
           context_->surveyRevision == shownKey_.revision;
}

FlareRenderer::Key FlareRenderer::keyFor(const LensPtr& lens,
                                         const design::Session& session) const {
    Key key{lens ? lens->revision : 0, session.lightX,          session.lightY, viewerWidth_,
            session.formatWidthMm(),   session.formatHeightMm()};
    key.inputs = {session.system.render.renderedPart(), session.soloGhosts, session.offGhosts};
    return key;
}

bool FlareRenderer::settled(const LensPtr& lens, const design::Session& session) const {
    return settled() && keyFor(lens, session) == settledKey_;
}

void FlareRenderer::submit(const LensPtr& lens, const Key& key, bool preview, bool meter) {
#if GL_HAVE_CUDA
    const design::FlareQuality q =
        preview ? design::kPreviewLadder[previewLevel_]
                : design::settledQuality(key.inputs.render.quality, key.viewerWidth);
    lastSubmitPreview_ = preview;
    const std::uint64_t serial = nextSerial_++;
    const bool stats = collectStats_;
    const double submittedAt = secondsNow();
    design::LatestWorker* worker = &worker_;  // outlives every task it runs
    worker_.submit([lens, key, q, preview, meter, serial, stats, submittedAt, worker, wake = wake_,
                    state = state_, out = frames_, contexts = contexts_] {
        auto f = std::make_shared<FlareFrame>();
        f->serial = serial;
        f->revision = lens->revision;
        f->lightX = key.lightX;
        f->lightY = key.lightY;
        f->viewerWidth = key.viewerWidth;
        f->preview = preview;
        f->rayGrid = q.rayGrid;
        f->spectralSamples = q.spectralSamples;
        f->submittedAt = submittedAt;
        f->lensPath = lens->path.string();
        f->lens = lens;
        f->inputs = key.inputs;
        const OpticalSystem& sys = *lens->system;

        // Previews reuse the last calibration (it costs 3-16 ms); settled
        // frames, and any frame for a different lens file, recalibrate.
        const bool stale = !state->haveCalibration ||
                           state->calibratedPath != lens->path.string() ||
                           (!preview && state->calibratedRevision != lens->revision);
        if (stale) {
            const auto t0 = std::chrono::steady_clock::now();
            state->calibration = calibrate_lens(sys);
            f->calibrateMs = msSince(t0);
            state->calibratedRevision = lens->revision;
            state->calibratedPath = lens->path.string();
            state->haveCalibration = true;
        }
        // Publish a context whenever the calibration or format changed.
        auto publish = [&](std::vector<design::GhostRank> ghosts, bool surveyed) {
            auto c = std::make_shared<design::FlareContext>();
            if (state->context) *c = *state->context;
            c->calibratedRevision = state->calibratedRevision;
            c->lensPath = lens->path.string();
            c->calibration = state->calibration;
            c->halfW = key.formatW * 0.5f;
            c->halfH = key.formatH * 0.5f;
            if (surveyed) {
                c->ghosts = std::move(ghosts);
                c->surveyRevision = lens->revision;
                c->surveyLightX = key.lightX;
                c->surveyLightY = key.lightY;
            } else if (state->context && state->context->lensPath != c->lensPath) {
                c->ghosts.clear();  // another lens: the old ranking means nothing
                c->surveyRevision = 0;
            }
            state->context = c;
            contexts->put(++state->contextSerial, std::move(c));
        };
        const bool formatChanged = !state->context || state->context->halfW != key.formatW * 0.5f ||
                                   state->context->halfH != key.formatH * 0.5f;
        if (stale || formatChanged) publish({}, false);
        const LensCalibration& cal = state->calibration;
        f->sensorHalfW = key.formatW * 0.5f;
        f->sensorHalfH = key.formatH * 0.5f;
        if (cal.focal_length_x > 0.0f && cal.focal_length_y > 0.0f) {
            f->squeeze = cal.focal_length_y / cal.focal_length_x;
            f->anamorphic = std::abs(f->squeeze - 1.0f) > 0.01f;
        }

        // Previews are ghosts only, from one point; the starburst, veil and
        // gate of the last settled frame stand in for theirs.
        design::FlareRequest req;
        req.lightX = key.lightX;
        req.lightY = key.lightY;
        req.render = key.inputs.render;
        req.preview = preview;
        req.filter = design::ghostFilterFor(key.inputs.solo, key.inputs.off, sys);
        req.halfW = f->sensorHalfW;
        req.halfH = f->sensorHalfH;
        req.quality = q;
        req.collectStats = stats;
        const PointFlareConfig cfg = design::buildFlareConfig(req);
        f->offsets = design::frameOffsets(key.inputs.render.source, preview);
        f->config = design::flareConfigToJson(cfg);

        const int w = q.width;
        const int h = design::frameHeight(w, f->sensorHalfW, f->sensorHalfH);
        const int n = static_cast<int>(f->offsets.size());
        f->chunks = (n + kChunkSize - 1) / kChunkSize;
        FlareFrame acc = *f;  // running sums over chunks
        double weightDone = 0.0;
        for (int c = 0; c < f->chunks; ++c) {
            // A newer request is waiting, or the app is closing: this frame
            // would only be replaced or thrown away.
            if (c > 0 && worker->cancelled()) return;
            const int first = c * kChunkSize;
            const int count = std::min(kChunkSize, n - first);
            FlareBuffers buf;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok =
                render_source_flare(w, h, &f->offsets[first].dx, count, sys, cal, cfg, buf);
            acc.renderMs += msSince(t0);
            if (!ok) {
                f->ok = false;
                f->error = "The core could not render this lens (CUDA error or bad input).";
                f->renderMs = acc.renderMs;
                out->put(serial, f);
                return;
            }
            acc.width = buf.width;
            acc.height = buf.height;
            addInto(acc.ghost, buf.ghost_r, buf.ghost_g, buf.ghost_b);
            addInto(acc.starburst, buf.starburst_r, buf.starburst_g, buf.starburst_b);
            addInto(acc.veil, buf.veil_r, buf.veil_g, buf.veil_b);
            addInto(acc.gate, buf.gate_r, buf.gate_g, buf.gate_b);
            if (buf.has_stats && c == 0) {
                acc.kernelMs = buf.stats.ms_kernel;
                acc.downloadMs = buf.stats.ms_download;
                acc.coreUploadMs = buf.stats.ms_upload;
                acc.coreTotalMs = buf.stats.ms_total;
                acc.gridBuildMs = buf.stats.ms_grid_build;
            }
            for (int i = first; i < first + count; ++i) weightDone += f->offsets[i].weight;

            // The last chunk is the plain sum, exactly what one core call
            // with every sample gives; earlier ones are the running mean so
            // the brightness doesn't climb as samples arrive.
            auto shown = std::make_shared<FlareFrame>(acc);
            shown->ok = true;
            shown->chunk = c + 1;
            if (!shown->final() && weightDone > 0.0) {
                const float k = static_cast<float>(1.0 / weightDone);
                shown->ghost = scaled(acc.ghost, k);
                shown->starburst = scaled(acc.starburst, k);
                shown->veil = scaled(acc.veil, k);
                shown->gate = scaled(acc.gate, k);
            }
            if (shown->final() && meter) {
                shown->metered = true;
                shown->autoStops = meterFrame(*shown);
            }
            out->put(serial, std::move(shown));
            if (wake && c + 1 < f->chunks) wake();
        }

        // After a settled frame, rank the ghosts for this lens and light
        // (the next settled frame does it if this one was cut short).
        const auto& ctx = state->context;
        if (!preview && !worker->cancelled() &&
            (ctx->surveyRevision != lens->revision || ctx->surveyLightX != key.lightX ||
             ctx->surveyLightY != key.lightY || ctx->ghosts.empty())) {
            publish(surveyGhosts(sys, cal, key.lightX, key.lightY, f->sensorHalfW, f->sensorHalfH),
                    true);
        }
    });
#else
    (void)lens;
    (void)key;
    (void)preview;
    (void)meter;
#endif
}

void FlareRenderer::show(std::shared_ptr<FlareFrame> frame) {
    if (!frame->ok) {
        image_.message = frame->error;
        last_ = std::move(frame);
        return;
    }
    if (frame->metered) autoStops_ = frame->autoStops;
    const auto t0 = std::chrono::steady_clock::now();
    const auto upload = [&](ui::PlaneTextures& tex, const FlarePlanes& p) {
        tex.upload(frame->width, frame->height, p.r.data(), p.g.data(), p.b.data());
    };
    upload(ghost_, frame->ghost);
    // Another lens file: the old starburst, veil and gate mean nothing.
    if (keptPath_ != frame->lensPath) {
        starburst_.clear();
        veil_.clear();
        gate_.clear();
        keptPath_ = frame->lensPath;
    }
    if (!frame->preview) {
        // A settled frame replaces the kept layers, and drops any whose pass
        // was switched off.
        for (auto [tex, planes] :
             {std::pair{&starburst_, &frame->starburst}, std::pair{&veil_, &frame->veil},
              std::pair{&gate_, &frame->gate}}) {
            if (planes->empty())
                tex->clear();
            else
                upload(*tex, *planes);
        }
        keptLightX_ = frame->lightX;
        keptLightY_ = frame->lightY;
        if (frame->final()) lastSettled_ = frame;
    }
    shownLightX_ = frame->lightX;
    shownLightY_ = frame->lightY;
    if (benchmark_) {
        glFinish();
        ShownFrame s;
        s.lensPath = frame->lensPath;
        s.preview = frame->preview;
        s.final = frame->final();
        s.width = frame->width;
        s.height = frame->height;
        s.rayGrid = frame->rayGrid;
        s.spectralSamples = frame->spectralSamples;
        s.renderMs = frame->renderMs;
        s.calibrateMs = frame->calibrateMs;
        s.kernelMs = frame->kernelMs;
        s.downloadMs = frame->downloadMs;
        s.coreUploadMs = frame->coreUploadMs;
        s.gridBuildMs = frame->gridBuildMs;
        s.coreTotalMs = frame->coreTotalMs;
        s.uploadMs = msSince(t0);
        s.shownAt = secondsNow();
        s.latencyMs = (s.shownAt - frame->submittedAt) * 1000.0;
        history_.push_back(s);
    }
    image_.width = frame->width;
    image_.height = frame->height;
    image_.sensorHalfW = frame->sensorHalfW;
    image_.sensorHalfH = frame->sensorHalfH;
    image_.squeeze = frame->squeeze;
    image_.displayAspect =
        static_cast<float>(frame->width) / static_cast<float>(frame->height) * frame->squeeze;
    image_.preview = frame->preview;
    image_.renderMs = frame->renderMs;
    image_.chunk = frame->chunk;
    image_.chunks = frame->chunks;
    image_.message.clear();
    if (frame->final() || frame->preview) {
        shownKey_.revision = frame->revision;
        shownKey_.lightX = frame->lightX;
        shownKey_.lightY = frame->lightY;
        shownKey_.viewerWidth = frame->viewerWidth;
        shownKey_.formatW = frame->sensorHalfW * 2;
        shownKey_.formatH = frame->sensorHalfH * 2;
        shownKey_.inputs = frame->inputs;
    }
    last_ = std::move(frame);
    ++shownCount_;
}

// Adds the layers shown and draws them through the view.
void FlareRenderer::redraw(const design::Session& session) {
    using design::FlareLayer;
    const design::FlarePasses passes = session.passes();
    FlareLayer layer = session.view.layer;
    // A layer whose pass is off has nothing to show: fall back to all.
    if ((layer == FlareLayer::Starburst && !passes.starburst) ||
        (layer == FlareLayer::Veil && !passes.veil) || (layer == FlareLayer::Gate && !passes.gate))
        layer = FlareLayer::All;

    // Each flare type's weight: its gain when it is on and shown (any solo
    // shows only the soloed types), 0 when hidden.
    const auto& r = session.system.render;
    const design::FlareType* types[4] = {&r.ghosts, &r.starburst, &r.veil, &r.edge};
    bool anySolo = false;
    for (const auto* t : types) anySolo = anySolo || (t->on && t->solo);
    std::array<float, 4> weights{};
    for (int i = 0; i < 4; ++i)
        weights[i] = types[i]->on && (!anySolo || types[i]->solo) ? types[i]->gain : 0.0f;

    const float gain = autoStops_ + session.gainStops;
    const DrawKey key{shownCount_, gain, layer, weights, display_.hdrPeak()};
    if (ghost_.empty() || (haveDrawn_ && key == drawn_)) return;

    // Kept layers follow the light while previews arrive.
    const float sx = shownLightX_ - keptLightX_;
    const float sy = shownLightY_ - keptLightY_;
    const auto pick = [&](FlareLayer which, const ui::PlaneTextures& tex, float weight,
                          bool shifted) -> ui::LayerMix::Input {
        if (weight <= 0.0f || tex.empty() || !(layer == FlareLayer::All || layer == which))
            return {};
        return {&tex, shifted ? sx : 0.0f, shifted ? sy : 0.0f, weight};
    };
    const std::array<ui::LayerMix::Input, ui::LayerMix::kLayers> inputs{
        pick(FlareLayer::Ghosts, ghost_, weights[0], false),
        pick(FlareLayer::Starburst, starburst_, passes.starburst ? weights[1] : 0.0f, true),
        pick(FlareLayer::Veil, veil_, passes.veil ? weights[2] : 0.0f, true),
        pick(FlareLayer::Gate, gate_, passes.gate ? weights[3] : 0.0f, true),
    };
    const auto t0 = std::chrono::steady_clock::now();
    const ui::PlaneTextures& mixed = mix_.mix(ghost_.width(), ghost_.height(), inputs);
    if (mixed.empty()) {
        image_.texture = 0;
        if (!mix_.error().empty()) image_.message = mix_.error();
    } else {
        image_.texture = display_.render(mixed, gain);
    }
    if (benchmark_) {
        glFinish();
        if (!history_.empty() && history_.back().viewMs == 0.0)
            history_.back().viewMs = msSince(t0);
    }
    drawn_ = key;
    haveDrawn_ = true;
}

void FlareRenderer::autoExpose() {
    if (!last_ || !last_->ok) return;
    auto frame = last_;  // the planes stay alive in the task
    meter_.submit([frame, out = meters_] {
        static std::uint64_t serial = 0;
        out->put(++serial, meterFrame(*frame));
    });
}

void FlareRenderer::update(const LensPtr& lens, const design::Session& session) {
    if (!lens) {
        image_ = FlareImage{};
        image_.message = "No lens open.";
        image_.viewName = display_.description();
        return;
    }
#if !GL_HAVE_CUDA
    (void)session;
    image_.message =
        "This build has no CUDA, so the flare picture is empty. Editing, tracing and charts "
        "still work.";
    return;
#else
    if (!display_.ready()) return;  // message already set by initGl

    if (auto c = contexts_->take()) context_ = std::move(c->value);
    if (auto m = meters_->take()) autoStops_ = m->value;

    // Collect the newest finished frame.
    if (auto r = frames_->take()) {
        auto frame = std::move(r->value);
        if (frame->preview && frame->ok) {
            const double budget = frame->anamorphic ? kBudgetAnamorphicMs : kBudgetSphericalMs;
            previewLevel_ = design::nextPreviewLevel(previewLevel_, frame->renderMs, budget);
        }
        show(std::move(frame));
    }

    // Meter once per lens file, on its first preview and first settled frame.
    if (meteredPath_ != lens->path.string()) {
        meteredPath_ = lens->path.string();
        meterPending_ = true;
    }

    // Ask for the next frame: a quick preview first, then the settled one
    // once nothing is being dragged.
    const Key key = keyFor(lens, session);
    if (!havePreviewKey_ || !key.samePicture(previewKey_)) {
        // A new lens is metered on its first preview too, so the quick frames
        // aren't black or blown out; the settled frame meters again.
        previewKey_ = key;
        havePreviewKey_ = true;
        submit(lens, key, true, meterPending_);
    } else if (!session.dragging && (!haveSettledKey_ || !(key == settledKey_)) &&
               shownKey_.samePicture(key) && !worker_.busy()) {
        settledKey_ = key;
        haveSettledKey_ = true;
        submit(lens, key, false, meterPending_);
        meterPending_ = false;
    }

    redraw(session);
    image_.exposureStops = autoStops_ + session.gainStops;
    image_.autoStops = autoStops_;
    const design::FlarePasses passes = session.passes();
    image_.passes = {passes.starburst && !starburst_.empty(), passes.veil && !veil_.empty(),
                     passes.gate && !gate_.empty()};
    image_.viewName = display_.description();
    image_.hdrAvailable = hdrAvailable_;
    image_.hdrPeakNits = display_.hdrPeak();
    image_.hdr = image_.hdrPeakNits > 0.0f;
#endif
}

bool FlareRenderer::dumpFrame(const std::filesystem::path& dir, std::string& error) const {
    const FlareFrame* f = lastSettled_.get();
    if (!f || !f->ok || !f->lens) {
        error = "No settled frame yet.";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    nlohmann::ordered_json j;
    j["width"] = f->width;
    j["height"] = f->height;
    j["lens_file"] = "lens.lens";
    j["source_lens"] = f->lensPath;
    j["revision"] = f->revision;
    auto offsets = nlohmann::ordered_json::array();
    for (const auto& o : f->offsets) offsets.push_back({o.dx, o.dy, o.weight});
    j["offsets"] = std::move(offsets);
    j["chunk_size"] = kChunkSize;  // samples per core call, summed in order
    j["config"] = f->config;
    auto layers = nlohmann::ordered_json::array();
    const std::pair<const char*, const FlarePlanes*> all[] = {
        {"ghost", &f->ghost}, {"starburst", &f->starburst}, {"veil", &f->veil}, {"gate", &f->gate}};
    for (const auto& [name, planes] : all) {
        if (planes->empty()) continue;
        layers.push_back(name);
        const char* ch[3] = {"r", "g", "b"};
        const std::vector<float>* p[3] = {&planes->r, &planes->g, &planes->b};
        for (int c = 0; c < 3; ++c) {
            const auto file = dir / (std::string(name) + "_" + ch[c] + ".npy");
            if (!design::writeNpy(file, f->width, f->height, *p[c])) {
                error = "Could not write " + file.string();
                return false;
            }
        }
    }
    j["layers"] = std::move(layers);

    // Lens overrides: lens.lens is the lens file's own; these are the stop
    // and texture as the frame used them, by surface, to set on it.
    auto overrides = nlohmann::ordered_json::array();
    if (f->lens->authored) {
        const OpticalSystem& own = *f->lens->authored;
        const OpticalSystem& used = *f->lens->system;
        for (std::size_t i = 0; i < used.surfaces.size() && i < own.surfaces.size(); ++i) {
            const Surface& a = own.surfaces[i];
            const Surface& b = used.surfaces[i];
            const bool image = i < used.aperture_images.size() &&
                               !used.aperture_images[i].pixels.empty() &&
                               (i >= own.aperture_images.size() ||
                                own.aperture_images[i].pixels != used.aperture_images[i].pixels);
            if (!image && a.semi_aperture == b.semi_aperture &&
                a.aperture_shape == b.aperture_shape && a.aperture_blades == b.aperture_blades &&
                a.aperture_rotation_rad == b.aperture_rotation_rad &&
                a.aperture_curvature == b.aperture_curvature &&
                a.aperture_semi_diameter == b.aperture_semi_diameter)
                continue;
            nlohmann::ordered_json o{{"index", i},
                                     {"aperture_shape", b.aperture_shape},
                                     {"aperture_blades", b.aperture_blades},
                                     {"aperture_rotation_rad", b.aperture_rotation_rad},
                                     {"aperture_curvature", b.aperture_curvature},
                                     {"semi_aperture", b.semi_aperture},
                                     {"aperture_semi_diameter", b.aperture_semi_diameter}};
            if (image) {
                const ApertureImage& img = used.aperture_images[i];
                const std::string name = "aperture_" + std::to_string(i) + ".npy";
                if (!design::writeNpy(dir / name, img.width, img.height, img.pixels)) {
                    error = "Could not write " + name;
                    return false;
                }
                o["image"] = name;
                o["image_semi_diameter"] = img.semi_diameter;
            }
            overrides.push_back(std::move(o));
        }
    }
    j["surface_overrides"] = std::move(overrides);
    {
        std::ofstream out(dir / "settings.json", std::ios::binary | std::ios::trunc);
        out << j.dump(1) << "\n";
        if (!out) {
            error = "Could not write settings.json";
            return false;
        }
    }
    std::ofstream lensOut(dir / "lens.lens", std::ios::binary | std::ios::trunc);
    if (f->lens->json) lensOut << design::dumpLens(*f->lens->json);
    if (!lensOut) {
        error = "Could not write lens.lens";
        return false;
    }
    return true;
}

}  // namespace gl
