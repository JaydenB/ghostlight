#include "flare_renderer.h"

#include "gl/design/flare_quality.h"
#include "gl/ui/gl.h"

#include "lens_calibration.h"
#include "optical_system.h"
#if GL_HAVE_CUDA
#include "SourceFlareRenderer.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>

namespace gl {

namespace {

// The old Designer's render constants (render_common/constants.py).
constexpr float kFlareGain = 5000.0f;
constexpr float kSourceLevel = 10.0f;
constexpr int kPupilJitter = 2;

constexpr double kBudgetSphericalMs = 1000.0 / 60.0;
constexpr double kBudgetAnamorphicMs = 1000.0 / 30.0;

double secondsNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

struct FlareRenderer::WorkerState {
    std::uint64_t calibratedRevision = 0;
    bool haveCalibration = false;
    LensCalibration calibration;
    std::string calibratedPath;
    std::uint64_t contextSerial = 0;
    std::shared_ptr<const design::FlareContext> context;  // last one published
};

namespace {

// Survey settings: the old Designer's rough per-ghost render.
constexpr int kSurveyWidth = 96;
constexpr int kSurveyRayGrid = 192;
constexpr int kSurveySpectral = 4;
constexpr float kSurveyCull = 0.01f;  // hide ghosts dimmer than this, relative

#if GL_HAVE_CUDA
// Renders each ghost into its own small layer; a ghost's brightness is the
// peak of its layer, relative to the brightest.
std::vector<design::GhostRank> surveyGhosts(const OpticalSystem& sys, const LensCalibration& cal,
                                            float lightX, float lightY, float halfW, float halfH) {
    PointFlareConfig cfg;
    cfg.ray_grid = kSurveyRayGrid;
    cfg.spectral_samples = kSurveySpectral;
    cfg.pupil_jitter = kPupilJitter;
    cfg.output_cs = CS_ACESCG;
    cfg.flare_gain = kFlareGain;
    cfg.source_x = lightX;
    cfg.source_y = lightY;
    cfg.source_r = cfg.source_g = cfg.source_b = kSourceLevel;
    cfg.sensor_half_w = halfW;
    cfg.sensor_half_h = halfH;
    cfg.aov_mode = GhostAovMode::PER_PAIR;
    const float offsets[3] = {0.0f, 0.0f, 1.0f};
    FlareBuffers buf;
    std::vector<design::GhostRank> out;
    if (!render_source_flare(kSurveyWidth, design::frameHeight(kSurveyWidth, halfW, halfH), offsets,
                             1, sys, cal, cfg, buf))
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
#endif

}  // namespace

FlareRenderer::FlareRenderer(std::function<void()> wake)
    : wake_(std::move(wake)),
      state_(std::make_shared<WorkerState>()),
      frames_(std::make_shared<design::ResultSlot<std::shared_ptr<FlareFrame>>>()),
      contexts_(std::make_shared<design::ResultSlot<ContextPtr>>()),
      worker_("render", wake_),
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

// The newest request was the settled frame for what is on screen, it has
// been shown, and the ghost survey for it has arrived.
bool FlareRenderer::settled() const {
    return !lastSubmitPreview_ && !worker_.busy() && last_ && !last_->preview &&
           last_->serial + 1 == nextSerial_ && shownKey_ == settledKey_ && context_ &&
           context_->surveyRevision == shownKey_.revision;
}

void FlareRenderer::submit(const LensPtr& lens, const Key& key, bool preview, bool meter) {
#if GL_HAVE_CUDA
    design::FlareQuality q = preview ? design::kPreviewLadder[previewLevel_] : design::kSettled;
    if (!preview) {
        q.width = key.viewerWidth;
        q.rayGrid = design::settledRayGrid(q.width);
    }
    lastSubmitPreview_ = preview;
    const std::uint64_t serial = nextSerial_++;
    const bool stats = collectStats_;
    const double submittedAt = secondsNow();
    worker_.submit([lens, key, q, preview, meter, serial, stats, submittedAt, state = state_,
                    out = frames_, contexts = contexts_] {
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

        PointFlareConfig cfg;
        cfg.ray_grid = q.rayGrid;
        cfg.spectral_samples = q.spectralSamples;
        cfg.pupil_jitter = kPupilJitter;
        cfg.output_cs = CS_ACESCG;
        cfg.flare_gain = kFlareGain;
        cfg.source_x = key.lightX;
        cfg.source_y = key.lightY;
        cfg.source_r = cfg.source_g = cfg.source_b = kSourceLevel;
        cfg.collect_stats = stats;
        cfg.sensor_half_w = f->sensorHalfW;  // the picture format, not the covered field
        cfg.sensor_half_h = f->sensorHalfH;

        const int w = q.width;
        const int h = design::frameHeight(w, f->sensorHalfW, f->sensorHalfH);
        const float offsets[3] = {0.0f, 0.0f, 1.0f};  // a point light
        FlareBuffers buf;
        const auto t0 = std::chrono::steady_clock::now();
        f->ok = render_source_flare(w, h, offsets, 1, sys, cal, cfg, buf);
        f->renderMs = msSince(t0);
        if (!f->ok) {
            f->error = "The core could not render this lens (CUDA error or bad input).";
        } else {
            f->width = buf.width;
            f->height = buf.height;
            f->r = std::move(buf.ghost_r);
            f->g = std::move(buf.ghost_g);
            f->b = std::move(buf.ghost_b);
            if (buf.has_stats) {
                f->kernelMs = buf.stats.ms_kernel;
                f->downloadMs = buf.stats.ms_download;
                f->coreUploadMs = buf.stats.ms_upload;
                f->coreTotalMs = buf.stats.ms_total;
                f->gridBuildMs = buf.stats.ms_grid_build;
            }
            if (meter) {
                f->metered = true;
                f->autoStops =
                    design::meterAutoStops(f->r.data(), f->g.data(), f->b.data(), f->r.size());
            }
        }
        out->put(serial, f);

        // After a settled frame, rank the ghosts for this lens and light.
        const auto& ctx = state->context;
        if (!preview && f->ok &&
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
    planes_.upload(frame->width, frame->height, frame->r.data(), frame->g.data(), frame->b.data());
    if (benchmark_) {
        glFinish();
        ShownFrame s;
        s.lensPath = frame->lensPath;
        s.preview = frame->preview;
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
    image_.message.clear();
    shownKey_ = {frame->revision,    frame->lightX,          frame->lightY,
                 frame->viewerWidth, frame->sensorHalfW * 2, frame->sensorHalfH * 2};
    last_ = std::move(frame);
    shownGain_ = 1e9f;  // force a redraw through the view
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

    // Collect the newest finished frame.
    if (auto r = frames_->take()) {
        auto frame = std::move(r->value);
        if (frame->preview && frame->ok) {
            const double budget = frame->anamorphic ? kBudgetAnamorphicMs : kBudgetSphericalMs;
            previewLevel_ = design::nextPreviewLevel(previewLevel_, frame->renderMs, budget);
        }
        show(std::move(frame));
    }

    // Meter once per lens file, on its first settled frame.
    if (meteredPath_ != lens->path.string()) {
        meteredPath_ = lens->path.string();
        meterPending_ = true;
    }

    // Ask for the next frame: a quick preview first, then the settled one
    // once nothing is being dragged.
    const Key key{lens->revision, session.lightX,        session.lightY,
                  viewerWidth_,   session.formatWidthMm, session.formatHeightMm};
    if (!havePreviewKey_ || !key.samePicture(previewKey_)) {
        // A new lens is metered on its first preview too, so the quick frames
        // aren't black or blown out; the settled frame meters again.
        submit(lens, key, true, meterPending_);
        previewKey_ = key;
        havePreviewKey_ = true;
    } else if (!session.dragging && (!haveSettledKey_ || !(key == settledKey_)) &&
               shownKey_.samePicture(key) && !worker_.busy()) {
        submit(lens, key, false, meterPending_);
        meterPending_ = false;
        settledKey_ = key;
        haveSettledKey_ = true;
    }

    // Redraw through the view when the frame or the gain changed.
    const float gain = autoStops_ + session.gainStops;
    if (!planes_.empty() && gain != shownGain_) {
        const auto t0 = std::chrono::steady_clock::now();
        image_.texture = display_.render(planes_, gain);
        if (benchmark_) {
            glFinish();
            if (!history_.empty() && history_.back().viewMs == 0.0)
                history_.back().viewMs = msSince(t0);
        }
        shownGain_ = gain;
    }
    image_.exposureStops = gain;
    image_.viewName = display_.description();
#endif
}

}  // namespace gl
