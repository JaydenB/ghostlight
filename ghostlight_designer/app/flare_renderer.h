#pragma once

#include "gl/design/flare_context.h"
#include "gl/design/flare_settings.h"
#include "gl/design/latest_worker.h"
#include "gl/design/lens_snapshot.h"
#include "gl/design/session.h"
#include "gl/ui/layer_mix.h"
#include "gl/ui/ocio_display.h"
#include "gl/ui/services.h"

#include "nlohmann/json.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gl {

// One RGB layer as CPU planes, the layout the core renders into. Empty when
// the pass wasn't rendered.
struct FlarePlanes {
    std::vector<float> r, g, b;
    bool empty() const { return r.empty(); }
};

// What a frame's content depends on besides the lens and light. The render
// settings leave out solo and gain, which only change the mix.
struct FrameInputs {
    design::RenderSettings render;
    std::vector<design::GhostId> solo;
    std::vector<design::GhostId> off;
    bool operator==(const FrameInputs&) const = default;
};

// One finished render from the render thread, as CPU planes. A settled frame
// with an extended source arrives in chunks: each is the running mean of the
// samples done so far, and the last one is the full result.
struct FlareFrame {
    std::uint64_t serial = 0;
    std::uint64_t revision = 0;
    float lightX = 0.0f;
    float lightY = 0.0f;
    int viewerWidth = 0;  // viewer size the frame was asked for
    bool preview = false;
    bool ok = false;
    std::string error;
    int width = 0;
    int height = 0;
    FlarePlanes ghost, starburst, veil, gate;
    int chunk = 1;  // chunks done, of `chunks`
    int chunks = 1;
    bool final() const { return chunk >= chunks; }
    double renderMs = 0.0;     // wall time of the core calls so far
    double calibrateMs = 0.0;  // 0 when the cached calibration was reused
    double kernelMs = -1.0;    // from the core's stats, when asked for
    double downloadMs = -1.0;
    double coreUploadMs = -1.0;
    double coreTotalMs = -1.0;
    double gridBuildMs = -1.0;
    int rayGrid = 0;
    int spectralSamples = 0;
    double submittedAt = 0.0;  // seconds, steady clock, when the UI asked for it
    std::string lensPath;
    float sensorHalfW = 0.0f;
    float sensorHalfH = 0.0f;
    float squeeze = 1.0f;
    bool anamorphic = false;
    bool metered = false;
    float autoStops = 0.0f;
    FrameInputs inputs;

    // What frame.dump needs to re-render this frame in Python.
    LensPtr lens;
    nlohmann::ordered_json config;
    design::SourceOffsets offsets;
};

// Timing of one frame that reached the screen (benchmark mode only).
struct ShownFrame {
    std::string lensPath;
    bool preview = false;
    bool final = true;
    int width = 0;
    int height = 0;
    int rayGrid = 0;
    int spectralSamples = 0;
    double renderMs = 0.0;  // core calls, on the render thread
    double calibrateMs = 0.0;
    double kernelMs = -1.0;  // core stats, when collected
    double downloadMs = -1.0;
    double coreUploadMs = -1.0;
    double gridBuildMs = -1.0;
    double coreTotalMs = -1.0;  // the core's whole ghost launch
    double uploadMs = 0.0;      // CPU planes to GL textures (UI thread, glFinish'd)
    double viewMs = 0.0;        // layer mix and OCIO view pass (UI thread, glFinish'd)
    double latencyMs = 0.0;     // asked for -> on screen
    double shownAt = 0.0;       // seconds, steady clock
};

// Owns the render thread, which makes every core call, and turns finished
// frames into a texture on the UI thread. Frames come back as CPU planes and
// are uploaded here; milestone C1, which would have kept them on the GPU, was
// skipped.
class FlareRenderer {
public:
    explicit FlareRenderer(std::function<void()> wake);
    ~FlareRenderer();

    // After the GL context exists.
    void initGl();

    // UI thread, once per frame before panels draw: collects finished frames
    // and asks for new ones when the lens, light, source or passes changed.
    void update(const LensPtr& lens, const design::Session& session);

    const FlareImage& image() const { return image_; }
    void setViewerPixels(int width, int height);
    // HDR: draws the picture for a display peaking at `peakNits` (SDR white =
    // 100), or in SDR when 0. False, staying as it was, if OCIO can't.
    bool setHdrPeak(float peakNits);
    void setHdrAvailable(bool available) { hdrAvailable_ = available; }
    const std::string& viewError() const { return display_.error(); }
    // No render running or waiting, and the newest frame is settled.
    bool settled() const;
    // The same, and it shows this lens and session: false when the session
    // changed after this frame's update (e.g. a click while panels drew).
    bool settled(const LensPtr& lens, const design::Session& session) const;
    const FlareFrame* lastFrame() const { return last_.get(); }
    // Ask the core for kernel and download times on the next frames.
    void setCollectStats(bool on) { collectStats_ = on; }
    // Benchmark mode: time the GL work of each shown frame and keep a history.
    void setBenchmark(bool on) { benchmark_ = on; }
    const std::vector<ShownFrame>& history() const { return history_; }
    void clearHistory() { history_.clear(); }
    int previewLevel() const { return previewLevel_; }

    // Meter the frame on screen again (ghosts, veil and gate; never the
    // starburst) and use that as the automatic exposure. Off the UI thread.
    void autoExpose();
    float autoStops() const { return autoStops_; }

    // Writes the last settled frame for tools/compare_frame.py: each layer as
    // .npy, settings.json (config, offsets, size) and lens.lens. False with
    // `error` set when there is no settled frame yet.
    bool dumpFrame(const std::filesystem::path& dir, std::string& error) const;

    // Latest calibration and ghost ranking, or null before the first render.
    std::shared_ptr<const design::FlareContext> context() const { return context_; }

private:
    struct Key {
        std::uint64_t revision = 0;
        float lightX = 0.0f;
        float lightY = 0.0f;
        int viewerWidth = 0;
        float formatW = 0.0f;  // mm
        float formatH = 0.0f;
        FrameInputs inputs;
        bool operator==(const Key&) const = default;
        bool samePicture(const Key& o) const {  // same frame content, any size
            return revision == o.revision && lightX == o.lightX && lightY == o.lightY &&
                   formatW == o.formatW && formatH == o.formatH && inputs == o.inputs;
        }
    };
    struct WorkerState;

    Key keyFor(const LensPtr& lens, const design::Session& session) const;
    void submit(const LensPtr& lens, const Key& key, bool preview, bool meter);
    void show(std::shared_ptr<FlareFrame> frame);
    void redraw(const design::Session& session);

    std::function<void()> wake_;
    std::shared_ptr<WorkerState> state_;  // touched only by the render thread
    std::shared_ptr<design::ResultSlot<std::shared_ptr<FlareFrame>>> frames_;
    using ContextPtr = std::shared_ptr<const design::FlareContext>;
    std::shared_ptr<design::ResultSlot<ContextPtr>> contexts_;
    std::shared_ptr<design::ResultSlot<float>> meters_;
    ContextPtr context_;
    design::LatestWorker worker_;
    design::LatestWorker meter_;

    ui::OcioDisplay display_;
    ui::LayerMix mix_;
    // The ghosts of the frame on screen, and the last settled starburst, veil
    // and gate, which previews reuse, shifted with the light.
    ui::PlaneTextures ghost_, starburst_, veil_, gate_;
    float keptLightX_ = 0.0f;
    float keptLightY_ = 0.0f;
    float shownLightX_ = 0.0f;
    float shownLightY_ = 0.0f;
    std::string keptPath_;
    FlareImage image_;
    std::shared_ptr<FlareFrame> last_;         // the frame on screen
    std::shared_ptr<FlareFrame> lastSettled_;  // the newest final settled frame

    std::uint64_t nextSerial_ = 1;
    Key previewKey_;
    Key settledKey_;
    Key shownKey_;
    bool havePreviewKey_ = false;
    bool lastSubmitPreview_ = true;  // the newest request was a preview
    bool haveSettledKey_ = false;
    int previewLevel_;
    int viewerWidth_ = 960;
    float autoStops_ = 0.0f;
    // What the shown texture was drawn from; any change redraws it.
    struct DrawKey {
        std::uint64_t frame = 0;  // bumped each time a frame is shown
        float gain = 0.0f;
        design::FlareLayer layer = design::FlareLayer::All;
        std::array<float, 4> weights{};  // ghosts, starburst, veil, edge: 0 = hidden
        float hdrPeak = 0.0f;
        bool operator==(const DrawKey&) const = default;
    };
    DrawKey drawn_;
    bool haveDrawn_ = false;
    std::uint64_t shownCount_ = 0;
    std::string meteredPath_;
    bool meterPending_ = false;
    bool collectStats_ = false;
    bool hdrAvailable_ = false;
    bool benchmark_ = false;
    std::vector<ShownFrame> history_;
};

}  // namespace gl
