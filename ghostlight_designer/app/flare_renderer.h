#pragma once

#include "gl/design/flare_context.h"
#include "gl/design/latest_worker.h"
#include "gl/design/lens_snapshot.h"
#include "gl/design/session.h"
#include "gl/ui/ocio_display.h"
#include "gl/ui/services.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gl {

// One finished render from the render thread, as CPU planes (the CPU frame
// source; milestone C1 adds a GPU one).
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
    std::vector<float> r, g, b;
    double renderMs = 0.0;     // wall time of the core call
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
};

// Timing of one frame that reached the screen (benchmark mode only).
struct ShownFrame {
    std::string lensPath;
    bool preview = false;
    int width = 0;
    int height = 0;
    int rayGrid = 0;
    int spectralSamples = 0;
    double renderMs = 0.0;  // core call, on the render thread
    double calibrateMs = 0.0;
    double kernelMs = -1.0;  // core stats, when collected
    double downloadMs = -1.0;
    double coreUploadMs = -1.0;
    double gridBuildMs = -1.0;
    double coreTotalMs = -1.0;  // the core's whole ghost launch
    double uploadMs = 0.0;      // CPU planes to GL textures (UI thread, glFinish'd)
    double viewMs = 0.0;        // OCIO view pass (UI thread, glFinish'd)
    double latencyMs = 0.0;     // asked for -> on screen
    double shownAt = 0.0;       // seconds, steady clock
};

// Owns the render thread, which makes every core call, and turns finished
// frames into a texture on the UI thread.
class FlareRenderer {
public:
    explicit FlareRenderer(std::function<void()> wake);
    ~FlareRenderer();

    // After the GL context exists.
    void initGl();

    // UI thread, once per frame before panels draw: collects finished frames
    // and asks for new ones when the lens, light or quality changed.
    void update(const LensPtr& lens, const design::Session& session);

    const FlareImage& image() const { return image_; }
    void setViewerPixels(int width, int height);
    // No render running or waiting, and the newest frame is settled.
    bool settled() const;
    const FlareFrame* lastFrame() const { return last_.get(); }
    // Ask the core for kernel and download times on the next frames.
    void setCollectStats(bool on) { collectStats_ = on; }
    // Benchmark mode: time the GL work of each shown frame and keep a history.
    void setBenchmark(bool on) { benchmark_ = on; }
    const std::vector<ShownFrame>& history() const { return history_; }
    void clearHistory() { history_.clear(); }
    int previewLevel() const { return previewLevel_; }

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
        bool operator==(const Key&) const = default;
        bool samePicture(const Key& o) const {  // same frame content, any size
            return revision == o.revision && lightX == o.lightX && lightY == o.lightY &&
                   formatW == o.formatW && formatH == o.formatH;
        }
    };
    struct WorkerState;

    void submit(const LensPtr& lens, const Key& key, bool preview, bool meter);
    void show(std::shared_ptr<FlareFrame> frame);

    std::function<void()> wake_;
    std::shared_ptr<WorkerState> state_;  // touched only by the render thread
    std::shared_ptr<design::ResultSlot<std::shared_ptr<FlareFrame>>> frames_;
    using ContextPtr = std::shared_ptr<const design::FlareContext>;
    std::shared_ptr<design::ResultSlot<ContextPtr>> contexts_;
    ContextPtr context_;
    design::LatestWorker worker_;

    ui::OcioDisplay display_;
    ui::PlaneTextures planes_;
    FlareImage image_;
    std::shared_ptr<FlareFrame> last_;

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
    float shownGain_ = 1e9f;
    std::string meteredPath_;
    bool meterPending_ = false;
    bool collectStats_ = false;
    bool benchmark_ = false;
    std::vector<ShownFrame> history_;
};

}  // namespace gl
