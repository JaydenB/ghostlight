#pragma once

#include "bench_runner.h"
#include "flare_renderer.h"
#include "ghost_drag.h"
#include "gl/design/job_pool.h"
#include "gl/design/latest_worker.h"
#include "gl/design/lens_document.h"
#include "gl/design/session.h"
#include "gl/ui/commands.h"
#include "gl/ui/panel.h"
#include "gl/ui/panel_registry.h"
#include "gl/ui/services.h"
#include "script_runner.h"

#include <any>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <vector>

struct GLFWwindow;

namespace gl {

struct AppOptions {
    // Save the window to this PNG after a few frames, then quit.
    std::optional<std::filesystem::path> screenshot;
    // Lens to open at start. Empty = Helios 44 from the repo's library.
    std::optional<std::filesystem::path> lens;
    // Run this --script file, then quit.
    std::optional<std::filesystem::path> script;
    // Run the benchmark, write JSON here, then quit.
    std::optional<std::filesystem::path> bench;
};

class AppWindow;

// What panels reach through PanelContext::services().
class AppServicesImpl final : public AppServices {
public:
    FlareRenderer* renderer = nullptr;
    AppWindow* app = nullptr;

    const FlareImage& flare() const override { return renderer ? renderer->image() : empty_; }
    void setViewerPixels(int width, int height) override {
        if (renderer) renderer->setViewerPixels(width, height);
    }
    std::shared_ptr<const design::FlareContext> flareContext() const override {
        return renderer ? renderer->context() : nullptr;
    }
    void beginGhostDrag(const design::GhostId& ghost, GhostDragMode mode, float pointerX,
                        float pointerY) override;
    void moveGhostDrag(float pointerX, float pointerY) override;
    void endGhostDrag() override;
    const GhostDragState& ghostDrag() const override;

private:
    FlareImage empty_;
};

// The PanelContext one panel sees. Holds that panel's latest job result.
class PanelSlotContext final : public PanelContext {
public:
    explicit PanelSlotContext(AppWindow& app) : app_(app) {}

    LensPtr lens() const override;
    design::Session& session() override;
    CommandRegistry& commands() override;
    AppServices& services() override;
    bool edit(const std::string& label, const design::LensDelta& delta) override;
    void beginGesture(const std::string& label) override;
    bool updateGesture(const design::LensDelta& delta) override;
    void endGesture(bool commit) override;
    void recompute() override { recomputeRequested_ = true; }
    void markRegion(const char* name, float x, float y, float w, float h) override;
    std::string title;  // the panel's title, for region names

    // App side.
    std::shared_ptr<design::ResultSlot<std::any>> slot =
        std::make_shared<design::ResultSlot<std::any>>();
    std::uint64_t nextSerial = 1;
    std::uint64_t lastRevision = 0;
    std::optional<design::Session> lastSession;
    std::shared_ptr<const design::FlareContext> lastFlare;
    bool recomputeRequested_ = true;
    std::any latest;

protected:
    const std::any& result() const override { return latest; }

private:
    AppWindow& app_;
};

class AppWindow {
    friend class BenchRunner;  // drives the app frame by frame for --bench

public:
    explicit AppWindow(AppOptions options);
    ~AppWindow();
    AppWindow(const AppWindow&) = delete;
    AppWindow& operator=(const AppWindow&) = delete;

    // Returns the process exit code.
    int run();

    // Used by PanelSlotContext.
    LensPtr lens() const { return doc_ ? doc_->snapshot() : nullptr; }
    design::Session& session() { return session_; }
    CommandRegistry& commands() { return commands_; }
    AppServices& services() { return services_; }
    design::LensDocument* document() { return doc_ ? &*doc_ : nullptr; }

    bool openLens(const std::filesystem::path& path);

    void setRegion(const std::string& name, std::array<float, 4> rect) { panelRects_[name] = rect; }

    // Ghost drags (through AppServicesImpl).
    void beginGhostDrag(const design::GhostId& ghost, GhostDragMode mode, float px, float py);
    void moveGhostDrag(float px, float py);
    void endGhostDrag();
    const GhostDragState& ghostDragState() const { return ghostDrag_->state(); }

private:
    struct PanelSlot {
        std::unique_ptr<Panel> panel;
        std::unique_ptr<PanelSlotContext> context;
        bool open = true;
        PanelRegistry::Area area = PanelRegistry::Area::Main;
    };

    bool init();
    void shutdown();
    void registerCommands();
    void drawFrame(const ScriptRunner::Hooks* scriptHooks = nullptr);
    void drawMenuBar();
    void applyDefaultLayout(unsigned dockspace);
    bool readyForScreenshot() const;
    void updateJobs();
    void waitForWork();
    bool saveScreenshot(const std::filesystem::path& file) const;
    ScriptRunner::Hooks scriptHooks();
    std::optional<double> query(const std::string& name) const;
    bool pickGhost(const nlohmann::json& args);

    AppOptions options_;
    GLFWwindow* window_ = nullptr;
    bool imguiReady_ = false;
    bool quit_ = false;
    int framesToDraw_ = 3;  // keep drawing briefly after input so ImGui settles
    bool showImGuiDemo_ = false;
    bool showImPlotDemo_ = false;
    bool layoutDone_ = false;

    std::optional<design::LensDocument> doc_;
    design::Session session_;
    CommandRegistry commands_;
    AppServicesImpl services_;
    std::unique_ptr<FlareRenderer> flare_;
    std::unique_ptr<GhostDragService> ghostDrag_;
    std::vector<std::filesystem::path> library_;
    std::string statusMessage_;
    std::optional<ScriptRunner> script_;
    std::optional<BenchRunner> bench_;
    std::map<std::string, std::array<float, 4>> panelRects_;  // content areas, for scripts

    PanelRegistry registry_;
    std::vector<PanelSlot> panels_;
    std::unique_ptr<design::JobPool> pool_;  // after panels_: destroyed first
};

}  // namespace gl
