#pragma once

#include "bench_runner.h"
#include "flare_renderer.h"
#include "ghost_drag.h"
#include "gl/design/catalogues.h"
#include "gl/design/job_pool.h"
#include "gl/design/latest_worker.h"
#include "gl/design/lens_document.h"
#include "gl/design/lens_overrides.h"
#include "gl/design/session.h"
#include "gl/ui/app_settings.h"
#include "gl/ui/commands.h"
#include "gl/ui/panel.h"
#include "gl/ui/panel_registry.h"
#include "gl/ui/services.h"
#include "hdr_present.h"
#include "script_runner.h"

#include <any>
#include <array>
#include <filesystem>
#include <functional>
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
    // Print how long each step of closing takes (stderr).
    bool traceShutdown = false;
};

// --trace-shutdown: "shutdown <step> <ms since closing began> (epoch <ms>)".
void traceShutdownStep(const char* step);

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
    const design::MaterialCatalogue& materials() const override;
    const design::CoatingCatalogue& coatings() const override;
    void notify(const std::string& message) override;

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
    bool edit(const std::string& label, const design::StructuralEdit& edit) override;
    bool editJson(const std::string& label,
                  const std::function<bool(design::Json&)>& change) override;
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

    // Used by PanelSlotContext. The lens as every panel sees it: the
    // document's snapshot with System Properties' lens overrides applied.
    LensPtr lens() const;
    design::Session& session() { return session_; }
    CommandRegistry& commands() { return commands_; }
    AppServices& services() { return services_; }
    design::LensDocument* document() { return doc_ ? &*doc_ : nullptr; }

    bool openLens(const std::filesystem::path& path);
    // A structural edit as one undo step; tells the user why if refused.
    bool applyStructural(const std::string& label, const design::StructuralEdit& edit);
    bool applyJson(const std::string& label, const std::function<bool(design::Json&)>& change);
    void notify(const std::string& message);
    const design::MaterialCatalogue& materials() const { return materials_; }
    const design::CoatingCatalogue& coatings() const { return coatings_; }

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
    void dockNewPanels();
    bool readyForScreenshot() const;
    void updateJobs();
    void waitForWork();
    void hideForClose();
    bool saveScreenshot(const std::filesystem::path& file) const;
    void updateHdr();
    // The brightest value in the frame on screen, 1 = SDR white, sRGB-encoded.
    double brightestShown() const;
    ScriptRunner::Hooks scriptHooks();
    std::optional<double> query(const std::string& name) const;
    bool pickGhost(const nlohmann::json& args);
    // {"label": "3-8"}, {"rank": 0} (brightest first) or {"a": uuid, "b": uuid}.
    std::optional<design::GhostId> ghostFromArgs(const nlohmann::json& args) const;

    // Viewer commands: layers, passes, exposure, Solo / Off, the source, frame.dump.
    void registerViewerCommands();

    // Files. Each action that would drop unsaved changes asks first, unless
    // the args say {"discard": true} (scripts).
    void whenSafeToDiscard(const nlohmann::json& args, std::function<void()> action);
    void drawSavePrompt();
    void newLens();
    bool saveLens(const std::optional<std::filesystem::path>& path);
    bool saveLensAs(const std::optional<std::filesystem::path>& path);
    void showLens(design::LensDocument doc);
    void updateWindowTitle();
    void loadCatalogues();

    // Lens editing commands, working on the selection.
    void registerLensCommands();
    design::Json newLensElement(bool iris);
    bool selectFromArgs(const nlohmann::json& args);

    AppOptions options_;
    GLFWwindow* window_ = nullptr;
    std::unique_ptr<HdrPresent> hdr_;
    bool hdrShown_ = false;      // this frame goes through hdr_, not OpenGL's swap
    float hdrFixedPeak_ = 0.0f;  // a script's peak in nits; 0 follows the display
    float hdrSeenPeak_ = 0.0f;   // the display's peak as last read, and since when
    double hdrSeenAt_ = 0.0;
    bool imguiReady_ = false;
    bool quit_ = false;
    int framesToDraw_ = 3;  // keep drawing briefly after input so ImGui settles
    bool showImGuiDemo_ = false;
    bool showImPlotDemo_ = false;
    bool layoutDone_ = false;
    // Panels the saved layout doesn't know yet (added since it was saved):
    // docked beside a panel of the same area once their windows exist.
    std::vector<std::string> newPanels_;
    std::vector<std::string> focusPanels_;  // brought to the front on the next frame (panel.show)
    std::map<std::string, std::array<float, 5>> floatPanels_;  // panel.float: x, y, w, h, scroll
    int focusWaitFrames_ = 0;               // frames to hold focusPanels_ back
    int newPanelsFrame_ = 0;

    std::optional<design::LensDocument> doc_;
    design::Session session_;
    // The overridden snapshot lens() hands out, rebuilt when the document,
    // the overrides or the texture change.
    mutable LensPtr effective_;
    mutable LensPtr effectiveFrom_;
    mutable design::LensOverrides effectiveOverrides_;
    mutable std::shared_ptr<const ApertureImage> effectiveTexture_;
    // The front-glass texture override's image, loaded once per path.
    mutable std::string texturePath_;
    mutable std::shared_ptr<const ApertureImage> texture_;
    std::shared_ptr<const ApertureImage> frontTexture() const;
    CommandRegistry commands_;
    AppServicesImpl services_;
    std::unique_ptr<FlareRenderer> flare_;
    std::unique_ptr<GhostDragService> ghostDrag_;
    std::vector<std::filesystem::path> library_;
    int framesDumped_ = 0;  // frame.dump successes, for scripts
    std::string statusMessage_;
    double statusUntil_ = 0.0;  // the message clears after this time (glfw seconds)

    design::MaterialCatalogue materials_;
    design::CoatingCatalogue coatings_;
    ui::AppSettings settings_;
    std::filesystem::path settingsFile_;  // empty: don't keep settings (scripts, bench)
    std::filesystem::path resourcesDir_;
    std::string windowTitle_;
    bool savePrompt_ = false;
    std::function<void()> afterPrompt_;  // what to do once changes are saved or dropped
    std::optional<ScriptRunner> script_;
    std::optional<BenchRunner> bench_;
    std::map<std::string, std::array<float, 4>> panelRects_;  // content areas, for scripts

    PanelRegistry registry_;
    std::vector<PanelSlot> panels_;
    std::unique_ptr<design::JobPool> pool_;  // after panels_: destroyed first
};

}  // namespace gl
