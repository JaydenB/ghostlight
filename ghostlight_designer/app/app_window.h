#pragma once

#include "gl/ui/panel.h"
#include "gl/ui/panel_registry.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

struct GLFWwindow;

namespace gl {

struct AppOptions {
    // Save the window to this PNG after a few frames, then quit.
    std::optional<std::filesystem::path> screenshot;
};

class AppWindow {
public:
    explicit AppWindow(AppOptions options);
    ~AppWindow();
    AppWindow(const AppWindow&) = delete;
    AppWindow& operator=(const AppWindow&) = delete;

    // Returns the process exit code.
    int run();

private:
    struct PanelSlot {
        std::unique_ptr<Panel> panel;
        PanelContext context;
        bool open = true;
    };

    bool init();
    void shutdown();
    void drawFrame();
    void drawMenuBar();
    void waitForWork();
    bool saveScreenshot(const std::filesystem::path& file) const;

    AppOptions options_;
    GLFWwindow* window_ = nullptr;
    bool imguiReady_ = false;
    bool quit_ = false;
    int framesToDraw_ = 3;  // keep drawing briefly after input so ImGui settles
    bool showImGuiDemo_ = false;
    bool showImPlotDemo_ = false;
    PanelRegistry registry_;
    std::vector<PanelSlot> panels_;
};

}  // namespace gl
