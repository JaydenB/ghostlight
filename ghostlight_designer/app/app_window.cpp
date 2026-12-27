#include "app_window.h"

#include "register.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>
#include <stb_image_write.h>

#include <cstdio>
#include <vector>

namespace gl {

namespace {
constexpr int kScreenshotFrames = 5;  // let docking and fonts settle first
constexpr double kIdleWaitSeconds = 0.25;

void glfwErrorCallback(int code, const char* message) {
    std::fprintf(stderr, "GLFW error %d: %s\n", code, message);
}
}  // namespace

AppWindow::AppWindow(AppOptions options) : options_(std::move(options)) {
    registerPanels(registry_);
    for (const auto& entry : registry_.entries()) panels_.push_back({entry.make(), {}, true});
}

AppWindow::~AppWindow() {
    shutdown();
}

bool AppWindow::init() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) return false;

    // OpenGL 4.1 core for everything (SPEC section 8).
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

    const float scale = ImGui_ImplGlfw_GetContentScaleForMonitor(glfwGetPrimaryMonitor());
    window_ = glfwCreateWindow(static_cast<int>(1600 * scale), static_cast<int>(900 * scale),
                               "Ghostlight Designer", nullptr, nullptr);
    if (!window_) return false;
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    // Separate windows stay off: panels never leave the main window.
    io.ConfigFlags &= ~ImGuiConfigFlags_ViewportsEnable;
    io.ConfigDpiScaleFonts = true;
    // A screenshot must not depend on a layout saved by an earlier run.
    if (options_.screenshot) io.IniFilename = nullptr;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;

    ImGui_ImplGlfw_InitForOpenGL(window_, true);
    ImGui_ImplOpenGL3_Init("#version 410");
    imguiReady_ = true;
    return true;
}

void AppWindow::shutdown() {
    if (imguiReady_) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
        imguiReady_ = false;
    }
    if (window_) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
        glfwTerminate();
    }
}

int AppWindow::run() {
    if (!init()) {
        std::fprintf(stderr, "Could not open a window with OpenGL 4.1.\n");
        return 1;
    }

    int frame = 0;
    while (!quit_ && !glfwWindowShouldClose(window_)) {
        if (options_.screenshot) {
            glfwPollEvents();
        } else {
            waitForWork();
        }
        drawFrame();
        ++frame;

        if (options_.screenshot && frame >= kScreenshotFrames) {
            const bool ok = saveScreenshot(*options_.screenshot);
            if (!ok)
                std::fprintf(stderr, "Could not write %s\n", options_.screenshot->string().c_str());
            return ok ? 0 : 1;
        }
        glfwSwapBuffers(window_);
    }
    return 0;
}

// Sleep when nothing is happening, so the GPU stays free for rendering.
void AppWindow::waitForWork() {
    if (framesToDraw_ > 0 || ImGui::GetIO().WantTextInput) {
        glfwPollEvents();
        if (framesToDraw_ > 0) --framesToDraw_;
        return;
    }
    const double before = glfwGetTime();
    glfwWaitEventsTimeout(kIdleWaitSeconds);
    const bool woken_by_input = glfwGetTime() - before < kIdleWaitSeconds;
    framesToDraw_ = woken_by_input ? 3 : 0;
}

void AppWindow::drawFrame() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    drawMenuBar();
    ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport());

    for (auto& slot : panels_) {
        if (!slot.open) continue;
        if (ImGui::Begin(slot.panel->title(), &slot.open)) slot.panel->draw(slot.context);
        ImGui::End();
    }
    if (showImGuiDemo_) ImGui::ShowDemoWindow(&showImGuiDemo_);
    if (showImPlotDemo_) ImPlot::ShowDemoWindow(&showImPlotDemo_);

    ImGui::Render();
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(window_, &width, &height);
    glViewport(0, 0, width, height);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void AppWindow::drawMenuBar() {
    if (!ImGui::BeginMainMenuBar()) return;
    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("Quit", "Alt+F4")) quit_ = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Window")) {
        for (auto& slot : panels_) ImGui::MenuItem(slot.panel->title(), nullptr, &slot.open);
        if (!panels_.empty()) ImGui::Separator();
        ImGui::MenuItem("ImGui demo", nullptr, &showImGuiDemo_);
        ImGui::MenuItem("ImPlot demo", nullptr, &showImPlotDemo_);
        ImGui::EndMenu();
    }
    ImGui::EndMainMenuBar();
}

bool AppWindow::saveScreenshot(const std::filesystem::path& file) const {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(window_, &width, &height);
    if (width <= 0 || height <= 0) return false;

    std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 4);
    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());

    stbi_flip_vertically_on_write(1);  // OpenGL rows run bottom to top
    return stbi_write_png(file.string().c_str(), width, height, 4, pixels.data(), width * 4) != 0;
}

}  // namespace gl
