#include "app_window.h"

#include "register.h"

#include "gl/ui/gl.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <imgui_internal.h>
#include <implot.h>
#include <stb_image_write.h>

#include <algorithm>
#include <cstdio>
#include <thread>
#include <vector>

namespace gl {

namespace {
constexpr int kScreenshotFrames = 5;          // let docking and fonts settle first
constexpr double kScreenshotTimeoutS = 60.0;  // give up waiting for a settled frame
constexpr double kIdleWaitSeconds = 0.25;

void glfwErrorCallback(int code, const char* message) {
    std::fprintf(stderr, "GLFW error %d: %s\n", code, message);
}

// Wakes the UI thread from glfwWaitEvents. Safe from any thread.
void wakeUi() {
    glfwPostEmptyEvent();
}

std::vector<std::filesystem::path> findLibraryLenses() {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(GL_LENSES_DIR, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file() && it->path().extension() == ".lens") out.push_back(it->path());
    }
    std::sort(out.begin(), out.end());
    return out;
}
}  // namespace

// ---- PanelSlotContext -------------------------------------------------------

LensPtr PanelSlotContext::lens() const {
    return app_.lens();
}
design::Session& PanelSlotContext::session() {
    return app_.session();
}
CommandRegistry& PanelSlotContext::commands() {
    return app_.commands();
}
AppServices& PanelSlotContext::services() {
    return app_.services();
}
bool PanelSlotContext::edit(const std::string& label, const design::LensDelta& delta) {
    auto* doc = app_.document();
    return doc && doc->apply(label, delta);
}
bool PanelSlotContext::edit(const std::string& label, const design::StructuralEdit& edit) {
    return app_.applyStructural(label, edit);
}
bool PanelSlotContext::editJson(const std::string& label,
                                const std::function<bool(design::Json&)>& change) {
    return app_.applyJson(label, change);
}
void PanelSlotContext::beginGesture(const std::string& label) {
    if (auto* doc = app_.document()) doc->beginGesture(label);
}
bool PanelSlotContext::updateGesture(const design::LensDelta& delta) {
    auto* doc = app_.document();
    return doc && doc->updateGesture(delta);
}
void PanelSlotContext::markRegion(const char* name, float x, float y, float w, float h) {
    app_.setRegion(title + "/" + name, {x, y, w, h});
}
void PanelSlotContext::endGesture(bool commit) {
    if (auto* doc = app_.document()) doc->endGesture(commit);
}

// ---- AppWindow --------------------------------------------------------------

AppWindow::AppWindow(AppOptions options) : options_(std::move(options)) {
    library_ = findLibraryLenses();
    registerCommands();
    registerPanels(registry_);
    for (const auto& entry : registry_.entries())
        panels_.push_back(
            {entry.make(), std::make_unique<PanelSlotContext>(*this), true, entry.area});
    for (auto& slot : panels_) slot.context->title = slot.panel->title();
    const unsigned threads = std::max(2u, std::thread::hardware_concurrency() / 2);
    pool_ = std::make_unique<design::JobPool>(threads, wakeUi);
    flare_ = std::make_unique<FlareRenderer>(wakeUi);
    ghostDrag_ = std::make_unique<GhostDragService>(wakeUi);
    services_.renderer = flare_.get();
    services_.app = this;
}

AppWindow::~AppWindow() {
    pool_.reset();  // stop workers before panels and the window go
    ghostDrag_.reset();
    services_.renderer = nullptr;
    flare_.reset();  // its GL objects need the context, so before shutdown()
    shutdown();
}

void AppServicesImpl::beginGhostDrag(const design::GhostId& ghost, GhostDragMode mode,
                                     float pointerX, float pointerY) {
    app->beginGhostDrag(ghost, mode, pointerX, pointerY);
}
void AppServicesImpl::moveGhostDrag(float pointerX, float pointerY) {
    app->moveGhostDrag(pointerX, pointerY);
}
void AppServicesImpl::endGhostDrag() {
    app->endGhostDrag();
}
const GhostDragState& AppServicesImpl::ghostDrag() const {
    return app->ghostDragState();
}
const design::MaterialCatalogue& AppServicesImpl::materials() const {
    return app->materials();
}
const design::CoatingCatalogue& AppServicesImpl::coatings() const {
    return app->coatings();
}
void AppServicesImpl::notify(const std::string& message) {
    app->notify(message);
}

void AppWindow::beginGhostDrag(const design::GhostId& ghost, GhostDragMode mode, float px,
                               float py) {
    if (!doc_ || doc_->inGesture()) return;
    const LensPtr lens = this->lens();
    const int a = lens->surfaceIndex(ghost.surfA);
    const int b = lens->surfaceIndex(ghost.surfB);
    const std::string label = std::string(mode == GhostDragMode::Move ? "Move" : "Resize") +
                              " ghost " + design::ghostLabel(a, b);
    doc_->beginGesture(label);
    session_.dragging = true;
    ghostDrag_->begin(lens, flare_->context(), session_, ghost, mode, px, py);
}

void AppWindow::moveGhostDrag(float px, float py) {
    ghostDrag_->move(px, py);
}

void AppWindow::endGhostDrag() {
    if (!ghostDrag_->active()) return;
    // Take a result that already arrived, then close the gesture.
    if (auto d = ghostDrag_->poll(); d && doc_) doc_->updateGesture(*d);
    ghostDrag_->end();
    if (doc_) doc_->endGesture(true);
    session_.dragging = false;
}

bool AppWindow::openLens(const std::filesystem::path& path) {
    if (doc_ && doc_->inGesture()) return false;
    std::string why;
    auto doc = design::LensDocument::open(path, &why);
    if (!doc) {
        notify("Could not open " + path.filename().string() + (why.empty() ? "" : ": " + why));
        settings_.removeRecent(path);
        return false;
    }
    showLens(std::move(*doc));
    settings_.addRecent(path);
    settings_.lastOpenDir = path.parent_path();
    if (!settingsFile_.empty()) settings_.save(settingsFile_);
    return true;
}

void AppWindow::registerCommands() {
    commands_.add(
        {"app.quit",
         "Quit",
         "",
         [this](const nlohmann::json& a) { whenSafeToDiscard(a, [this] { quit_ = true; }); },
         {}});
    // Kept from milestone 1 for scripts: the same as file.open with a path.
    commands_.add({"lens.open",
                   "Open lens",
                   "",
                   [this](const nlohmann::json& a) {
                       if (a.contains("path")) commands_.run("file.open", a);
                   },
                   {}});
    registerLensCommands();
    commands_.add({"edit.undo", "Undo", "Ctrl+Z",
                   [this](const nlohmann::json&) {
                       if (doc_) doc_->undo();
                   },
                   [this] { return doc_ && doc_->canUndo() && !doc_->inGesture(); }});
    commands_.add({"edit.redo", "Redo", "Ctrl+Y,Ctrl+Shift+Z",
                   [this](const nlohmann::json&) {
                       if (doc_) doc_->redo();
                   },
                   [this] { return doc_ && doc_->canRedo() && !doc_->inGesture(); }});
    commands_.add({"ghost.pick", "Pick ghost", "",
                   [this](const nlohmann::json& a) { pickGhost(a); },
                   [this] { return flare_ && flare_->context() != nullptr; }});
    commands_.add({"ghost.clear",
                   "Clear ghost pick",
                   "",
                   [this](const nlohmann::json&) { session_.picked = {}; },
                   {}});
    commands_.add({"light.set",
                   "Move light",
                   "",
                   [this](const nlohmann::json& a) {
                       session_.lightX = a.value("x", session_.lightX);
                       session_.lightY = a.value("y", session_.lightY);
                   },
                   {}});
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
    // Screenshots, scripts and the bench must not depend on, or leave behind,
    // a saved layout or settings.
    static std::string iniPath;
    if (options_.screenshot || options_.script || options_.bench) {
        io.IniFilename = nullptr;
    } else {
        settingsFile_ = ui::AppSettings::defaultFile();
        settings_ = ui::AppSettings::load(settingsFile_);
        session_.gainStops = settings_.gainStops;
        std::error_code ec;
        std::filesystem::create_directories(ui::AppSettings::folder(), ec);
        const auto u8 = (ui::AppSettings::folder() / "imgui.ini").u8string();
        iniPath.assign(u8.begin(), u8.end());
        io.IniFilename = iniPath.c_str();
    }

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;

    ImGui_ImplGlfw_InitForOpenGL(window_, true);
    ImGui_ImplOpenGL3_Init("#version 410");
    imguiReady_ = true;

    if (!ui::loadGl()) {
        std::fprintf(stderr, "Could not load OpenGL functions.\n");
        return false;
    }
    flare_->initGl();

    loadCatalogues();
    openLens(options_.lens.value_or(std::filesystem::path(GL_LENSES_DIR) / "Helios44.lens"));
    return true;
}

void AppWindow::shutdown() {
    if (!settingsFile_.empty()) {
        settings_.gainStops = session_.gainStops;
        settings_.save(settingsFile_);
    }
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
    if (options_.script) {
        std::string error;
        script_ = ScriptRunner::load(*options_.script, error);
        if (!script_) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 2;
        }
    }
    if (!init()) {
        std::fprintf(stderr, "Could not open a window with OpenGL 4.1.\n");
        return 1;
    }
    const auto hooks = scriptHooks();
    if (options_.bench) {
        std::vector<std::filesystem::path> lenses;
        if (options_.lens) {
            lenses.push_back(*options_.lens);
        } else {
            lenses = {std::filesystem::path(GL_LENSES_DIR) / "Helios44.lens",
                      std::filesystem::path(GL_LENSES_DIR) / "anamorphic" /
                          "Sirui_Venus_50mm_T2.9_1.6X_US20220196995A1.lens"};
        }
        bench_.emplace(std::move(lenses), *options_.bench);
        flare_->setBenchmark(true);
        glfwSwapInterval(0);  // measure the work, not the display's refresh
    }
    double lastUiMs = 0.0;

    int frame = 0;
    const double start = glfwGetTime();
    while (!quit_) {
        if (glfwWindowShouldClose(window_)) {
            // Closing the window asks about unsaved changes, as Quit does.
            glfwSetWindowShouldClose(window_, GLFW_FALSE);
            if (options_.screenshot || script_ || bench_) break;
            whenSafeToDiscard({}, [this] { quit_ = true; });
        }
        if (options_.screenshot || script_ || bench_) {
            glfwPollEvents();
        } else {
            waitForWork();
        }
        if (bench_) {
            bench_->beforeFrame(*this, lastUiMs);
            if (bench_->finished()) return bench_->failed() ? 1 : 0;
        }
        const double frameStart = glfwGetTime();
        drawFrame(script_ ? &hooks : nullptr);
        lastUiMs = (glfwGetTime() - frameStart) * 1000.0;
        ++frame;

        if (script_) {
            script_->afterFrame(hooks);
            if (glfwGetTime() - start > script_->timeoutSeconds) {
                std::fprintf(stderr, "Script timed out.\n");
                return 1;
            }
            if (script_->finished()) return script_->failed() ? 1 : 0;
        }

        const bool timedOut = glfwGetTime() - start > kScreenshotTimeoutS;
        if (options_.screenshot && frame >= kScreenshotFrames &&
            (readyForScreenshot() || timedOut)) {
            if (timedOut) std::fprintf(stderr, "Screenshot taken before the frame settled.\n");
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
    const bool woken = glfwGetTime() - before < kIdleWaitSeconds;
    framesToDraw_ = woken ? 3 : 0;
}

// Collect finished job results, and start jobs whose inputs changed.
void AppWindow::updateJobs() {
    const LensPtr lens = this->lens();
    const std::uint64_t revision = lens ? lens->revision : 0;
    const auto flare = flare_->context();
    for (auto& slot : panels_) {
        auto& cx = *slot.context;
        if (auto r = cx.slot->take()) cx.latest = std::move(r->value);

        const bool changed = revision != cx.lastRevision || !cx.lastSession ||
                             !(*cx.lastSession == session_) || flare != cx.lastFlare ||
                             cx.recomputeRequested_;
        if (!changed) continue;
        cx.lastRevision = revision;
        cx.lastSession = session_;
        cx.lastFlare = flare;
        cx.recomputeRequested_ = false;
        Job job = slot.panel->job(JobInputs{lens, session_, flare});
        if (!job) continue;
        const std::uint64_t serial = cx.nextSerial++;
        pool_->submit(slot.panel->title(),
                      [job = std::move(job), out = cx.slot, serial] { out->put(serial, job()); });
    }
}

void AppWindow::drawFrame(const ScriptRunner::Hooks* scriptHooks) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    // Script input goes in after the backend has read the real cursor, so the
    // script's mouse position wins over wherever the OS cursor happens to be.
    if (script_ && scriptHooks) script_->beforeFrame(*scriptHooks);
    ImGui::NewFrame();

    commands_.handleShortcuts();
    if (ghostDrag_->active())
        if (auto d = ghostDrag_->poll(); d && doc_) doc_->updateGesture(*d);
    // The renderer first: a new calibration or ghost ranking it collects must
    // reach this frame's panel jobs.
    flare_->update(lens(), session_);
    updateJobs();
    if (!statusMessage_.empty() && statusUntil_ > 0.0 && glfwGetTime() > statusUntil_) {
        statusMessage_.clear();
        statusUntil_ = 0.0;
    }
    drawMenuBar();
    const ImGuiID dockspace = ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport());
    if (!layoutDone_) {
        applyDefaultLayout(dockspace);
        layoutDone_ = true;
    }

    panelRects_.clear();
    for (auto& slot : panels_) {
        if (!slot.open) continue;
        if (ImGui::Begin(slot.panel->title(), &slot.open)) {
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const ImVec2 a = ImGui::GetContentRegionAvail();
            panelRects_[slot.panel->title()] = {p.x, p.y, a.x, a.y};
            slot.panel->draw(*slot.context);
        }
        ImGui::End();
    }
    drawSavePrompt();
    updateWindowTitle();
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

// The Flare workspace from the mockup, used when there is no saved layout.
void AppWindow::applyDefaultLayout(unsigned dockspace) {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.IniFilename && std::filesystem::exists(io.IniFilename)) return;
    ImGui::DockBuilderRemoveNode(dockspace);
    ImGui::DockBuilderAddNode(dockspace, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace, ImGui::GetMainViewport()->WorkSize);
    ImGuiID main = dockspace;
    const ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.22f, nullptr, &main);
    const ImGuiID middle = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.36f, nullptr, &main);
    const ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.38f, nullptr, &main);
    for (const auto& slot : panels_) {
        ImGuiID target = main;
        switch (slot.area) {
            case PanelRegistry::Area::Main:
                target = main;
                break;
            case PanelRegistry::Area::Bottom:
                target = bottom;
                break;
            case PanelRegistry::Area::Middle:
                target = middle;
                break;
            case PanelRegistry::Area::Right:
                target = right;
                break;
        }
        ImGui::DockBuilderDockWindow(slot.panel->title(), target);
    }
    ImGui::DockBuilderFinish(dockspace);
}

// For --screenshot: the flare has settled (or can't render) and no panel job
// is still running.
bool AppWindow::readyForScreenshot() const {
    const bool flareDone = flare_->settled() || !flare_->image().message.empty();
    return flareDone && pool_->idle();
}

void AppWindow::drawMenuBar() {
    if (!ImGui::BeginMainMenuBar()) return;
    if (ImGui::BeginMenu("File")) {
        commands_.menuItem("file.new");
        commands_.menuItem("file.open");
        if (ImGui::BeginMenu("Open recent", !settings_.recentFiles.empty())) {
            for (size_t i = 0; i < settings_.recentFiles.size(); ++i) {
                const auto& p = settings_.recentFiles[i];
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::MenuItem(p.filename().string().c_str()))
                    commands_.run("file.openRecent", {{"index", i}});
                ImGui::SetItemTooltip("%s", p.string().c_str());
                ImGui::PopID();
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Open from library", !library_.empty())) {
            const std::filesystem::path root = GL_LENSES_DIR;
            for (const auto& p : library_) {
                const std::string name = std::filesystem::relative(p, root).generic_string();
                if (ImGui::MenuItem(name.c_str()))
                    commands_.run("lens.open", {{"path", p.string()}});
            }
            ImGui::EndMenu();
        }
        ImGui::Separator();
        commands_.menuItem("file.save");
        commands_.menuItem("file.saveAs");
        ImGui::Separator();
        commands_.menuItem("app.quit");
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Edit")) {
        commands_.menuItem("edit.undo");
        commands_.menuItem("edit.redo");
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Lens")) {
        commands_.menuItem("lens.addElement");
        commands_.menuItem("lens.addIris");
        commands_.menuItem("lens.addSurface");
        commands_.menuItem("lens.duplicate");
        ImGui::Separator();
        commands_.menuItem("lens.moveUp");
        commands_.menuItem("lens.moveDown");
        ImGui::Separator();
        commands_.menuItem("lens.delete");
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Window")) {
        for (auto& slot : panels_) ImGui::MenuItem(slot.panel->title(), nullptr, &slot.open);
        if (!panels_.empty()) ImGui::Separator();
        ImGui::MenuItem("ImGui demo", nullptr, &showImGuiDemo_);
        ImGui::MenuItem("ImPlot demo", nullptr, &showImPlotDemo_);
        ImGui::EndMenu();
    }
    // Lens name, or why there is none, on the right.
    const LensPtr lens = this->lens();
    const std::string right = !statusMessage_.empty() ? statusMessage_
                              : lens                  ? lens->name
                                                      : std::string("No lens open");
    const float w = ImGui::CalcTextSize(right.c_str()).x + ImGui::GetStyle().ItemSpacing.x * 2;
    ImGui::SameLine(ImGui::GetWindowWidth() - w);
    ImGui::TextUnformatted(right.c_str());
    ImGui::EndMainMenuBar();
}

ScriptRunner::Hooks AppWindow::scriptHooks() {
    ScriptRunner::Hooks h;
    h.runCommand = [this](const std::string& id, const nlohmann::json& args) {
        return commands_.run(id, args);
    };
    h.settled = [this] { return readyForScreenshot(); };
    h.panelRect = [this](const std::string& panel, float rect[4]) {
        auto it = panelRects_.find(panel);
        if (it == panelRects_.end()) return false;
        for (int i = 0; i < 4; ++i) rect[i] = it->second[i];
        return true;
    };
    h.screenshot = [this](const std::filesystem::path& p) { return saveScreenshot(p); };
    h.query = [this](const std::string& name) { return query(name); };
    return h;
}

// Values a script's "expect" step can check.
std::optional<double> AppWindow::query(const std::string& name) const {
    if (name == "undo_steps") return doc_ ? static_cast<double>(doc_->undoCount()) : 0.0;
    if (name == "revision") return doc_ ? static_cast<double>(doc_->snapshot()->revision) : 0.0;
    if (name == "picked") return session_.picked.empty() ? 0.0 : 1.0;
    if (name == "light_x") return session_.lightX;
    if (name == "light_y") return session_.lightY;
    if (name == "dirty") return doc_ && doc_->dirty() ? 1.0 : 0.0;
    if (name == "selected_surface")
        return doc_ ? static_cast<double>(
                          doc_->snapshot()->surfaceIndex(session_.selection.surface) + 1)
                    : 0.0;
    if (name == "element_count")
        return doc_ ? static_cast<double>(doc_->snapshot()->elements->size()) : 0.0;
    if (name == "surface_count")
        return doc_ ? static_cast<double>(doc_->snapshot()->system->surfaces.size()) : 0.0;
    if (name == "glass_count") {
        if (!doc_) return 0.0;
        double n = 0;
        for (const auto& e : *doc_->snapshot()->elements) n += e.hasGlass ? 1 : 0;
        return n;
    }
    // "radius_3", "gap_3": a surface's value, counting surfaces from 1.
    for (const char* what : {"radius_", "gap_"}) {
        const std::string prefix = what;
        if (name.rfind(prefix, 0) == 0 && doc_) {
            const int i = std::stoi(name.substr(prefix.size())) - 1;
            const auto& surfaces = doc_->snapshot()->system->surfaces;
            if (i < 0 || i >= static_cast<int>(surfaces.size())) return std::nullopt;
            return prefix == "radius_" ? surfaces[i].radius : surfaces[i].thickness;
        }
    }
    if (name == "drag_updates") return ghostDrag_->state().updates;
    if (name == "drag_out_of_reach") return ghostDrag_->state().outOfReach ? 1.0 : 0.0;
    return std::nullopt;
}

// {"label": "3-8"} or {"rank": 0} (0 = brightest by the last survey).
bool AppWindow::pickGhost(const nlohmann::json& args) {
    const LensPtr lens = this->lens();
    const auto ctx = flare_->context();
    if (!lens || !ctx) return false;
    if (args.contains("rank")) {
        const size_t k = args["rank"].get<size_t>();
        if (k >= ctx->ghosts.size()) return false;
        session_.picked = {ctx->ghosts[k].idA, ctx->ghosts[k].idB};
        return true;
    }
    const std::string label = args.value("label", std::string());
    const auto dash = label.find('-');
    if (dash == std::string::npos) return false;
    const int a = std::stoi(label.substr(0, dash)) - 1;
    const int b = std::stoi(label.substr(dash + 1)) - 1;
    const auto& ids = lens->system->surface_ids;
    if (a < 0 || b <= a || b >= static_cast<int>(ids.size())) return false;
    session_.picked = {ids[a], ids[b]};
    return true;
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
