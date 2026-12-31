// File handling and the lens editing commands. They go through the command
// registry, so the menus, the Optical Design Editor's toolbar, shortcuts and
// --script all reach the same code.
#include "app_window.h"

#include "gl/ui/file_dialog.h"

#include <GLFW/glfw3.h>
#include <imgui.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <cstdio>

namespace gl {

namespace {

constexpr double kNotifySeconds = 6.0;

std::filesystem::path exeDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::filesystem::path(buf).parent_path();
#elif defined(__APPLE__)
    char buf[4096];
    std::uint32_t size = sizeof(buf);
    std::error_code ec;
    if (_NSGetExecutablePath(buf, &size) == 0)
        if (const auto exe = std::filesystem::canonical(buf, ec); !ec) return exe.parent_path();
#endif
    return std::filesystem::current_path();
}

std::filesystem::path pathArg(const nlohmann::json& args) {
    const std::string s = args.value("path", std::string());
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

}  // namespace

// ---- Messages and edits -----------------------------------------------------

void AppWindow::notify(const std::string& message) {
    statusMessage_ = message;
    statusUntil_ = glfwGetTime() + kNotifySeconds;
    std::fprintf(stderr, "%s\n", message.c_str());
}

bool AppWindow::applyStructural(const std::string& label, const design::StructuralEdit& edit) {
    if (!doc_) return false;
    if (doc_->inGesture()) {
        notify("Finish the drag first.");
        return false;
    }
    std::string why;
    if (doc_->apply(label, edit, &why)) return true;
    notify(label + ": " + (why.empty() ? std::string("not possible") : why));
    return false;
}

bool AppWindow::applyJson(const std::string& label,
                          const std::function<bool(design::Json&)>& change) {
    if (!doc_ || doc_->inGesture()) return false;
    std::string why;
    if (doc_->applyJson(label, change, &why)) return true;
    if (!why.empty()) notify(label + ": " + why);
    return false;
}

// ---- Catalogues -------------------------------------------------------------

void AppWindow::loadCatalogues() {
    resourcesDir_ = exeDir() / "resources";
    std::error_code ec;
    if (!std::filesystem::is_directory(resourcesDir_ / "materials", ec))
        resourcesDir_ = std::filesystem::path(GL_DESIGNER_DIR) / "resources";
    const auto user = ui::AppSettings::folder();
    std::vector<std::string> problems;
    materials_ = design::MaterialCatalogue::load(resourcesDir_ / "materials",
                                                 user / "materials" / "user.json", &problems);
    coatings_ = design::CoatingCatalogue::load(resourcesDir_ / "coatings",
                                               user / "coatings" / "user.json", &problems);
    for (const auto& p : problems) std::fprintf(stderr, "Catalogue: %s\n", p.c_str());
    if (materials_.size() == 0) notify("No glass catalogue found in " + resourcesDir_.string());
}

// ---- Files -------------------------------------------------------------------

void AppWindow::whenSafeToDiscard(const nlohmann::json& args, std::function<void()> action) {
    if (!doc_ || !doc_->dirty() || args.value("discard", false)) {
        action();
        return;
    }
    afterPrompt_ = std::move(action);
    savePrompt_ = true;
}

void AppWindow::drawSavePrompt() {
    constexpr const char* kTitle = "Unsaved changes";
    if (savePrompt_) {
        ImGui::OpenPopup(kTitle);
        savePrompt_ = false;
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing,
                            ImVec2(0.5f, 0.5f));
    if (!ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    const std::string name = doc_ ? doc_->snapshot()->name : std::string();
    ImGui::Text("Save the changes to %s first?", name.c_str());
    ImGui::Spacing();
    const float w = ImGui::GetFontSize() * 7.0f;
    auto finish = [&] {
        auto action = std::move(afterPrompt_);
        afterPrompt_ = {};
        ImGui::CloseCurrentPopup();
        if (action) action();
    };
    if (ImGui::Button("Save", ImVec2(w, 0))) {
        if (saveLens(std::nullopt))
            finish();
        else
            ImGui::CloseCurrentPopup();  // cancelled or failed: keep everything as it is
    }
    ImGui::SameLine();
    if (ImGui::Button("Don't save", ImVec2(w, 0))) finish();
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(w, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        afterPrompt_ = {};
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void AppWindow::showLens(design::LensDocument doc) {
    if (ghostDrag_->active()) endGhostDrag();
    doc_ = std::move(doc);
    session_.picked = {};
    session_.pins.clear();
    session_.lockedElements.clear();
    session_.selection = {};
    session_.soloGhosts.clear();
    session_.offGhosts.clear();
    statusMessage_.clear();
}

void AppWindow::newLens() {
    showLens(design::LensDocument::create("Untitled lens"));
}

bool AppWindow::saveLensAs(const std::optional<std::filesystem::path>& given) {
    if (!doc_) return false;
    std::filesystem::path path;
    if (given) {
        path = *given;
    } else {
        const auto& current = doc_->path();
        const auto dir = !current.empty() ? current.parent_path() : settings_.lastOpenDir;
        std::string name = doc_->snapshot()->name;
        std::replace_if(
            name.begin(), name.end(),
            [](char c) { return std::string("\\/:*?\"<>|").find(c) != std::string::npos; }, '_');
        auto chosen = ui::saveFileDialog("Lens", "lens", dir, name + ".lens");
        if (!chosen) return false;
        path = *chosen;
    }
    std::string why;
    if (!doc_->save(path, &why)) {
        notify("Could not save: " + why);
        return false;
    }
    settings_.addRecent(path);
    settings_.lastOpenDir = path.parent_path();
    if (!settingsFile_.empty()) settings_.save(settingsFile_);
    notify("Saved " + path.filename().string());
    return true;
}

bool AppWindow::saveLens(const std::optional<std::filesystem::path>& given) {
    if (!doc_) return false;
    if (given || doc_->path().empty()) return saveLensAs(given);
    // Library lenses are read like any other file; saving over them is the
    // user's call, as in the old Designer.
    return saveLensAs(doc_->path());
}

void AppWindow::updateWindowTitle() {
    std::string title = "Ghostlight Designer";
    if (doc_) title += " - " + doc_->snapshot()->name + (doc_->dirty() ? " *" : "");
    if (title != windowTitle_) {
        windowTitle_ = title;
        glfwSetWindowTitle(window_, title.c_str());
    }
}

// ---- Lens editing commands ----------------------------------------------------

// A new singlet (or iris) sized like the selected lens.
design::Json AppWindow::newLensElement(bool iris) {
    double clear = 10.0;
    const LensPtr lens = this->lens();
    if (lens && !session_.selection.empty()) {
        const int e = lens->elementIndex(session_.selection.element);
        if (e >= 0) {
            clear = 0.0;
            const auto& el = (*lens->elements)[e];
            for (size_t k = 0; k < el.surfaceIds.size(); ++k)
                clear = std::max(
                    clear,
                    static_cast<double>(lens->system->surfaces[el.firstSurface + k].semi_aperture));
            if (clear <= 0.0) clear = 10.0;
        }
    }
    if (iris) {
        design::Json el = design::newIris(clear);
        bool haveStop = false;
        for (const auto& e : *lens->elements) haveStop = haveStop || e.isStop;
        if (haveStop)
            el["surfaces"][0].erase("is_stop");  // one stop per lens; this is a second iris
        return el;
    }
    int count = 0;
    for (const auto& e : *lens->elements) count += e.hasGlass ? 1 : 0;
    return design::newSinglet(std::to_string(count + 1), design::kDefaultGlassKey, clear);
}

// {"element": n} / {"surface": n} (counting from 1), {"material": k} with an
// element, or {"none": true}.
bool AppWindow::selectFromArgs(const nlohmann::json& args) {
    const LensPtr lens = this->lens();
    if (!lens) return false;
    if (args.value("none", false)) {
        session_.selection = {};
        return true;
    }
    if (args.contains("surface")) {
        const int i = args["surface"].get<int>() - 1;
        if (i < 0 || i >= static_cast<int>(lens->system->surfaces.size())) return false;
        const int e = lens->elementOfSurface(i);
        session_.selection = {(*lens->elements)[e].id, lens->system->surface_ids[i], -1};
        return true;
    }
    if (args.contains("element")) {
        const int e = args["element"].get<int>() - 1;
        if (e < 0 || e >= static_cast<int>(lens->elements->size())) return false;
        session_.selection = {(*lens->elements)[e].id, {}, args.value("material", -1)};
        return true;
    }
    return false;
}

void AppWindow::registerLensCommands() {
    auto hasLens = [this] { return doc_.has_value() && !doc_->inGesture(); };
    auto selectedElement = [this]() -> int {
        const LensPtr lens = this->lens();
        return lens && !session_.selection.empty() ? lens->elementIndex(session_.selection.element)
                                                   : -1;
    };

    // Files.
    commands_.add({"file.new",
                   "New lens",
                   "Ctrl+N",
                   [this](const nlohmann::json& a) { whenSafeToDiscard(a, [this] { newLens(); }); },
                   {}});
    commands_.add({"file.open",
                   "Open lens...",
                   "Ctrl+O",
                   [this](const nlohmann::json& a) {
                       std::filesystem::path path = pathArg(a);
                       whenSafeToDiscard(a, [this, path] {
                           std::filesystem::path p = path;
                           if (p.empty()) {
                               auto chosen =
                                   ui::openFileDialog("Lens", "lens", settings_.lastOpenDir);
                               if (!chosen) return;
                               p = *chosen;
                           }
                           openLens(p);
                       });
                   },
                   {}});
    commands_.add({"file.save", "Save", "Ctrl+S",
                   [this](const nlohmann::json& a) {
                       const auto p = pathArg(a);
                       saveLens(p.empty() ? std::nullopt : std::optional(p));
                   },
                   hasLens});
    commands_.add({"file.saveAs", "Save as...", "Ctrl+Shift+S",
                   [this](const nlohmann::json& a) {
                       const auto p = pathArg(a);
                       saveLensAs(p.empty() ? std::nullopt : std::optional(p));
                   },
                   hasLens});
    commands_.add({"file.openRecent",
                   "Open recent",
                   "",
                   [this](const nlohmann::json& a) {
                       const size_t i = a.value("index", 0);
                       if (i >= settings_.recentFiles.size()) return;
                       const auto path = settings_.recentFiles[i];
                       whenSafeToDiscard(a, [this, path] { openLens(path); });
                   },
                   {}});

    // Selection.
    commands_.add(
        {"select", "Select", "", [this](const nlohmann::json& a) { selectFromArgs(a); }, hasLens});

    // Adding.
    commands_.add({"lens.addElement", "Add lens", "",
                   [this, selectedElement](const nlohmann::json& a) {
                       const LensPtr lens = this->lens();
                       design::Json el = newLensElement(false);
                       const std::string glass =
                           a.value("glass", std::string(design::kDefaultGlassKey));
                       design::Json glasses = design::Json::object();
                       if (const auto* m = materials_.byKey(glass)) {
                           glasses[m->key] = m->lensEntry();
                       } else {
                           // No catalogue here: a lens-only crown glass instead.
                           const std::string key = design::newCustomGlassKey();
                           glasses[key] = design::abbeGlass(key, design::kDefaultCustomNd,
                                                            design::kDefaultCustomVd);
                       }
                       el["materials"][0]["glass"] = glasses.begin().key();
                       const int e = selectedElement();
                       std::string after;
                       if (e >= 0) {
                           const int at = a.value("before", false) ? e - 1 : e;
                           if (at >= 0) after = (*lens->elements)[at].id;
                       }
                       const std::string id = el["id"];
                       if (applyStructural("Add lens", design::InsertElement{after, el, glasses}))
                           session_.selection = {id, {}, -1};
                   },
                   hasLens});
    commands_.add({"lens.addIris", "Add iris", "",
                   [this, selectedElement](const nlohmann::json&) {
                       const LensPtr lens = this->lens();
                       design::Json el = newLensElement(true);
                       const int e = selectedElement();
                       const std::string after = e >= 0 ? (*lens->elements)[e].id : std::string();
                       const std::string id = el["id"], sid = el["surfaces"][0]["id"];
                       if (applyStructural("Add iris", design::InsertElement{after, el, {}}))
                           session_.selection = {id, sid, -1};
                   },
                   hasLens});
    commands_.add({"lens.addSurface", "Add surface", "",
                   [this, selectedElement](const nlohmann::json&) {
                       const LensPtr lens = this->lens();
                       const int e = selectedElement();
                       if (e < 0) return;
                       const std::string after = !session_.selection.surface.empty()
                                                     ? session_.selection.surface
                                                     : (*lens->elements)[e].surfaceIds.back();
                       applyStructural("Add surface", design::InsertSurface{after});
                   },
                   [hasLens, selectedElement] { return hasLens() && selectedElement() >= 0; }});

    // Changing.
    commands_.add({"lens.delete", "Delete", "Delete",
                   [this, selectedElement](const nlohmann::json&) {
                       const LensPtr lens = this->lens();
                       const int e = selectedElement();
                       if (e < 0) return;
                       const auto& el = (*lens->elements)[e];
                       const bool iris = !el.hasGlass && el.surfaceIds.size() == 1;
                       if (!session_.selection.surface.empty() && !iris &&
                           el.surfaceIds.size() > 1) {
                           const int i = lens->surfaceIndex(session_.selection.surface);
                           if (applyStructural("Delete surface " + std::to_string(i + 1),
                                               design::DeleteSurface{session_.selection.surface}))
                               session_.selection = {el.id, {}, -1};
                       } else if (applyStructural(iris ? "Delete iris" : "Delete lens " + el.name,
                                                  design::DeleteElement{el.id})) {
                           session_.selection = {};
                       }
                   },
                   [hasLens, selectedElement] { return hasLens() && selectedElement() >= 0; }});
    commands_.add(
        {"lens.duplicate", "Duplicate lens", "",
         [this, selectedElement](const nlohmann::json&) {
             const LensPtr lens = this->lens();
             const int e = selectedElement();
             if (e < 0) return;
             const design::Json copy = design::duplicateElement((*lens->json)["optical_system"][e]);
             const std::string id = copy["id"];
             if (applyStructural("Duplicate lens",
                                 design::InsertElement{(*lens->elements)[e].id, copy, {}}))
                 session_.selection = {id, {}, -1};
         },
         [hasLens, selectedElement] { return hasLens() && selectedElement() >= 0; }});
    for (const int by : {-1, 1}) {
        commands_.add(
            {by < 0 ? "lens.moveUp" : "lens.moveDown",
             by < 0 ? "Move towards the light" : "Move towards the sensor", "",
             [this, selectedElement, by](const nlohmann::json&) {
                 const int e = selectedElement();
                 if (e < 0) return;
                 applyStructural("Move lens", design::MoveElement{(*lens()->elements)[e].id, by});
             },
             [this, hasLens, selectedElement, by] {
                 const int e = selectedElement();
                 if (!hasLens() || e < 0) return false;
                 const int n = static_cast<int>(lens()->elements->size());
                 return by < 0 ? e > 0 : e + 1 < n;
             }});
    }

    // Values by number, for scripts: {"surface": n, "field": "radius"|"gap"|"clear"|"conic",
    // "value": v}.
    commands_.add({"lens.set", "Set a value", "",
                   [this](const nlohmann::json& a) {
                       const LensPtr lens = this->lens();
                       const int i = a.value("surface", 0) - 1;
                       if (i < 0 || i >= static_cast<int>(lens->system->surfaces.size())) return;
                       const std::string field = a.value("field", std::string());
                       using K = design::LensEdit::Kind;
                       const K kind = field == "gap"     ? K::Gap
                                      : field == "clear" ? K::ClearRadius
                                      : field == "conic" ? K::Conic
                                                         : K::Radius;
                       if (!doc_->apply("Set " + field, {{kind, lens->system->surface_ids[i],
                                                          a.value("value", 0.0)}}))
                           notify("Set " + field + ": refused");
                   },
                   hasLens});
    // {"element": n, "index": k, "key": "Schott_N-SF5"}
    commands_.add(
        {"lens.setGlass", "Set glass", "",
         [this](const nlohmann::json& a) {
             const LensPtr lens = this->lens();
             const int e = a.value("element", 0) - 1;
             if (e < 0 || e >= static_cast<int>(lens->elements->size())) return;
             const auto* m = materials_.byKey(a.value("key", std::string()));
             if (!m) {
                 notify("No glass " + a.value("key", std::string()) + " in the catalogue");
                 return;
             }
             applyStructural("Set glass " + m->displayName,
                             design::SetMaterial{(*lens->elements)[e].id, a.value("index", 0),
                                                 m->key, m->lensEntry()});
         },
         hasLens});
    // {"name": "..."} renames the lens; with {"element": n}, that element.
    commands_.add({"lens.rename", "Rename", "",
                   [this](const nlohmann::json& a) {
                       const std::string name = a.value("name", std::string());
                       if (a.contains("element")) {
                           const int e = a["element"].get<int>() - 1;
                           if (e >= 0 && e < static_cast<int>(lens()->elements->size()))
                               applyStructural("Rename lens", design::RenameElement{
                                                                  (*lens()->elements)[e].id, name});
                       } else {
                           applyStructural("Rename lens", design::RenameLens{name});
                       }
                   },
                   hasLens});
}

}  // namespace gl
