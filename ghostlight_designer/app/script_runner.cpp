#include "script_runner.h"

#include <imgui.h>

#include <cstdio>
#include <fstream>
#include <sstream>

namespace gl {

namespace {

ImGuiKey keyFromName(const std::string& k) {
    if (k.size() == 1 && k[0] >= 'A' && k[0] <= 'Z')
        return static_cast<ImGuiKey>(ImGuiKey_A + (k[0] - 'A'));
    if (k == "Escape") return ImGuiKey_Escape;
    if (k == "Enter") return ImGuiKey_Enter;
    if (k == "Tab") return ImGuiKey_Tab;
    return ImGuiKey_None;
}

}  // namespace

std::optional<ScriptRunner> ScriptRunner::load(const std::filesystem::path& file,
                                               std::string& error) {
    nlohmann::json doc;
    try {
        std::ifstream in(file);
        if (!in) {
            error = "Cannot open script " + file.string();
            return std::nullopt;
        }
        in >> doc;
    } catch (const std::exception& e) {
        error = std::string("Bad script JSON: ") + e.what();
        return std::nullopt;
    }
    if (!doc.contains("steps") || !doc["steps"].is_array()) {
        error = "Script needs a \"steps\" array";
        return std::nullopt;
    }
    ScriptRunner r;
    r.steps_ = doc["steps"].get<std::vector<nlohmann::json>>();
    r.baseDir_ = std::filesystem::absolute(file).parent_path();
    return r;
}

void ScriptRunner::fail(const std::string& message) {
    std::fprintf(stderr, "script step %zu: %s\n", next_ + 1, message.c_str());
    failed_ = true;
    next_ = steps_.size();
}

void ScriptRunner::beforeFrame(const Hooks& hooks) {
    if (finished()) return;
    // Once a script has moved the mouse, it owns the mouse: hold its position
    // every frame, or the backend puts the real cursor back between steps.
    if (mouseOwned_) ImGui::GetIO().AddMousePosEvent(mouseX_, mouseY_);
    if (waitFrames_ > 0) {
        --waitFrames_;
        return;
    }
    const auto& step = steps_[next_];
    ImGuiIO& io = ImGui::GetIO();

    if (step.contains("cmd")) {
        auto args = step.value("args", nlohmann::json::object());
        // A relative "path" is relative to the script, like screenshots.
        if (args.contains("path") && args["path"].is_string()) {
            std::filesystem::path p = args["path"].get<std::string>();
            if (p.is_relative()) args["path"] = (baseDir_ / p).string();
        }
        // So is a system setting that names a file ("lens.texture_path").
        const std::string setting = args.value("setting", std::string());
        if (setting.size() > 5 && setting.ends_with("_path") && args.contains("value") &&
            args["value"].is_string() && !args["value"].get<std::string>().empty()) {
            std::filesystem::path p = args["value"].get<std::string>();
            if (p.is_relative()) args["value"] = (baseDir_ / p).string();
        }
        if (!hooks.runCommand(step["cmd"].get<std::string>(), args))
            return fail("command failed or unknown: " + step["cmd"].get<std::string>());
        ++next_;
        waitFrames_ = 1;
    } else if (step.contains("wait")) {
        const auto& w = step["wait"];
        if (w.is_number_integer()) {
            waitFrames_ = w.get<int>();
            ++next_;
        } else if (w == "settled") {
            if (hooks.settled()) ++next_;  // else try again next frame
        } else {
            return fail("unknown wait");
        }
    } else if (step.contains("mouse")) {
        const auto& m = step["mouse"];
        const std::string action = m.value("action", std::string("move"));
        const float wasX = mouseX_, wasY = mouseY_;
        if (m.contains("pos")) {
            float rect[4];
            std::string panel = m.value("panel", std::string());
            if (m.contains("region")) panel += "/" + m["region"].get<std::string>();
            if (!hooks.panelRect(panel, rect)) return fail("not visible: " + panel);
            mouseX_ = rect[0] + m["pos"][0].get<float>() * rect[2];
            mouseY_ = rect[1] + m["pos"][1].get<float>() * rect[3];
        }
        if (m.contains("offset")) {
            mouseX_ += m["offset"][0].get<float>();
            mouseY_ += m["offset"][1].get<float>();
        }
        io.AddMousePosEvent(mouseX_, mouseY_);
        mouseOwned_ = true;
        // A press somewhere new waits a frame for the mouse to arrive, as a
        // hand would; pressing on the jump makes widgets that track the
        // mouse (ImPlot's pan) read the jump as a drag.
        const bool press = action == "down" || action == "click" || action == "doubleclick";
        if (press && !pressPending_ && (mouseX_ != wasX || mouseY_ != wasY)) {
            pressPending_ = true;
            waitFrames_ = 1;
            return;
        }
        pressPending_ = false;
        if (action == "down") io.AddMouseButtonEvent(0, true);
        if (action == "up") io.AddMouseButtonEvent(0, false);
        if (action == "click" || action == "doubleclick") {
            io.AddMouseButtonEvent(0, true);
            io.AddMouseButtonEvent(0, false);
        }
        if (action == "doubleclick") {
            io.AddMouseButtonEvent(0, true);
            io.AddMouseButtonEvent(0, false);
        }
        ++next_;
        waitFrames_ = m.value("frames", 1);
    } else if (step.contains("key")) {
        // "Ctrl+Z" style chords.
        std::stringstream ss(step["key"].get<std::string>());
        std::string part;
        std::vector<ImGuiKey> mods;
        ImGuiKey key = ImGuiKey_None;
        while (std::getline(ss, part, '+')) {
            if (part == "Ctrl")
                // On a Mac, ImGui reads the physical Cmd key as Ctrl.
                mods.push_back(io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl);
            else if (part == "Shift")
                mods.push_back(ImGuiMod_Shift);
            else if (part == "Alt")
                mods.push_back(ImGuiMod_Alt);
            else
                key = keyFromName(part);
        }
        if (key == ImGuiKey_None) return fail("unknown key");
        for (auto m : mods) io.AddKeyEvent(m, true);
        io.AddKeyEvent(key, true);
        io.AddKeyEvent(key, false);
        for (auto m : mods) io.AddKeyEvent(m, false);
        ++next_;
        waitFrames_ = 1;
    } else if (step.contains("type")) {
        io.AddInputCharactersUTF8(step["type"].get<std::string>().c_str());
        ++next_;
        waitFrames_ = 2;
    } else if (step.contains("comment") && step.size() == 1) {
        ++next_;  // a note for whoever reads the script
    } else if (!step.contains("screenshot") && !step.contains("expect")) {
        return fail("unknown step " + step.dump());
    }
}

void ScriptRunner::afterFrame(const Hooks& hooks) {
    if (finished() || waitFrames_ > 0) return;
    const auto& step = steps_[next_];
    if (step.contains("screenshot")) {
        std::filesystem::path p = step["screenshot"].get<std::string>();
        if (p.is_relative()) p = baseDir_ / p;
        if (!hooks.screenshot(p)) return fail("could not write " + p.string());
        std::printf("screenshot: %s\n", p.string().c_str());
        ++next_;
    } else if (step.contains("expect")) {
        for (const auto& [name, want] : step["expect"].items()) {
            const auto got = hooks.query(name);
            if (!got) return fail("unknown expect value " + name);
            // A number, or {"near": x, "within": tolerance} for a measured one.
            const bool near = want.is_object();
            const double target = near ? want.value("near", 0.0) : want.get<double>();
            const double tol = near ? want.value("within", 1e-9) : 1e-9;
            if (std::abs(*got - target) > tol) {
                std::ostringstream m;
                m << "expected " << name << " = " << target;
                if (near) m << " within " << tol;
                m << ", got " << *got;
                return fail(m.str());
            }
        }
        ++next_;
    }
}

}  // namespace gl
