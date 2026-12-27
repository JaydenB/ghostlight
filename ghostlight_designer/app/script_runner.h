#pragma once

#include "nlohmann/json.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace gl {

// Runs a --script file: one step at a time, between frames.
//
//   {"steps": [
//     {"cmd": "lens.open", "args": {"path": "..."}},
//     {"wait": "settled"},            or {"wait": 10} for frames
//     {"mouse": {"panel": "Source Flare", "pos": [0.5, 0.4], "action": "down"}},
//     {"mouse": {"panel": "Source Flare", "pos": [0.6, 0.4], "action": "move"}},
//     {"mouse": {"panel": "Source Flare", "action": "up"}},
//     {"mouse": {"panel": "Source Flare", "region": "light", "pos": [0.5, 0.5], "action": "down"}},
//     {"mouse": {"offset": [40, -10], "action": "move"}},   pixels from the last position
//     {"key": "Ctrl+Z"},
//     {"type": "25/2"},                     text into the focused field
//     {"screenshot": "out.png"},
//     {"expect": {"undo_steps": 1}},
//     {"comment": "a note; does nothing"}
//   ]}
//
// A relative "path" in a command's args is relative to the script file.
//
// Mouse positions are fractions of the panel's content area, or of a region
// the panel marked that frame.
class ScriptRunner {
public:
    struct Hooks {
        std::function<bool(const std::string& id, const nlohmann::json& args)> runCommand;
        std::function<bool()> settled;
        // Panel content rect in screen pixels: x, y, w, h. False if not found.
        std::function<bool(const std::string& panel, float rect[4])> panelRect;
        std::function<bool(const std::filesystem::path&)> screenshot;
        // Named values a script may check, e.g. "undo_steps".
        std::function<std::optional<double>(const std::string& name)> query;
    };

    static std::optional<ScriptRunner> load(const std::filesystem::path& file, std::string& error);

    // Before ImGui::NewFrame: feeds this step's input events.
    void beforeFrame(const Hooks& hooks);
    // After the frame is drawn, before the swap: screenshots and checks.
    void afterFrame(const Hooks& hooks);

    bool finished() const { return next_ >= steps_.size(); }
    bool failed() const { return failed_; }
    double timeoutSeconds = 120.0;

private:
    void fail(const std::string& message);

    std::vector<nlohmann::json> steps_;
    std::filesystem::path baseDir_;  // relative screenshot paths resolve here
    std::size_t next_ = 0;
    int waitFrames_ = 0;
    bool pressPending_ = false;  // the mouse moved this frame; press on the next
    bool failed_ = false;
    float mouseX_ = 0.0f;
    float mouseY_ = 0.0f;
    bool mouseOwned_ = false;  // a step has placed the mouse
};

}  // namespace gl
