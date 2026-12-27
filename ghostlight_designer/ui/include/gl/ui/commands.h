#pragma once

#include "nlohmann/json.hpp"

#include <functional>
#include <string>
#include <vector>

namespace gl {

// Every user action goes through here, so menus, shortcuts and --script all
// reach the same code.
struct Command {
    std::string id;        // e.g. "edit.undo"
    std::string label;     // menu text
    std::string shortcut;  // e.g. "Ctrl+Z"; empty = none
    std::function<void(const nlohmann::json& args)> run;
    std::function<bool()> enabled;  // empty = always
};

class CommandRegistry {
public:
    void add(Command command);
    const Command* find(const std::string& id) const;
    // Runs the command if it exists and is enabled. False otherwise.
    bool run(const std::string& id, const nlohmann::json& args = nlohmann::json::object()) const;
    const std::vector<Command>& all() const { return commands_; }

    // Runs commands whose shortcut was pressed this frame. UI thread.
    void handleShortcuts() const;
    // A menu item for the command; runs it when clicked.
    void menuItem(const std::string& id) const;

private:
    std::vector<Command> commands_;
};

}  // namespace gl
