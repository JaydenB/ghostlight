#include "gl/ui/commands.h"

#include <imgui.h>

#include <sstream>

namespace gl {

namespace {

// "Ctrl+Shift+Z" -> ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z. 0 if unknown.
ImGuiKeyChord parseChord(const std::string& text) {
    ImGuiKeyChord chord = 0;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, '+')) {
        if (part == "Ctrl") {
            chord |= ImGuiMod_Ctrl;
        } else if (part == "Shift") {
            chord |= ImGuiMod_Shift;
        } else if (part == "Alt") {
            chord |= ImGuiMod_Alt;
        } else if (part == "Delete") {
            chord |= ImGuiKey_Delete;
        } else if (part.size() == 1 && part[0] >= 'A' && part[0] <= 'Z') {
            chord |= ImGuiKey_A + (part[0] - 'A');
        } else if (part.size() == 1 && part[0] >= '0' && part[0] <= '9') {
            chord |= ImGuiKey_0 + (part[0] - '0');
        } else {
            return 0;
        }
    }
    return chord;
}

// The shortcut as a menu shows it. ImGui swaps Cmd and Ctrl on a Mac, so the
// key to press for "Ctrl" is Cmd there.
std::string shortcutLabel(std::string text) {
    if (ImGui::GetIO().ConfigMacOSXBehaviors)
        for (std::size_t at = 0; (at = text.find("Ctrl", at)) != std::string::npos; at += 3)
            text.replace(at, 4, "Cmd");
    return text;
}

}  // namespace

void CommandRegistry::add(Command command) {
    for (auto& c : commands_) {
        if (c.id == command.id) {
            c = std::move(command);
            return;
        }
    }
    commands_.push_back(std::move(command));
}

const Command* CommandRegistry::find(const std::string& id) const {
    for (const auto& c : commands_)
        if (c.id == id) return &c;
    return nullptr;
}

bool CommandRegistry::run(const std::string& id, const nlohmann::json& args) const {
    const Command* c = find(id);
    if (!c || !c->run) return false;
    if (c->enabled && !c->enabled()) return false;
    c->run(args);
    return true;
}

void CommandRegistry::handleShortcuts() const {
    // A command may list several shortcuts, separated by commas.
    for (const auto& c : commands_) {
        std::stringstream ss(c.shortcut);
        std::string one;
        while (std::getline(ss, one, ',')) {
            const ImGuiKeyChord chord = parseChord(one);
            // A plain key (no Ctrl or Alt) belongs to a text field being typed in.
            const bool plain = !(chord & (ImGuiMod_Ctrl | ImGuiMod_Alt));
            if (plain && ImGui::GetIO().WantTextInput) continue;
            bool pressed = chord && ImGui::Shortcut(chord, ImGuiInputFlags_RouteGlobal);
            // A Mac's delete key is Backspace to everyone else.
            if (!pressed && chord == ImGuiKey_Delete && ImGui::GetIO().ConfigMacOSXBehaviors)
                pressed = ImGui::Shortcut(ImGuiKey_Backspace, ImGuiInputFlags_RouteGlobal);
            if (pressed) {
                run(c.id);
                break;
            }
        }
    }
}

void CommandRegistry::menuItem(const std::string& id) const {
    const Command* c = find(id);
    if (!c) return;
    const bool enabled = !c->enabled || c->enabled();
    const std::string keys = shortcutLabel(c->shortcut);
    if (ImGui::MenuItem(c->label.c_str(), keys.empty() ? nullptr : keys.c_str(), false, enabled))
        run(id);
}

}  // namespace gl
