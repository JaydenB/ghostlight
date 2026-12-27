#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace gl::ui {

// The system's own file dialogs (Native File Dialog Extended). They block the
// UI thread until closed, like any native dialog. Empty when cancelled.
std::optional<std::filesystem::path> openFileDialog(const char* filterName, const char* extensions,
                                                    const std::filesystem::path& startDir = {});
std::optional<std::filesystem::path> saveFileDialog(const char* filterName, const char* extensions,
                                                    const std::filesystem::path& startDir = {},
                                                    const std::string& defaultName = {});

}  // namespace gl::ui
