#include "gl/ui/file_dialog.h"

#include <nfd.h>

namespace gl::ui {

namespace {

std::string toUtf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::filesystem::path fromUtf8(const char* s) {
    const std::string str(s);
    return std::filesystem::path(std::u8string(str.begin(), str.end()));
}

// NFD needs COM set up on the calling thread; set it up for each dialog.
struct NfdScope {
    bool ok = NFD_Init() == NFD_OKAY;
    ~NfdScope() {
        if (ok) NFD_Quit();
    }
};

}  // namespace

std::optional<std::filesystem::path> openFileDialog(const char* filterName, const char* extensions,
                                                    const std::filesystem::path& startDir) {
    NfdScope nfd;
    if (!nfd.ok) return std::nullopt;
    nfdu8filteritem_t filter{filterName, extensions};
    const std::string dir = toUtf8(startDir);
    nfdu8char_t* out = nullptr;
    const nfdresult_t r = NFD_OpenDialogU8(&out, &filter, 1, dir.empty() ? nullptr : dir.c_str());
    if (r != NFD_OKAY || !out) return std::nullopt;
    auto path = fromUtf8(out);
    NFD_FreePathU8(out);
    return path;
}

std::optional<std::filesystem::path> saveFileDialog(const char* filterName, const char* extensions,
                                                    const std::filesystem::path& startDir,
                                                    const std::string& defaultName) {
    NfdScope nfd;
    if (!nfd.ok) return std::nullopt;
    nfdu8filteritem_t filter{filterName, extensions};
    const std::string dir = toUtf8(startDir);
    nfdu8char_t* out = nullptr;
    const nfdresult_t r = NFD_SaveDialogU8(&out, &filter, 1, dir.empty() ? nullptr : dir.c_str(),
                                           defaultName.empty() ? nullptr : defaultName.c_str());
    if (r != NFD_OKAY || !out) return std::nullopt;
    auto path = fromUtf8(out);
    NFD_FreePathU8(out);
    // Like most programs, add the extension when the user left it off.
    if (!path.has_extension()) path.replace_extension(std::string(".") + extensions);
    return path;
}

}  // namespace gl::ui
