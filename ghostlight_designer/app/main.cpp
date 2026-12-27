#include "app_window.h"

#include <cstdio>
#include <string_view>

namespace {

void printUsage() {
    std::printf(
        "Usage: ghostlight_designer [options]\n"
        "  --screenshot <file.png>  Save the window after a few frames, then quit\n"
        "  --help                   Show this message\n");
}

}  // namespace

int main(int argc, char** argv) {
    gl::AppOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        }
        if (arg == "--screenshot" && i + 1 < argc) {
            options.screenshot = argv[++i];
            continue;
        }
        std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
        printUsage();
        return 2;
    }
    gl::AppWindow app(std::move(options));
    return app.run();
}
