#include "app_window.h"

#include <cstdio>
#include <ctime>
#include <string>
#include <string_view>

namespace {

void printUsage() {
    std::printf(
        "Usage: ghostlight_designer [options]\n"
        "  --screenshot <file.png>  Save the window once it settles, then quit\n"
        "  --script <file.json>     Run commands and fake input, then quit\n"
        "  --bench [file.json]      Time drags on Helios 44 and Venus 50 mm (or --lens), then "
        "quit\n"
        "  --trace-shutdown         Print how long each step of closing takes\n"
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
        if (arg == "--lens" && i + 1 < argc) {
            options.lens = argv[++i];
            continue;
        }
        if (arg == "--bench") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                options.bench = argv[++i];
            } else {
                char stamp[32];
                const std::time_t t = std::time(nullptr);
                std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M", std::localtime(&t));
                options.bench = std::filesystem::path(GL_DESIGNER_DIR) / "tests" / "bench" /
                                "results" / (std::string("bench-") + stamp + ".json");
            }
            continue;
        }
        if (arg == "--trace-shutdown") {
            options.traceShutdown = true;
            continue;
        }
        if (arg == "--script" && i + 1 < argc) {
            options.script = argv[++i];
            continue;
        }
        if (arg == "--screenshot" && i + 1 < argc) {
            options.screenshot = argv[++i];
            continue;
        }
        std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
        printUsage();
        return 2;
    }
    int code = 0;
    {
        gl::AppWindow app(std::move(options));
        code = app.run();
    }
    // What follows is the C++ runtime and the CUDA driver tearing down.
    gl::traceShutdownStep("main returns");
    return code;
}
