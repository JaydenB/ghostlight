#pragma once

#include "nlohmann/json.hpp"

#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <vector>

namespace gl {

class AppWindow;

// --bench: fixed scenarios on each lens, driven through the real app one
// frame at a time, written to JSON (SPEC section 11 and milestone 1).
//
//   open      lens opened -> first picture, -> settled
//   light     120 frames dragging the light round a circle
//   settle    release -> settled frame
//   ghost     60 frames dragging the brightest draggable ghost
//   split     kernel / download / upload time from the core's own stats
class BenchRunner {
public:
    BenchRunner(std::vector<std::filesystem::path> lenses, std::filesystem::path out);

    // Called by the app around each frame. `uiMs` is the previous frame's
    // time in our own code (everything but the buffer swap).
    void beforeFrame(AppWindow& app, double uiMs);
    bool finished() const { return finished_; }
    bool failed() const { return failed_; }

private:
    enum class Phase {
        Open,
        WaitFirst,
        WaitSettled,
        Light,
        SettleLight,
        PrepareGhost,
        Ghost,
        SettleGhost,
        SplitPreview,
        SplitSettled,
        NextLens,
        Done
    };

    void startLens(AppWindow& app);
    void finishLens(AppWindow& app);
    void fail(const std::string& why);
    double now() const;

    std::vector<std::filesystem::path> lenses_;
    std::filesystem::path out_;
    size_t lens_ = 0;
    Phase phase_ = Phase::Open;
    int frame_ = 0;
    double phaseStart_ = 0.0;
    std::vector<double> uiMs_;
    nlohmann::json result_;
    nlohmann::json current_;
    bool finished_ = false;
    bool failed_ = false;
    int ghostRank_ = 0;

    // Ghost drag setup, measured off the UI thread.
    struct GhostStart {
        bool ok = false;
        std::string label;
        std::string idA, idB;
        float cx = 0, cy = 0;      // ghost centre, mm
        float dirX = 0, dirY = 0;  // unit direction toward the light, mm
    };
    std::optional<std::future<GhostStart>> ghostSetup_;
    GhostStart ghost_;
};

}  // namespace gl
