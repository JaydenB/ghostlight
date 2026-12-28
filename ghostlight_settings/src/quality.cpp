#include "ghostlight/settings/quality.h"

#include <algorithm>
#include <cmath>

namespace ghostlight::settings {

int settledRayGrid(int width) {
    const int grid = static_cast<int>(std::lround(0.75 * width));
    return std::clamp(grid, kSettled.rayGrid, kSettledMaxRayGrid);
}

FlareQuality settledQuality(const QualitySettings& q, int viewerWidth) {
    const int width = std::clamp(viewerWidth, 64, kSettledMaxWidth);
    const int grid = settledRayGrid(width);
    switch (q.preset) {
        case QualityPreset::Draft:
            return {width, std::max(64, grid / 2), 4};
        case QualityPreset::High:
            return {width, std::min(2048, grid * 4 / 3), 16};
        case QualityPreset::Custom:
            return {q.width > 0 ? q.width : width, q.rayGrid, q.spectralSamples};
        case QualityPreset::Mid:
            break;
    }
    return {width, grid, kSettled.spectralSamples};
}

}  // namespace ghostlight::settings
