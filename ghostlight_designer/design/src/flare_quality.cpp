#include "gl/design/flare_quality.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gl::design {

namespace {

// numpy's default percentile: linear interpolation between closest ranks.
float percentile(std::vector<float>& v, double q) {
    if (v.empty()) return 0.0f;
    const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const float a = v[lo];
    float b = a;
    if (hi != lo) b = *std::min_element(v.begin() + lo + 1, v.end());
    return static_cast<float>(a + (b - a) * (pos - static_cast<double>(lo)));
}

// Linear gain that maps the frame to display range (old Designer's meter).
double exposureScale(const float* r, const float* g, const float* b, std::size_t n) {
    std::vector<float> all;
    all.reserve(n * 3);
    float peak = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        all.push_back(r[i]);
        all.push_back(g[i]);
        all.push_back(b[i]);
        peak = std::max({peak, r[i], g[i], b[i]});
    }
    if (peak < 1e-8f) return 0.0;
    const float p99 = percentile(all, 99.0);
    if (p99 >= peak * 1e-3f) return p99 >= 1e-8f ? 0.9 / p99 : 0.0;

    // Mostly dark frame: meter the pixels carrying real signal instead.
    std::vector<float> signal;
    for (std::size_t i = 0; i < n; ++i) {
        const float m = std::max({r[i], g[i], b[i]});
        if (m > peak * 1e-4f) signal.push_back(m);
    }
    const float ref = signal.empty() ? peak : percentile(signal, 90.0);
    return ref >= 1e-8f ? 0.9 / ref : 0.0;
}

}  // namespace

int nextPreviewLevel(int level, double renderMs, double budgetMs) {
    const int lowest = static_cast<int>(kPreviewLadder.size()) - 1;
    if (renderMs > budgetMs * 1.1) return std::min(level + 1, lowest);
    if (renderMs < budgetMs * 0.5) return std::max(level - 1, 0);
    return level;
}

int settledRayGrid(int width) {
    const int grid = static_cast<int>(std::lround(0.75 * width));
    return std::clamp(grid, kSettled.rayGrid, kSettledMaxRayGrid);
}

int frameHeight(int width, float sensorHalfW, float sensorHalfH) {
    const double aspect = (sensorHalfW > 0.0f && sensorHalfH > 0.0f)
                              ? static_cast<double>(sensorHalfH) / sensorHalfW
                              : 2.0 / 3.0;
    return std::max(8, static_cast<int>(std::lround(width * aspect)));
}

float meterAutoStops(const float* r, const float* g, const float* b, std::size_t n) {
    const double scale = exposureScale(r, g, b, n);
    if (scale <= 0.0) return 0.0f;
    const double stops = std::round(std::log2(scale) * 2.0) / 2.0;
    return static_cast<float>(std::clamp(stops, -20.0, 90.0));
}

}  // namespace gl::design
