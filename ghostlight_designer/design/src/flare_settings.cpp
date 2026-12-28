#include "gl/design/flare_settings.h"

#include "optical_system.h"

#include <algorithm>
#include <optional>

namespace gl::design {

namespace {

std::optional<std::pair<int, int>> pairIndices(const GhostId& g, const OpticalSystem& sys) {
    const auto& ids = sys.surface_ids;
    const auto a = std::find(ids.begin(), ids.end(), g.surfA);
    const auto b = std::find(ids.begin(), ids.end(), g.surfB);
    if (g.empty() || a == ids.end() || b == ids.end() || a == b) return std::nullopt;
    const int ia = static_cast<int>(a - ids.begin()), ib = static_cast<int>(b - ids.begin());
    return std::pair{std::min(ia, ib), std::max(ia, ib)};
}

std::vector<std::pair<int, int>> indicesOf(const std::vector<GhostId>& ghosts,
                                           const OpticalSystem& sys) {
    std::vector<std::pair<int, int>> out;
    for (const auto& g : ghosts)
        if (auto p = pairIndices(g, sys); p && std::find(out.begin(), out.end(), *p) == out.end())
            out.push_back(*p);
    return out;
}

}  // namespace

GhostFilter ghostFilterFor(const std::vector<GhostId>& solo, const std::vector<GhostId>& off,
                           const OpticalSystem& system) {
    GhostFilter f;
    const auto offPairs = indicesOf(off, system);
    auto soloPairs = indicesOf(solo, system);
    if (!soloPairs.empty()) {
        std::erase_if(soloPairs, [&](const auto& p) {
            return std::find(offPairs.begin(), offPairs.end(), p) != offPairs.end();
        });
        f.mode = GhostFilter::Mode::INCLUDE;  // may be empty: every solo ghost is also off
        f.pairs = std::move(soloPairs);
    } else if (!offPairs.empty()) {
        f.mode = GhostFilter::Mode::EXCLUDE;
        f.pairs = offPairs;
    }
    return f;
}

}  // namespace gl::design
