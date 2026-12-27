#pragma once

#include "gl/design/lens_snapshot.h"

#include <any>
#include <functional>
#include <utility>

namespace gl {

// Work a panel hands to a worker thread. It must own copies of everything it
// reads: never `this`, a pointer or a reference to panel state.
using Job = std::function<std::any()>;

// What the app gives a panel while it draws.
class PanelContext {
public:
    // Ask for the panel's job to run again, e.g. after a setting changed.
    void recompute() { recomputeRequested_ = true; }

    // The last finished result, or null if none yet or of another type.
    template <class T>
    const T* resultAs() const {
        return std::any_cast<T>(&result_);
    }

    // App side.
    bool takeRecomputeRequest() { return std::exchange(recomputeRequested_, false); }
    void setResult(std::any result) { result_ = std::move(result); }

private:
    std::any result_;
    bool recomputeRequested_ = false;
};

// One dockable panel. Each lives in its own folder under panels/.
struct Panel {
    virtual ~Panel() = default;

    // Window title, also the panel's identity in saved layouts.
    virtual const char* title() const = 0;

    // UI thread, when the lens or a setting changes. Copy what the job needs.
    // The returned function runs on a worker thread. Empty = nothing to compute.
    virtual Job job(LensPtr lens) const {
        (void)lens;
        return {};
    }

    // UI thread, every frame. Draw only; never calculate here.
    virtual void draw(PanelContext& cx) = 0;
};

}  // namespace gl
