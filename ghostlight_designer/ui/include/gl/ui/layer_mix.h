#pragma once

#include "gl/ui/ocio_display.h"

#include <array>

namespace gl::ui {

// Adds the flare layers that are shown (ghosts, starburst, veil, gate) into
// one set of planes for OcioDisplay, on the GPU. A layer can be shifted, so a
// settled starburst follows the light during a drag without a new render,
// and weighted by its gain, so changing a gain never re-renders.
// UI thread only.
class LayerMix {
public:
    static constexpr int kLayers = 4;

    struct Input {
        const PlaneTextures* planes = nullptr;  // null or empty = not shown
        float shiftX = 0.0f;                    // fraction of the frame, +x right, +y down
        float shiftY = 0.0f;
        float gain = 1.0f;  // the flare type's gain (System Properties); display only
    };

    LayerMix() = default;
    ~LayerMix();
    LayerMix(const LayerMix&) = delete;
    LayerMix& operator=(const LayerMix&) = delete;

    // Mixes into planes of `width` x `height` and returns them. Restores the
    // GL state it changes. Empty planes when nothing is shown.
    const PlaneTextures& mix(int width, int height, const std::array<Input, kLayers>& inputs);
    const std::string& error() const { return error_; }

private:
    bool build();

    PlaneTextures out_;
    unsigned program_ = 0;
    unsigned vao_ = 0;
    unsigned fbo_ = 0;
    std::string error_;
};

}  // namespace gl::ui
