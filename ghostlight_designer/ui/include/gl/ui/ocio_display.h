#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace gl::ui {

// Three single-channel float textures holding one RGB image as planes, the
// layout the core renders into. Uploaded with no CPU repacking.
class PlaneTextures {
public:
    PlaneTextures() = default;
    ~PlaneTextures();
    PlaneTextures(const PlaneTextures&) = delete;
    PlaneTextures& operator=(const PlaneTextures&) = delete;

    void upload(int width, int height, const float* r, const float* g, const float* b);
    // Sizes the textures with no data, e.g. to render into.
    void allocate(int width, int height) { upload(width, height, nullptr, nullptr, nullptr); }
    // Drops the image; empty() is true again.
    void clear();
    unsigned texture(int channel) const { return tex_[channel]; }
    int width() const { return width_; }
    int height() const { return height_; }
    bool empty() const { return width_ == 0; }

private:
    std::array<unsigned, 3> tex_{0, 0, 0};
    int width_ = 0;
    int height_ = 0;
};

// Scene-linear ACEScg planes -> gain -> OCIO display view -> RGBA8 texture.
// Uses $OCIO if set, else OCIO's built-in ACES studio config. UI thread only.
class OcioDisplay {
public:
    OcioDisplay();
    ~OcioDisplay();
    OcioDisplay(const OcioDisplay&) = delete;
    OcioDisplay& operator=(const OcioDisplay&) = delete;

    // Builds the processor and shader. False with `error()` set on failure.
    bool init();
    bool ready() const;
    const std::string& error() const;
    // "config / display / view", for the status line.
    const std::string& description() const;

    // Draws the planes through the view into the output texture and returns
    // its GL name. Restores the framebuffer, viewport and program it changes.
    unsigned render(const PlaneTextures& planes, float gainStops);
    unsigned output() const;

    // The same transform on the CPU, for tests: linear rgb in, display rgb out.
    std::array<float, 3> cpuReference(float r, float g, float b, float gainStops) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gl::ui
