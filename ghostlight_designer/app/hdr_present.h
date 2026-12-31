#pragma once

#include <memory>

struct GLFWwindow;

namespace gl {

// Shows the window's picture brighter than SDR white on displays that can
// (EDR on a Mac). OpenGL windows can't do that themselves, so the frame is
// drawn into a float buffer that a Metal layer over the window puts on screen.
// Values are sRGB-encoded and carry on past 1.0, which is SDR white, so
// ordinary UI colours look as they do without it. UI thread only.
//
// On other platforms available() is always false.
class HdrPresent {
public:
    explicit HdrPresent(GLFWwindow* window);
    ~HdrPresent();
    HdrPresent(const HdrPresent&) = delete;
    HdrPresent& operator=(const HdrPresent&) = delete;

    // The screen the window is on can go brighter than SDR white.
    bool available() const;
    // How many times brighter than SDR white it can go right now. Changes with
    // the brightness setting, heat and what else is on screen.
    float headroom() const;

    // Binds the float buffer to draw a frame into. False if it can't be made.
    bool begin(int width, int height);
    // Puts the drawn frame on screen, instead of glfwSwapBuffers.
    void present();
    // Takes the layer away again, so the OpenGL window shows.
    void hide();

    // The buffer begin() bound, for reading the frame back. 0 before that.
    unsigned framebuffer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gl
