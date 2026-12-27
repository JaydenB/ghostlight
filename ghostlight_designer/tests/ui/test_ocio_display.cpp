// The OCIO view on the GPU must match OCIO's CPU processor within 1/255
// (SPEC section 8). Needs an OpenGL 4.1 driver; skipped without one.
#include <doctest/doctest.h>

#include "gl/ui/gl.h"
#include "gl/ui/ocio_display.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

struct HiddenContext {
    GLFWwindow* window = nullptr;
    HiddenContext() {
        if (!glfwInit()) return;
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        window = glfwCreateWindow(64, 64, "test", nullptr, nullptr);
        if (!window) return;
        glfwMakeContextCurrent(window);
        if (!gl::ui::loadGl()) {
            glfwDestroyWindow(window);
            window = nullptr;
        }
    }
    ~HiddenContext() {
        if (window) glfwDestroyWindow(window);
        glfwTerminate();
    }
};

int toByte(float v) {
    return static_cast<int>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

}  // namespace

TEST_CASE("OCIO view on the GPU matches the CPU processor within 1/255") {
    HiddenContext ctx;
    if (!ctx.window) {
        MESSAGE("SKIPPED: no OpenGL 4.1 context on this machine");
        return;
    }
    gl::ui::OcioDisplay display;
    REQUIRE_MESSAGE(display.init(), display.error());
    MESSAGE("View: " << display.description());

    // A test image across hue, saturation and a wide range of exposure,
    // including values far above 1 like a flare's core.
    const int w = 96;
    const int h = 32;
    std::vector<float> r(w * h), g(w * h), b(w * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float level = std::exp2(-10.0f + 16.0f * x / (w - 1));  // 2^-10 .. 2^6
            const float hue = 6.2831853f * y / h;
            const int i = y * w + x;
            r[i] = level * (0.6f + 0.4f * std::cos(hue));
            g[i] = level * (0.6f + 0.4f * std::cos(hue - 2.094f));
            b[i] = level * (0.6f + 0.4f * std::cos(hue + 2.094f));
        }
    }
    gl::ui::PlaneTextures planes;
    planes.upload(w, h, r.data(), g.data(), b.data());

    for (const float gain : {0.0f, 2.5f}) {
        CAPTURE(gain);
        const unsigned tex = display.render(planes, gain);
        REQUIRE(tex != 0);
        std::vector<unsigned char> px(w * h * 4);
        glBindTexture(GL_TEXTURE_2D, tex);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());

        int worst = 0;
        for (int i = 0; i < w * h; ++i) {
            const auto ref = display.cpuReference(r[i], g[i], b[i], gain);
            for (int c = 0; c < 3; ++c)
                worst = std::max(worst, std::abs(px[i * 4 + c] - toByte(ref[c])));
        }
        MESSAGE("largest difference: " << worst << "/255");
        CHECK(worst <= 1);
    }
    CHECK(glGetError() == GL_NO_ERROR);
}

TEST_CASE("Mid grey 0.18 shows as the known ACES 2.0 value") {
    // The old Designer's check: ACEScg 0.18 through the default view is 89/255
    // with OCIO 2.5 and studio-config-v4 (ACES 2.0). Only meaningful when $OCIO
    // is unset.
    HiddenContext ctx;
    if (!ctx.window) {
        MESSAGE("SKIPPED: no OpenGL 4.1 context on this machine");
        return;
    }
    gl::ui::OcioDisplay display;
    REQUIRE(display.init());
    const auto v = display.cpuReference(0.18f, 0.18f, 0.18f, 0.0f);
    CHECK(toByte(v[1]) == 89);
}
