// The OCIO view on the GPU must match OCIO's CPU processor within 1/255
// (SPEC section 8). Needs an OpenGL 4.1 driver; skipped without one.
#include <doctest/doctest.h>

#include "gl/ui/gl.h"
#include "gl/ui/ocio_display.h"

#include <OpenColorIO/OpenColorIO.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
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

TEST_CASE("The HDR peak follows the display's headroom, rounded down") {
    CHECK(gl::ui::hdrPeakNits(1.0f) == 100.0f);
    CHECK(gl::ui::hdrPeakNits(0.0f) == 100.0f);
    CHECK(gl::ui::hdrPeakNits(2.959f) == 290.0f);
    CHECK(gl::ui::hdrPeakNits(8.56f) == 850.0f);
    CHECK(gl::ui::hdrPeakNits(16.0f) == 1600.0f);
}

TEST_CASE("The HDR view matches OCIO's own ACES 2.0 views and the GPU matches the CPU") {
    HiddenContext ctx;
    if (!ctx.window) {
        MESSAGE("SKIPPED: no OpenGL 4.1 context on this machine");
        return;
    }
    namespace OCIO = OCIO_NAMESPACE;
    // OCIO's fixed-peak view, decoded back to linear P3 (1.0 = 100 nits).
    const auto config = OCIO::Config::CreateFromFile("ocio://studio-config-latest");
    const auto builtinView = [&](const std::string& peak) {
        auto group = OCIO::GroupTransform::Create();
        auto view = OCIO::BuiltinTransform::Create();
        auto toAp0 = OCIO::BuiltinTransform::Create();
        toAp0->setStyle("ACEScg_to_ACES2065-1");
        view->setStyle(
            ("ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - HDR-" + peak + "nit-P3-D65_2.0").c_str());
        group->appendTransform(toAp0);
        group->appendTransform(view);
        return config->getProcessor(group)->getDefaultCPUProcessor();
    };
    const auto linear = [](float v) {
        const double a = std::abs(v);
        const double l = a <= 0.04045 ? a / 12.92 : std::pow((a + 0.055) / 1.055, 2.4);
        return v < 0 ? -l : l;
    };

    const int w = 96;
    const int h = 32;
    std::vector<float> r(w * h), g(w * h), b(w * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float level = std::exp2(-10.0f + 18.0f * x / (w - 1));  // 2^-10 .. 2^8
            const float hue = 6.2831853f * y / h;
            const int i = y * w + x;
            r[i] = level * (0.6f + 0.4f * std::cos(hue));
            g[i] = level * (0.6f + 0.4f * std::cos(hue - 2.094f));
            b[i] = level * (0.6f + 0.4f * std::cos(hue + 2.094f));
        }
    }
    gl::ui::PlaneTextures planes;
    planes.upload(w, h, r.data(), g.data(), b.data());
    gl::ui::OcioDisplay display;
    REQUIRE(display.init());

    for (const int peak : {500, 1000, 2000}) {
        CAPTURE(peak);
        REQUIRE_MESSAGE(display.setHdrPeak(static_cast<float>(peak)), display.error());
        const auto view = builtinView(std::to_string(peak));
        const unsigned tex = display.render(planes, 0.0f);
        std::vector<float> px(w * h * 4);
        glBindTexture(GL_TEXTURE_2D, tex);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, px.data());
        double worstView = 0.0;
        double worstGpu = 0.0;
        double brightest = 0.0;
        for (int i = 0; i < w * h; ++i) {
            const auto ours = display.cpuReference(r[i], g[i], b[i], 0.0f);
            float xyz[3] = {r[i], g[i], b[i]};
            view->applyRGB(xyz);
            const double R = linear(ours[0]), G = linear(ours[1]), B = linear(ours[2]);
            const double mine[3] = {0.4123908 * R + 0.3575843 * G + 0.1804808 * B,
                                    0.2126390 * R + 0.7151687 * G + 0.0721923 * B,
                                    0.0193308 * R + 0.1191948 * G + 0.9505322 * B};
            for (int c = 0; c < 3; ++c) {
                worstView = std::max(worstView, std::abs(mine[c] - xyz[c]));
                worstGpu = std::max(worstGpu,
                                    std::abs(static_cast<double>(px[i * 4 + c]) - ours[c]));
            }
            brightest = std::max(brightest, mine[1]);
        }
        MESSAGE("vs OCIO's view " << worstView << ", GPU vs CPU " << worstGpu << ", brightest "
                                  << brightest * 100.0 << " nits");
        CHECK(worstView < 0.001 * peak / 100.0);
        CHECK(worstGpu < 0.01);
        CHECK(brightest > 1.5);
        CHECK(brightest <= peak / 100.0 + 0.001);
    }
    REQUIRE(display.setHdrPeak(0.0f));
    CHECK(toByte(display.cpuReference(0.18f, 0.18f, 0.18f, 0.0f)[1]) == 89);
    CHECK(glGetError() == GL_NO_ERROR);
}
