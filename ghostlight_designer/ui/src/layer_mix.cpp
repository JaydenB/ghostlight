#include "gl/ui/layer_mix.h"

#include "gl/ui/gl.h"

#include <string>

namespace gl::ui {

namespace {

const char* kVertex = R"(#version 410 core
out vec2 vUv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    vUv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
)";

// Row 0 of every plane is the top of the picture, and so is row 0 of the
// output, so frame fractions map straight onto texture coordinates.
const char* kFragment = R"(#version 410 core
in vec2 vUv;
layout(location = 0) out float outR;
layout(location = 1) out float outG;
layout(location = 2) out float outB;
uniform sampler2D uPlane[12];
uniform float uOn[4];
uniform vec2 uShift[4];
uniform float uGain[4];
void main() {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        if (uOn[i] == 0.0) continue;
        vec2 uv = vUv - uShift[i];
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        sum += uGain[i] * vec3(texture(uPlane[i * 3 + 0], uv).r, texture(uPlane[i * 3 + 1], uv).r,
                               texture(uPlane[i * 3 + 2], uv).r);
    }
    outR = sum.r;
    outG = sum.g;
    outB = sum.b;
}
)";

GLuint compileShader(GLenum type, const char* src, std::string& error) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        error = std::string("Layer mix shader: ") + log;
        glDeleteShader(s);
        return 0;
    }
    return s;
}

}  // namespace

LayerMix::~LayerMix() {
    if (fbo_) glDeleteFramebuffers(1, &fbo_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
    if (program_) glDeleteProgram(program_);
}

bool LayerMix::build() {
    if (program_) return true;
    if (!error_.empty()) return false;
    GLuint vs = compileShader(GL_VERTEX_SHADER, kVertex, error_);
    if (!vs) return false;
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, kFragment, error_);
    if (!fs) {
        glDeleteShader(vs);
        return false;
    }
    program_ = glCreateProgram();
    glAttachShader(program_, vs);
    glAttachShader(program_, fs);
    glLinkProgram(program_);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(program_, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(program_, sizeof(log), nullptr, log);
        error_ = std::string("Layer mix link: ") + log;
        glDeleteProgram(program_);
        program_ = 0;
        return false;
    }
    glGenVertexArrays(1, &vao_);
    glGenFramebuffers(1, &fbo_);
    return true;
}

const PlaneTextures& LayerMix::mix(int width, int height, const std::array<Input, kLayers>& in) {
    bool any = false;
    for (const auto& i : in) any = any || (i.planes && !i.planes->empty());
    if (!any || width <= 0 || height <= 0 || !build()) {
        out_.clear();
        return out_;
    }
    if (out_.width() != width || out_.height() != height) out_.allocate(width, height);

    GLint prevFbo = 0, prevProgram = 0, prevVao = 0, prevActive = 0;
    GLint prevViewport[4] = {};
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prevFbo);
    glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
    glGetIntegerv(GL_VIEWPORT, prevViewport);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActive);
    const GLboolean blend = glIsEnabled(GL_BLEND);
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    for (int c = 0; c < 3; ++c)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + c, GL_TEXTURE_2D,
                               out_.texture(c), 0);
    const GLenum bufs[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2};
    glDrawBuffers(3, bufs);
    glViewport(0, 0, width, height);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glUseProgram(program_);

    // A layer that isn't shown still needs a valid texture bound; use the
    // first shown one and switch it off.
    const PlaneTextures* fallback = nullptr;
    for (const auto& i : in)
        if (i.planes && !i.planes->empty() && !fallback) fallback = i.planes;
    for (int l = 0; l < kLayers; ++l) {
        const bool on = in[l].planes && !in[l].planes->empty();
        const PlaneTextures* p = on ? in[l].planes : fallback;
        for (int c = 0; c < 3; ++c) {
            const int unit = l * 3 + c;
            glActiveTexture(GL_TEXTURE0 + unit);
            glBindTexture(GL_TEXTURE_2D, p->texture(c));
            const std::string name = "uPlane[" + std::to_string(unit) + "]";
            glUniform1i(glGetUniformLocation(program_, name.c_str()), unit);
        }
        const std::string onName = "uOn[" + std::to_string(l) + "]";
        const std::string shiftName = "uShift[" + std::to_string(l) + "]";
        const std::string gainName = "uGain[" + std::to_string(l) + "]";
        glUniform1f(glGetUniformLocation(program_, gainName.c_str()), in[l].gain);
        glUniform1f(glGetUniformLocation(program_, onName.c_str()), on ? 1.0f : 0.0f);
        glUniform2f(glGetUniformLocation(program_, shiftName.c_str()), in[l].shiftX, in[l].shiftY);
    }
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    const GLenum one = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &one);
    glBindVertexArray(prevVao);
    glUseProgram(prevProgram);
    glBindFramebuffer(GL_FRAMEBUFFER, prevFbo);
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
    glActiveTexture(prevActive);
    if (blend) glEnable(GL_BLEND);
    if (scissor) glEnable(GL_SCISSOR_TEST);
    return out_;
}

}  // namespace gl::ui
