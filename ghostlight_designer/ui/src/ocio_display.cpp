#include "gl/ui/ocio_display.h"

#include "gl/ui/gl.h"

#include <OpenColorIO/OpenColorIO.h>

#include <cmath>
#include <cstdlib>
#include <sstream>

namespace OCIO = OCIO_NAMESPACE;

namespace gl::ui {

// ---- PlaneTextures ----------------------------------------------------------

PlaneTextures::~PlaneTextures() {
    if (tex_[0]) glDeleteTextures(3, tex_.data());
}

void PlaneTextures::clear() {
    if (tex_[0]) glDeleteTextures(3, tex_.data());
    tex_ = {0, 0, 0};
    width_ = height_ = 0;
}

void PlaneTextures::upload(int width, int height, const float* r, const float* g, const float* b) {
    if (!tex_[0]) {
        glGenTextures(3, tex_.data());
        for (unsigned t : tex_) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
    }
    const float* planes[3] = {r, g, b};
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    for (int c = 0; c < 3; ++c) {
        glBindTexture(GL_TEXTURE_2D, tex_[c]);
        if (width != width_ || height != height_) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, width, height, 0, GL_RED, GL_FLOAT, planes[c]);
        } else if (planes[c]) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED, GL_FLOAT, planes[c]);
        }
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    width_ = width;
    height_ = height;
}

// ---- OcioDisplay ------------------------------------------------------------

namespace {

constexpr int kFirstLutUnit = 3;  // units 0..2 hold the image planes

const char* kVertexShader = R"(#version 410 core
out vec2 vUv;
void main() {
    // One triangle covering the target. Output texel row n comes from plane
    // row n, so the output keeps the core's order: row 0 = top of the picture.
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    vUv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
)";

GLuint compile(GLenum type, const std::string& source, std::string& error) {
    GLuint s = glCreateShader(type);
    const char* src = source.c_str();
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        error = std::string("Shader compile failed: ") + log;
        glDeleteShader(s);
        return 0;
    }
    return s;
}

}  // namespace

struct OcioDisplay::Impl {
    struct Lut {
        GLuint tex = 0;
        GLenum target = 0;
        std::string sampler;
    };

    std::string error;
    std::string description;
    OCIO::ConstCPUProcessorRcPtr cpu;
    OCIO::GpuShaderDescRcPtr shader;
    GLuint program = 0;
    GLuint vao = 0;
    GLuint fbo = 0;
    GLuint out = 0;
    int outW = 0;
    int outH = 0;
    std::vector<Lut> luts;
    GLint locGain = -1;

    ~Impl() {
        for (auto& l : luts) glDeleteTextures(1, &l.tex);
        if (out) glDeleteTextures(1, &out);
        if (fbo) glDeleteFramebuffers(1, &fbo);
        if (vao) glDeleteVertexArrays(1, &vao);
        if (program) glDeleteProgram(program);
    }

    bool buildProcessor() {
        OCIO::ConstConfigRcPtr config;
        const char* env = std::getenv("OCIO");
        if (env && *env) {
            config = OCIO::Config::CreateFromEnv();
        } else {
            config = OCIO::Config::CreateFromFile("ocio://studio-config-latest");
        }
        std::string input = OCIO::ROLE_SCENE_LINEAR;
        for (const char* name : {"ACEScg", "ACES - ACEScg", "lin_ap1"}) {
            if (config->getColorSpace(name)) {
                input = name;
                break;
            }
        }
        const std::string display = config->getDefaultDisplay();
        const std::string view = config->getDefaultView(display.c_str());

        auto dvt = OCIO::DisplayViewTransform::Create();
        dvt->setSrc(input.c_str());
        dvt->setDisplay(display.c_str());
        dvt->setView(view.c_str());
        auto processor = config->getProcessor(dvt);

        cpu = processor->getOptimizedCPUProcessor(OCIO::BIT_DEPTH_F32, OCIO::BIT_DEPTH_F32,
                                                  OCIO::OPTIMIZATION_DEFAULT);
        shader = OCIO::GpuShaderDesc::CreateShaderDesc();
        shader->setLanguage(OCIO::GPU_LANGUAGE_GLSL_4_0);
        shader->setFunctionName("OCIODisplay");
        shader->setResourcePrefix("ocio_");
        processor->getDefaultGPUProcessor()->extractGpuShaderInfo(shader);

        std::ostringstream d;
        d << (env && *env ? env : config->getName()) << " / " << display << " / " << view
          << " (from " << input << ")";
        description = d.str();
        return true;
    }

    bool buildProgram() {
        const std::string fragment = std::string(
                                         "#version 410 core\n"
                                         "in vec2 vUv;\n"
                                         "out vec4 fragColor;\n"
                                         "uniform sampler2D uR;\n"
                                         "uniform sampler2D uG;\n"
                                         "uniform sampler2D uB;\n"
                                         "uniform float uGain;\n") +
                                     shader->getShaderText() +
                                     "\nvoid main() {\n"
                                     "    vec4 c = vec4(texture(uR, vUv).r, texture(uG, vUv).r,\n"
                                     "                  texture(uB, vUv).r, 1.0);\n"
                                     "    c.rgb *= uGain;\n"
                                     "    fragColor = OCIODisplay(c);\n"
                                     "}\n";
        GLuint vs = compile(GL_VERTEX_SHADER, kVertexShader, error);
        if (!vs) return false;
        GLuint fs = compile(GL_FRAGMENT_SHADER, fragment, error);
        if (!fs) {
            glDeleteShader(vs);
            return false;
        }
        program = glCreateProgram();
        glAttachShader(program, vs);
        glAttachShader(program, fs);
        glLinkProgram(program);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096];
            glGetProgramInfoLog(program, sizeof(log), nullptr, log);
            error = std::string("Shader link failed: ") + log;
            return false;
        }
        glGenVertexArrays(1, &vao);
        locGain = glGetUniformLocation(program, "uGain");
        return true;
    }

    void uploadLuts() {
        const auto filter = [](OCIO::Interpolation i) {
            return i == OCIO::INTERP_NEAREST ? GL_NEAREST : GL_LINEAR;
        };
        for (unsigned i = 0; i < shader->getNum3DTextures(); ++i) {
            const char* texName = nullptr;
            const char* sampler = nullptr;
            unsigned edge = 0;
            OCIO::Interpolation interp = OCIO::INTERP_LINEAR;
            shader->get3DTexture(i, texName, sampler, edge, interp);
            const float* values = nullptr;
            shader->get3DTextureValues(i, values);
            Lut lut{0, GL_TEXTURE_3D, sampler};
            glGenTextures(1, &lut.tex);
            glBindTexture(GL_TEXTURE_3D, lut.tex);
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, filter(interp));
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, filter(interp));
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
            glTexImage3D(GL_TEXTURE_3D, 0, GL_RGB32F, edge, edge, edge, 0, GL_RGB, GL_FLOAT,
                         values);
            luts.push_back(std::move(lut));
        }
        for (unsigned i = 0; i < shader->getNumTextures(); ++i) {
            const char* texName = nullptr;
            const char* sampler = nullptr;
            unsigned w = 0;
            unsigned h = 0;
            OCIO::GpuShaderDesc::TextureType channel = OCIO::GpuShaderDesc::TEXTURE_RGB_CHANNEL;
            OCIO::GpuShaderDesc::TextureDimensions dims = OCIO::GpuShaderDesc::TEXTURE_2D;
            OCIO::Interpolation interp = OCIO::INTERP_LINEAR;
            shader->getTexture(i, texName, sampler, w, h, channel, dims, interp);
            const float* values = nullptr;
            shader->getTextureValues(i, values);
            const bool red = channel == OCIO::GpuShaderDesc::TEXTURE_RED_CHANNEL;
            const GLint internal = red ? GL_R32F : GL_RGB32F;
            const GLenum format = red ? GL_RED : GL_RGB;
            Lut lut{0,
                    dims == OCIO::GpuShaderDesc::TEXTURE_1D ? GLenum(GL_TEXTURE_1D)
                                                            : GLenum(GL_TEXTURE_2D),
                    sampler};
            glGenTextures(1, &lut.tex);
            glBindTexture(lut.target, lut.tex);
            glTexParameteri(lut.target, GL_TEXTURE_MIN_FILTER, filter(interp));
            glTexParameteri(lut.target, GL_TEXTURE_MAG_FILTER, filter(interp));
            glTexParameteri(lut.target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(lut.target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            if (lut.target == GL_TEXTURE_1D) {
                glTexImage1D(GL_TEXTURE_1D, 0, internal, w, 0, format, GL_FLOAT, values);
            } else {
                glTexImage2D(GL_TEXTURE_2D, 0, internal, w, h, 0, format, GL_FLOAT, values);
            }
            luts.push_back(std::move(lut));
        }
    }

    // OCIO's dynamic properties, if the view has any.
    void setUniforms() {
        for (unsigned i = 0; i < shader->getNumUniforms(); ++i) {
            OCIO::GpuShaderDesc::UniformData data;
            const char* name = shader->getUniform(i, data);
            const GLint loc = glGetUniformLocation(program, name);
            if (loc < 0) continue;
            switch (data.m_type) {
                case OCIO::UNIFORM_DOUBLE:
                    glUniform1f(loc, static_cast<float>(data.m_getDouble()));
                    break;
                case OCIO::UNIFORM_BOOL:
                    glUniform1i(loc, data.m_getBool() ? 1 : 0);
                    break;
                case OCIO::UNIFORM_FLOAT3: {
                    const auto& v = data.m_getFloat3();
                    glUniform3f(loc, v[0], v[1], v[2]);
                    break;
                }
                case OCIO::UNIFORM_VECTOR_FLOAT:
                    glUniform1fv(loc, data.m_vectorFloat.m_getSize(),
                                 data.m_vectorFloat.m_getVector());
                    break;
                case OCIO::UNIFORM_VECTOR_INT:
                    glUniform1iv(loc, data.m_vectorInt.m_getSize(), data.m_vectorInt.m_getVector());
                    break;
                default:
                    break;
            }
        }
    }

    void ensureOutput(int w, int h) {
        if (out && w == outW && h == outH) return;
        if (!out) glGenTextures(1, &out);
        glBindTexture(GL_TEXTURE_2D, out);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        if (!fbo) glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out, 0);
        outW = w;
        outH = h;
    }
};

OcioDisplay::OcioDisplay() : impl_(std::make_unique<Impl>()) {}
OcioDisplay::~OcioDisplay() = default;

bool OcioDisplay::init() {
    try {
        if (!impl_->buildProcessor()) return false;
    } catch (const OCIO::Exception& e) {
        impl_->error = std::string("OpenColorIO: ") + e.what();
        return false;
    }
    if (!impl_->buildProgram()) return false;
    impl_->uploadLuts();
    return true;
}

bool OcioDisplay::ready() const {
    return impl_->program != 0 && impl_->error.empty();
}
const std::string& OcioDisplay::error() const {
    return impl_->error;
}
const std::string& OcioDisplay::description() const {
    return impl_->description;
}
unsigned OcioDisplay::output() const {
    return impl_->out;
}

unsigned OcioDisplay::render(const PlaneTextures& planes, float gainStops) {
    if (!ready() || planes.empty()) return 0;
    Impl& m = *impl_;

    GLint prevFbo = 0;
    GLint prevProgram = 0;
    GLint prevVao = 0;
    GLint prevViewport[4] = {};
    GLint prevActive = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prevFbo);
    glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
    glGetIntegerv(GL_VIEWPORT, prevViewport);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActive);
    const GLboolean blend = glIsEnabled(GL_BLEND);
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);

    m.ensureOutput(planes.width(), planes.height());
    glBindFramebuffer(GL_FRAMEBUFFER, m.fbo);
    glViewport(0, 0, planes.width(), planes.height());
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glUseProgram(m.program);

    const char* names[3] = {"uR", "uG", "uB"};
    for (int c = 0; c < 3; ++c) {
        glActiveTexture(GL_TEXTURE0 + c);
        glBindTexture(GL_TEXTURE_2D, planes.texture(c));
        glUniform1i(glGetUniformLocation(m.program, names[c]), c);
    }
    for (size_t i = 0; i < m.luts.size(); ++i) {
        const int unit = kFirstLutUnit + static_cast<int>(i);
        glActiveTexture(GL_TEXTURE0 + unit);
        glBindTexture(m.luts[i].target, m.luts[i].tex);
        glUniform1i(glGetUniformLocation(m.program, m.luts[i].sampler.c_str()), unit);
    }
    glUniform1f(m.locGain, std::exp2(gainStops));
    m.setUniforms();

    glBindVertexArray(m.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindVertexArray(prevVao);
    glUseProgram(prevProgram);
    glBindFramebuffer(GL_FRAMEBUFFER, prevFbo);
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
    glActiveTexture(prevActive);
    if (blend) glEnable(GL_BLEND);
    if (scissor) glEnable(GL_SCISSOR_TEST);
    return m.out;
}

std::array<float, 3> OcioDisplay::cpuReference(float r, float g, float b, float gainStops) const {
    const float k = std::exp2(gainStops);
    float px[3] = {r * k, g * k, b * k};
    if (impl_->cpu) impl_->cpu->applyRGB(px);
    return {px[0], px[1], px[2]};
}

}  // namespace gl::ui
