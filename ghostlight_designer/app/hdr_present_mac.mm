// The IOSurface hand-over from OpenGL to Metal follows Alex Fry's OpenRV HDR
// fork (RvCommon/IOSurfaceSharedImage.mm, MetalPresentWidget.mm).
#include "hdr_present.h"

#include "gl/ui/gl.h"

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#import <AppKit/AppKit.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <OpenGL/CGLCurrent.h>
#import <OpenGL/CGLIOSurface.h>
#import <QuartzCore/CAMetalLayer.h>

#include <array>
#include <cstdio>

// Lies over GLFW's view to show the Metal layer, and leaves all input to it.
@interface GhostlightHdrView : NSView
@end
@implementation GhostlightHdrView
- (NSView*)hitTest:(NSPoint)point {
    (void)point;
    return nil;
}
@end

namespace gl {

namespace {
// Metal reads a surface after OpenGL has moved on, so take turns.
constexpr int kSurfaces = 3;
}  // namespace

struct HdrPresent::Impl {
    struct Shared {
        IOSurfaceRef surface = nullptr;
        id<MTLTexture> metal = nil;
        GLuint texture = 0;
        GLuint fbo = 0;
    };

    NSWindow* window = nil;
    GhostlightHdrView* view = nil;
    CAMetalLayer* layer = nil;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    GLuint texture = 0;  // what the frame is drawn into
    GLuint fbo = 0;
    std::array<Shared, kSurfaces> shared;
    int next = 0;
    int width = 0;
    int height = 0;
    bool failed = false;

    ~Impl() {
        [view removeFromSuperview];
        freeBuffers();
    }

    void freeBuffers() {
        for (auto& s : shared) {
            if (s.fbo) glDeleteFramebuffers(1, &s.fbo);
            if (s.texture) glDeleteTextures(1, &s.texture);
            if (s.surface) CFRelease(s.surface);
            s = {};
        }
        if (fbo) glDeleteFramebuffers(1, &fbo);
        if (texture) glDeleteTextures(1, &texture);
        fbo = texture = 0;
        width = height = 0;
    }

    bool makeLayer() {
        if (layer) return true;
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        if (!queue) return false;
        layer = [CAMetalLayer layer];
        layer.device = device;
        layer.pixelFormat = MTLPixelFormatRGBA16Float;
        layer.framebufferOnly = NO;  // the frame is copied in
        layer.opaque = YES;
        layer.wantsExtendedDynamicRangeContent = YES;
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceExtendedSRGB);
        layer.colorspace = space;
        CGColorSpaceRelease(space);

        NSView* parent = window.contentView;
        view = [[GhostlightHdrView alloc] initWithFrame:parent.bounds];
        view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        view.layer = layer;
        view.wantsLayer = YES;
        view.hidden = YES;
        [parent addSubview:view];
        return true;
    }

    static bool attach(GLuint& fbo, GLenum target, GLuint texture) {
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, texture, 0);
        return glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    }

    bool makeShared(Shared& s, int w, int h) {
        const size_t rowBytes = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, size_t(w) * 8);
        s.surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{
            (id)kIOSurfaceWidth : @(w),
            (id)kIOSurfaceHeight : @(h),
            (id)kIOSurfaceBytesPerElement : @8,
            (id)kIOSurfaceBytesPerRow : @(rowBytes),
            (id)kIOSurfacePixelFormat : @(uint32_t('RGhA')),
        });
        if (!s.surface) return false;
        MTLTextureDescriptor* d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                               width:w
                                                              height:h
                                                           mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        s.metal = [device newTextureWithDescriptor:d iosurface:s.surface plane:0];
        if (!s.metal) return false;
        // OpenGL takes IOSurfaces only as rectangle textures.
        glGenTextures(1, &s.texture);
        glBindTexture(GL_TEXTURE_RECTANGLE, s.texture);
        const CGLError e =
            CGLTexImageIOSurface2D(CGLGetCurrentContext(), GL_TEXTURE_RECTANGLE, GL_RGBA16F, w, h,
                                   GL_RGBA, GL_HALF_FLOAT, s.surface, 0);
        glBindTexture(GL_TEXTURE_RECTANGLE, 0);
        return e == kCGLNoError && attach(s.fbo, GL_TEXTURE_RECTANGLE, s.texture);
    }

    bool makeBuffers(int w, int h) {
        if (w == width && h == height) return true;
        freeBuffers();
        glGenTextures(1, &texture);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glBindTexture(GL_TEXTURE_2D, 0);
        bool ok = attach(fbo, GL_TEXTURE_2D, texture);
        for (auto& s : shared) ok = ok && makeShared(s, w, h);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (!ok) {
            freeBuffers();
            return false;
        }
        width = w;
        height = h;
        return true;
    }
};

HdrPresent::HdrPresent(GLFWwindow* window) : impl_(std::make_unique<Impl>()) {
    impl_->window = glfwGetCocoaWindow(window);
}

HdrPresent::~HdrPresent() = default;

bool HdrPresent::available() const {
    return !impl_->failed &&
           impl_->window.screen.maximumPotentialExtendedDynamicRangeColorComponentValue > 1.0;
}

float HdrPresent::headroom() const {
    NSScreen* screen = impl_->window.screen;
    return screen ? static_cast<float>(screen.maximumExtendedDynamicRangeColorComponentValue)
                  : 1.0f;
}

bool HdrPresent::begin(int width, int height) {
    Impl& m = *impl_;
    if (m.failed || width <= 0 || height <= 0) return false;
    @autoreleasepool {
        if (!m.makeLayer() || !m.makeBuffers(width, height)) {
            std::fprintf(stderr, "HDR is off: could not share the picture with Metal.\n");
            m.failed = true;  // don't try again every frame
            hide();
            return false;
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, m.fbo);
    return true;
}

void HdrPresent::present() {
    Impl& m = *impl_;
    if (!m.fbo) return;
    @autoreleasepool {
        auto& s = m.shared[m.next];
        m.next = (m.next + 1) % kSurfaces;
        // OpenGL's rows run bottom to top and Metal's top to bottom.
        glBindFramebuffer(GL_READ_FRAMEBUFFER, m.fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s.fbo);
        glDisable(GL_SCISSOR_TEST);
        glBlitFramebuffer(0, 0, m.width, m.height, 0, m.height, m.width, 0, GL_COLOR_BUFFER_BIT,
                          GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glFlush();  // Metal sees the surface only once OpenGL's work is sent

        m.layer.contentsScale = m.window.backingScaleFactor;
        const CGSize size = CGSizeMake(m.width, m.height);
        if (!CGSizeEqualToSize(m.layer.drawableSize, size)) m.layer.drawableSize = size;
        id<CAMetalDrawable> drawable = [m.layer nextDrawable];
        if (!drawable) return;  // none free: skip this frame
        id<MTLCommandBuffer> commands = [m.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:s.metal toTexture:drawable.texture];
        [blit endEncoding];
        [commands presentDrawable:drawable];
        [commands commit];
        m.view.hidden = NO;
    }
}

void HdrPresent::hide() {
    impl_->view.hidden = YES;
}

unsigned HdrPresent::framebuffer() const {
    return impl_->fbo;
}

}  // namespace gl
