#include "hdr_present.h"

namespace gl {

struct HdrPresent::Impl {};

HdrPresent::HdrPresent(GLFWwindow*) {}
HdrPresent::~HdrPresent() = default;
bool HdrPresent::available() const {
    return false;
}
float HdrPresent::headroom() const {
    return 1.0f;
}
bool HdrPresent::begin(int, int) {
    return false;
}
void HdrPresent::present() {}
void HdrPresent::hide() {}
unsigned HdrPresent::framebuffer() const {
    return 0;
}

}  // namespace gl
