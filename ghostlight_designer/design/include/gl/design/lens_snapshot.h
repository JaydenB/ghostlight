#pragma once

#include <memory>

namespace gl::design {

// Immutable view of the lens at one revision, read by worker threads.
// Filled in by milestone 2.
struct LensSnapshot {
    unsigned long long revision = 0;
};

}  // namespace gl::design

namespace gl {
using LensPtr = std::shared_ptr<const design::LensSnapshot>;
}
