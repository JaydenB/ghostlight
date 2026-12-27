#include "gl/design/lens_snapshot.h"

#include "optical_system.h"

namespace gl::design {

int LensSnapshot::surfaceIndex(std::string_view id) const {
    if (!system) return -1;
    const auto& ids = system->surface_ids;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return static_cast<int>(i);
    return -1;
}

int LensSnapshot::elementIndex(std::string_view id) const {
    if (!elements) return -1;
    for (size_t i = 0; i < elements->size(); ++i)
        if ((*elements)[i].id == id) return static_cast<int>(i);
    return -1;
}

int LensSnapshot::elementOfSurface(int surface) const {
    if (!elements) return -1;
    for (size_t i = 0; i < elements->size(); ++i) {
        const auto& e = (*elements)[i];
        if (surface >= e.firstSurface &&
            surface < e.firstSurface + static_cast<int>(e.surfaceIds.size()))
            return static_cast<int>(i);
    }
    return -1;
}

}  // namespace gl::design
