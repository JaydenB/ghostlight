#include "gl/design/core_info.h"

#include "optical_system.h"
#include "trace.h"

namespace gl::design {

LensProbe probeLens(const std::filesystem::path& lensFile) {
    LensProbe probe;
    OpticalSystem lens;
    if (!lens.load(lensFile.string().c_str()) || lens.surfaces.empty()) return probe;
    probe.loaded = true;
    probe.surfaceCount = lens.surfaces.size();

    // Start just in front of the first vertex, travelling down the axis (+z).
    Ray ray;
    ray.origin = Vec3f(0.0f, 0.0f, lens.surfaces.front().z - 10.0f);
    ray.dir = Vec3f(0.0f, 0.0f, 1.0f);
    const TraceResult hit = trace_primary_ray(ray, lens);
    probe.onAxisReached = hit.status == TraceStatus::OK;
    probe.onAxisX = hit.position.x;
    probe.onAxisY = hit.position.y;
    return probe;
}

}  // namespace gl::design
