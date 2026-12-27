#include "gl/design/pose_bake.h"

#include "optical_system.h"

#include <cmath>

namespace gl::design {

namespace {

// Everything below copies the core loader's float maths and operation order,
// so the result matches it to the last bit where the compiler allows.

struct Transform {
    float pos[3] = {0, 0, 0};
    float rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float pivCorr[3] = {0, 0, 0};
};

// R = Ry(tilt_y) * Rx(tilt_x) * Rz(roll), row-major.
void makeRotation(float tiltXDeg, float tiltYDeg, float rollDeg, float out[9]) {
    const float PI = 3.14159265358979323846f;
    const float tx = tiltXDeg * (PI / 180.0f);
    const float ty = tiltYDeg * (PI / 180.0f);
    const float rz = rollDeg * (PI / 180.0f);
    const float cx = std::cos(tx), sx = std::sin(tx);
    const float cy = std::cos(ty), sy = std::sin(ty);
    const float cz = std::cos(rz), sz = std::sin(rz);
    out[0] = cy * cz + sy * sx * sz;
    out[1] = -cy * sz + sy * sx * cz;
    out[2] = sy * cx;
    out[3] = cx * sz;
    out[4] = cx * cz;
    out[5] = -sx;
    out[6] = -sy * cz + cy * sx * sz;
    out[7] = sy * sz + cy * sx * cz;
    out[8] = cy * cx;
}

void mulVec(const float A[9], const float b[3], float c[3]) {
    c[0] = A[0] * b[0] + A[1] * b[1] + A[2] * b[2];
    c[1] = A[3] * b[0] + A[4] * b[1] + A[5] * b[2];
    c[2] = A[6] * b[0] + A[7] * b[1] + A[8] * b[2];
}

void mulMat(const float A[9], const float B[9], float C[9]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) s += A[i * 3 + k] * B[k * 3 + j];
            C[i * 3 + j] = s;
        }
}

Transform elementTransform(const ElementPose& pose) {
    Transform t;
    for (int i = 0; i < 3; ++i) t.pos[i] = pose.pos[i];
    makeRotation(pose.rotDeg[0], pose.rotDeg[1], pose.rotDeg[2], t.rot);
    if (pose.pivot[0] != 0.0f || pose.pivot[1] != 0.0f || pose.pivot[2] != 0.0f) {
        float rp[3];
        mulVec(t.rot, pose.pivot, rp);
        for (int i = 0; i < 3; ++i) t.pivCorr[i] = pose.pivot[i] - rp[i];
    }
    return t;
}

void applyRigPivot(const RigPivot& p, const float point[3], Transform& t) {
    float rOff[9];
    makeRotation(p.offRotDeg[0], p.offRotDeg[1], p.offRotDeg[2], rOff);
    const float rel[3] = {t.pos[0] - point[0], t.pos[1] - point[1], t.pos[2] - point[2]};
    float rotated[3];
    mulVec(rOff, rel, rotated);
    for (int i = 0; i < 3; ++i) t.pos[i] = rotated[i] + point[i] + p.offPos[i];
    float rNew[9];
    mulMat(rOff, t.rot, rNew);
    for (int i = 0; i < 9; ++i) t.rot[i] = rNew[i];
    float corr[3];
    mulVec(rOff, t.pivCorr, corr);
    for (int i = 0; i < 3; ++i) t.pivCorr[i] = corr[i];
}

}  // namespace

bool bakePoses(OpticalSystem& system, const LensLayout& layout) {
    const auto& els = layout.elements;
    if (els.empty()) return false;
    const int nSurf = static_cast<int>(system.surfaces.size());
    for (const auto& e : els)
        if (e.surfaceIds.empty() || e.firstSurface < 0 ||
            e.firstSurface + static_cast<int>(e.surfaceIds.size()) > nSurf)
            return false;
    for (const auto& p : layout.pivots)
        for (int idx : p.elements)
            if (idx < 0 || idx >= static_cast<int>(els.size())) return false;

    // Pass 1: element transforms (z already resolved).
    std::vector<Transform> xf;
    xf.reserve(els.size());
    for (const auto& e : els) xf.push_back(elementTransform(e.pose));

    // Pass 2: the pivot rig, in file order.
    for (const auto& p : layout.pivots) {
        if (p.elements.empty()) continue;
        float point[3];
        if (p.manual) {
            for (int i = 0; i < 3; ++i) point[i] = p.point[i];
        } else {
            double sx = 0, sy = 0, sz = 0;
            for (int idx : p.elements) {
                sx += xf[idx].pos[0];
                sy += xf[idx].pos[1];
                sz += xf[idx].pos[2];
            }
            const double n = static_cast<double>(p.elements.size());
            point[0] = static_cast<float>(sx / n);
            point[1] = static_cast<float>(sy / n);
            point[2] = static_cast<float>(sz / n);
        }
        for (int idx : p.elements) applyRigPivot(p, point, xf[idx]);
    }

    // Pass 3: surface vertices.
    std::vector<float> lastNominal(els.size());
    for (size_t k = 0; k < els.size(); ++k) {
        const Transform& M = xf[k];
        const float nominalZ = M.pos[2];
        float cumLocal = 0.0f;
        float cumNominal = nominalZ;
        float last = nominalZ;
        for (size_t j = 0; j < els[k].surfaceIds.size(); ++j) {
            Surface& s = system.surfaces[els[k].firstSurface + j];
            s.decenter_x = M.pos[0] + M.pivCorr[0] + M.rot[2] * cumLocal;
            s.decenter_y = M.pos[1] + M.pivCorr[1] + M.rot[5] * cumLocal;
            s.z = M.pos[2] + M.pivCorr[2] + M.rot[8] * cumLocal;
            for (int i = 0; i < 9; ++i) s.rot[i] = M.rot[i];
            last = cumNominal;
            cumLocal += s.thickness;
            cumNominal += s.thickness;
        }
        lastNominal[k] = last;
    }

    // Gaps between elements, from nominal (pre-tilt) z.
    for (size_t k = 0; k + 1 < els.size(); ++k) {
        const int lastIdx = els[k].firstSurface + static_cast<int>(els[k].surfaceIds.size()) - 1;
        system.surfaces[lastIdx].thickness = xf[k + 1].pos[2] - lastNominal[k];
    }

    // Sensor at z = 0, from the last element's position before the rig.
    float internal = 0.0f;
    const auto& lastEl = els.back();
    for (size_t j = 0; j < lastEl.surfaceIds.size(); ++j)
        internal += system.surfaces[lastEl.firstSurface + j].thickness;
    const float total = lastEl.pose.pos[2] + internal;
    for (auto& s : system.surfaces) s.z -= total;
    return true;
}

}  // namespace gl::design
