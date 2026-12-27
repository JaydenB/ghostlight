#pragma once

#include "gl/design/lens_snapshot.h"

#include <array>
#include <vector>

struct OpticalSystem;
struct Surface;

namespace gl::design {

// The lens's shape for the Section view, and picking in it. World
// coordinates, mm: z along the
// optical axis towards the sensor (the sensor is the plane z = 0), y up.
// Surfaces are placed by their baked decenter and rotation, as the tracer
// sees them, so tilted and shifted elements draw where they really are.

using Point2 = std::array<double, 2>;
using Point3 = std::array<double, 3>;

// A surface's height above its vertex plane at (x, y) in its own frame.
// NaN outside the conic's domain.
double surfaceSag(const Surface& s, double x, double y);
// A point in a surface's own frame (vertex at the origin) to world.
Point3 surfaceToWorld(const Surface& s, const Point3& local);
// A world point to the surface's own frame.
Point3 worldToSurface(const Surface& s, const Point3& world);

// ---- Section (2D) -----------------------------------------------------------

// Which plane the section cuts: y-z (the usual side view) or x-z, where
// cylindrical anamorphic faces show the curvature they have across.
enum class SectionPlane { YZ, XZ };

struct SectionCurve {
    int surface = -1;
    std::vector<Point2> pts;  // (z, t), from -edge to +edge; t = y or x
};

struct SectionElement {
    int element = -1;  // index into the snapshot's elements
    bool iris = false;
    bool muted = false;                             // every surface switched off
    double meanIor = 1.0;                           // of its glass, for the tint
    std::vector<std::vector<Point2>> pieces;        // closed outlines of each glass
    std::vector<std::array<int, 2>> pieceSurfaces;  // each piece's front and back face
    std::vector<SectionCurve> curves;               // each face; for an iris, its two blades
};

struct LensSection {
    std::vector<SectionElement> elements;
    double minZ = 0.0, maxZ = 0.0;  // extent along the axis, including the sensor
    double maxT = 1.0;              // largest height, including the sensor
    double sensorHalf = 0.0;        // the format's half height (or width for x-z)
};

LensSection buildSection(const OpticalSystem& system, const std::vector<ElementInfo>& elements,
                         SectionPlane plane, double sensorHalf);

// What a pick found. surface = -1 for a whole lens.
struct ShapeHit {
    int element = -1;
    int surface = -1;
    explicit operator bool() const { return element >= 0; }
};

// The face nearest to `p` within `tolerance` (section units, mm), else the
// glass `p` is inside, with its nearer face.
ShapeHit hitSection(const LensSection& section, const Point2& p, double tolerance);

}  // namespace gl::design
