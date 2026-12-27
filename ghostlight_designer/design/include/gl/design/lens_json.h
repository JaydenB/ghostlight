#pragma once

#include "nlohmann/json.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

struct OpticalSystem;

namespace gl::design {

// The .lens file as parsed. Key order and fields we don't understand are kept,
// so saving writes back everything that was read.
using Json = nlohmann::ordered_json;

std::optional<Json> readLensFile(const std::filesystem::path& path, std::string* error = nullptr);

// Two-space indent and a final newline, like the old Python writer. Writes a
// temporary file beside `path` and renames it, so a failed save never leaves
// half a lens behind.
bool writeLensFile(const Json& doc, const std::filesystem::path& path,
                   std::string* error = nullptr);
std::string dumpLens(const Json& doc);

// Loads `doc` through the core's loader. The loader only reads files, so this
// writes a temporary one. This is the commit path: the loader decides what the
// JSON means.
std::optional<OpticalSystem> loadSystem(const Json& doc, std::string* error = nullptr);

// A random version 4 UUID, lower case.
std::string newUuid();

// --- Templates. Every one passes the schema. ---

// A lens holding only an iris, 50 mm in front of the sensor. "New lens"
// starts here, because the core can't load a lens with no surfaces.
Json newLens(const std::string& name);
// A surface: flat, given clear radius and thickness to the next surface.
Json newSurface(double clearRadius, double thickness);
// A singlet of `glass` (a key in the lens's glass catalogue): two faces, both
// curved gently towards the light, centre thickness 3 mm.
Json newSinglet(const std::string& name, const std::string& glass, double clearRadius);
// An iris: one flat surface with a circular aperture.
Json newIris(double clearRadius);
// A copy with new UUIDs for the element and its surfaces.
Json duplicateElement(const Json& element);

// --- Element positions along the axis. ---
//
// An element's z is either absolute or relative to the element before it
// (`relative_to_preceding`). These helpers work in resolved (absolute) z and
// write each element back in its own mode, so edits never change a mode.

std::vector<double> resolvedZ(const Json& doc);
// Moves every element after element `e` back by `delta` mm, changing only the
// values that must change (relative elements follow the one before them).
void shiftElementsAfter(Json& doc, std::size_t e, double delta);
void setResolvedZ(Json& doc, const std::vector<double>& z);

// Sum of the thicknesses inside an element: first vertex to last vertex.
double elementLength(const Json& element);

// Gap from the last vertex of element `e` to the next element's first vertex.
// For the last element, the back focal distance (to the sensor).
double gapAfterElement(const Json& doc, std::size_t e);

// Lays the elements out one after another from the first element's z, with the
// given gap after each one (or from `firstZ`). The last gap is the back
// focal distance. Elements whose place doesn't change are left untouched.
void layOut(Json& doc, const std::vector<double>& gaps,
            std::optional<double> firstZ = std::nullopt);
std::vector<double> gapsAfterElements(const Json& doc);

// Index of the element with this id, or -1. Of the surface: element and index.
int findElement(const Json& doc, const std::string& id);
struct SurfaceRef {
    int element = -1;
    int surface = -1;
    explicit operator bool() const { return element >= 0; }
};
SurfaceRef findSurface(const Json& doc, const std::string& id);

}  // namespace gl::design
