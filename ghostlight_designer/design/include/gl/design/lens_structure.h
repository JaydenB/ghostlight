#pragma once

#include "gl/design/lens_json.h"

#include <optional>
#include <string>
#include <variant>

namespace gl::design {

// Edits that change the lens's make-up rather than one number. They work on
// the JSON only and are loaded through the core afterwards (no drag path).
// Everything is addressed by UUID.

// Puts `element` after the element `after` (empty: at the front). The element
// before it keeps its place and gets a 1 mm gap; the new element takes over the
// gap that was there, so adding at the back keeps the back focal distance.
// `glasses` (key -> catalogue entry) are added to the lens's glass catalogue
// where the key is missing.
struct InsertElement {
    std::string after;
    Json element;
    Json glasses = Json::object();
};
// Removes an element and the gap after it. Removing the last element removes
// the gap before it instead, so the back focal distance stays.
struct DeleteElement {
    std::string id;
};
// Swaps an element with its neighbour (`by` = -1 towards the light, +1 back).
// Gaps stay where they are; the elements trade places.
struct MoveElement {
    std::string id;
    int by = 1;
};
// Adds a flat surface after `after` in the same element. Inside the glass it
// splits the thickness in two (same glass on both sides). After the last face
// it adds 2 mm of the element's glass and pushes later elements back.
struct InsertSurface {
    std::string after;
};
// Removes a surface; its thickness joins the one before. An element keeps at
// least one surface.
struct DeleteSurface {
    std::string id;
};
// Changes a surface's form. The radius is kept.
struct SetForm {
    std::string id;
    std::string type;        // "sphere", "asphere" or "cylindrical"
    std::string axis = "x";  // cylindrical only
    int asphereTerms = -1;   // asphere only: resize the term list, -1 keeps it
};
// Sets the glass after surface `index` of an element. `glass` is the catalogue
// entry to store under `key`; null if the key is already in the lens.
struct SetMaterial {
    std::string element;
    int index = 0;
    std::string key;
    Json glass;
};
// Replaces the surface's coating modifier. Null removes it (uncoated).
struct SetCoating {
    std::string id;
    Json coating;
};
// Replaces the surface's aperture modifier. Null removes it.
struct SetAperture {
    std::string id;
    Json aperture;
};
// Makes this surface the aperture stop (and no other).
struct SetStop {
    std::string id;
};
// Turns a surface on or off (off: rays pass straight through it).
struct SetActive {
    std::string id;
    bool active = true;
};
struct RenameElement {
    std::string id;
    std::string name;
};
struct RenameLens {
    std::string name;
};

using StructuralEdit = std::variant<InsertElement, DeleteElement, MoveElement, InsertSurface,
                                    DeleteSurface, SetForm, SetMaterial, SetCoating, SetAperture,
                                    SetStop, SetActive, RenameElement, RenameLens>;

// Applies `edit` to `doc`. On failure returns false, says why, and leaves
// `doc` unchanged.
bool applyStructural(Json& doc, const StructuralEdit& edit, std::string* error = nullptr);

// The coating or aperture modifier on a surface JSON, or null.
Json modifierOf(const Json& surface, const char* type);

}  // namespace gl::design
