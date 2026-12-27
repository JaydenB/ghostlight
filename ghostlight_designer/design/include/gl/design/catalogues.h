#pragma once

// The glass and coating catalogues, ported from the old Designer
// (material_catalogue.py, coating_catalogue.py) with the same files, formats
// and rules: bundled files first, then the user's file, and the user wins on
// a clash. Catalogues are only an authoring help: picking an entry copies it
// into the lens, and nothing in a .lens file points back at a catalogue.

#include "gl/design/lens_json.h"

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gl::design {

// --- Glass ---

struct CatalogueMaterial {
    std::string key;  // written into .lens materials
    std::string displayName;
    std::string catalogueRef;  // vendor provenance, e.g. "Schott:N-BK7"
    std::string vendor;        // "Schott", "Ohara", ... or "User"
    std::vector<std::string> tags;
    Json dispersion;  // the only part that reaches a lens
    std::optional<double> nd, vd;
    std::optional<std::pair<double, double>> wavelengthRangeNm;
    std::string glassCode, glassStatus;
    std::optional<double> densityGcm3;
    std::string description, comments, references, sourceFile;

    // The entry stored under `key` in a lens's glass_catalogue: name,
    // catalogue_ref and dispersion only.
    Json lensEntry() const;
};

class MaterialCatalogue {
public:
    // Every *.json in `bundledDir` in name order, then `userFile` if it
    // exists. A broken file is skipped and reported in `problems`; the rest
    // still load.
    static MaterialCatalogue load(const std::filesystem::path& bundledDir,
                                  const std::filesystem::path& userFile = {},
                                  std::vector<std::string>* problems = nullptr);
    // Adds one file's glasses; later keys replace earlier ones in place.
    bool addFile(const std::filesystem::path& file, std::string* problem = nullptr);

    const std::vector<CatalogueMaterial>& all() const { return items_; }
    std::size_t size() const { return items_.size(); }
    const CatalogueMaterial* byKey(const std::string& key) const;
    const CatalogueMaterial* byRef(const std::string& ref) const;
    // byKey, or else a glass whose display name is `key` (older files used bare
    // names like "N-BK7"); Schott wins a tie, as in the old Designer.
    const CatalogueMaterial* resolve(const std::string& key) const;
    // Vendors present, sorted. The UI adds "Custom".
    std::vector<std::string> vendors() const;
    // All filters optional and combined; `query` matches key, names, ref,
    // description, comments and tags, ignoring case.
    std::vector<const CatalogueMaterial*> search(const std::string& query = {},
                                                 const std::string& vendor = {},
                                                 const std::string& tag = {}) const;

private:
    void add(CatalogueMaterial m);
    std::vector<CatalogueMaterial> items_;
    std::map<std::string, std::size_t> byKey_;
    std::map<std::string, std::size_t> byRef_;
};

// --- Glass helpers for the editor ---

// "Custom" in the Designer column: a glass that lives only in the lens.
inline constexpr const char* kCustomDesigner = "Custom";
// A crown glass (N-BK7), for a new Custom glass with nothing to start from.
inline constexpr double kDefaultCustomNd = 1.5168;
inline constexpr double kDefaultCustomVd = 64.17;
// The default glass for new lenses.
inline constexpr const char* kDefaultGlassKey = "Schott_N-BK7";

// nd and Vd of a dispersion: read directly for the Abbe model, worked out at
// the d, F and C lines for Sellmeier.
std::pair<std::optional<double>, std::optional<double>> dispersionNdVd(const Json& dispersion);
// "Custom_" plus 8 random hex digits.
std::string newCustomGlassKey();
// A glass_catalogue entry for a Custom glass with the Abbe model.
Json abbeGlass(const std::string& name, double nd, double vd);

// What the editor shows for the glass under `key` in a lens: the catalogue
// glass if the catalogue knows it (also by bare display name), else the
// lens's own entry, shown as Custom with editable nd and Vd.
struct GlassInfo {
    std::string key;
    std::string name;    // display name; "air" for air, "Custom" for an unnamed lens-only glass
    std::string vendor;  // catalogue vendor, or "Custom"
    std::optional<double> nd, vd;
    bool air = false;
    bool custom = false;  // nd and Vd may be edited
};
GlassInfo describeGlass(const Json& lens, const MaterialCatalogue& catalogue,
                        const std::string& key);

// --- Coatings ---

struct CatalogueCoating {
    std::string key;
    std::string displayName;
    std::string vendor;  // "Built-in" or "User"
    std::vector<std::string> tags;
    std::string description;
    Json payload;  // a coating modifier, copied onto a surface as is
};

class CoatingCatalogue {
public:
    static CoatingCatalogue load(const std::filesystem::path& bundledDir,
                                 const std::filesystem::path& userFile = {},
                                 std::vector<std::string>* problems = nullptr);
    bool addFile(const std::filesystem::path& file, std::string* problem = nullptr);

    const std::vector<CatalogueCoating>& all() const { return items_; }
    std::size_t size() const { return items_.size(); }
    const CatalogueCoating* byKey(const std::string& key) const;
    std::vector<const CatalogueCoating*> search(const std::string& query = {},
                                                const std::string& vendor = {},
                                                const std::string& tag = {}) const;

private:
    void add(CatalogueCoating c);
    std::vector<CatalogueCoating> items_;
    std::map<std::string, std::size_t> byKey_;
};

}  // namespace gl::design
