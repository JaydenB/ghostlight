#include "gl/design/catalogues.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>

namespace gl::design {

namespace {

constexpr const char* kMaterialFormat = "ghostlight-material-catalogue";
constexpr int kMaterialMajor = 1;

// Fraunhofer lines, micrometres.
constexpr double kLambdaD = 0.5875618;
constexpr double kLambdaF = 0.4861327;
constexpr double kLambdaC = 0.6562725;

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool contains(const std::string& hay, const std::string& needleLower) {
    return lower(hay).find(needleLower) != std::string::npos;
}

std::optional<double> optNumber(const Json& j, const char* key) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return std::nullopt;
    return it->get<double>();
}

std::string str(const Json& j, const char* key, const std::string& fallback = {}) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return fallback;
    if (it->is_string()) return it->get<std::string>();
    return it->dump();
}

std::vector<std::string> tagsOf(const Json& j) {
    std::vector<std::string> out;
    const auto it = j.find("tags");
    if (it != j.end() && it->is_array())
        for (const auto& t : *it) out.push_back(t.is_string() ? t.get<std::string>() : t.dump());
    return out;
}

std::optional<Json> readJson(const std::filesystem::path& file, std::string* problem) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        if (problem) *problem = "Can't open " + file.string();
        return std::nullopt;
    }
    try {
        return Json::parse(in);
    } catch (const std::exception& e) {
        if (problem) *problem = file.string() + ": " + e.what();
        return std::nullopt;
    }
}

std::vector<std::filesystem::path> jsonFiles(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return files;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.is_regular_file() && e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
        return a.filename().string() < b.filename().string();
    });
    return files;
}

std::optional<double> sellmeierN(const Json& disp, double lambdaUm) {
    const auto B = disp.find("B");
    const auto C = disp.find("C");
    if (B == disp.end() || C == disp.end() || !B->is_array() || !C->is_array()) return std::nullopt;
    if (B->empty() || B->size() != C->size()) return std::nullopt;
    const double l2 = lambdaUm * lambdaUm;
    double s = 0.0;
    for (std::size_t i = 0; i < B->size(); ++i) {
        if (!(*B)[i].is_number() || !(*C)[i].is_number()) return std::nullopt;
        const double denom = l2 - (*C)[i].get<double>();
        if (denom == 0.0) return std::nullopt;
        s += (*B)[i].get<double>() * l2 / denom;
    }
    const double n2 = 1.0 + s;
    if (n2 <= 0.0) return std::nullopt;
    return std::sqrt(n2);
}

}  // namespace

// --- Glass ---

Json CatalogueMaterial::lensEntry() const {
    return Json{{"name", displayName}, {"catalogue_ref", catalogueRef}, {"dispersion", dispersion}};
}

void MaterialCatalogue::add(CatalogueMaterial m) {
    const auto it = byKey_.find(m.key);
    std::size_t idx;
    if (it != byKey_.end()) {
        idx = it->second;  // same place, newer entry (user over bundled)
        items_[idx] = std::move(m);
    } else {
        idx = items_.size();
        byKey_.emplace(m.key, idx);
        items_.push_back(std::move(m));
    }
    if (!items_[idx].catalogueRef.empty()) byRef_[items_[idx].catalogueRef] = idx;
}

bool MaterialCatalogue::addFile(const std::filesystem::path& file, std::string* problem) {
    auto env = readJson(file, problem);
    if (!env) return false;
    if (!env->is_object() || str(*env, "format") != kMaterialFormat) {
        if (problem) *problem = file.string() + ": not a glass catalogue";
        return false;
    }
    const Json version = env->value("version", Json::object());
    if (!version.is_object() || version.value("major", -1) != kMaterialMajor) {
        if (problem) *problem = file.string() + ": unsupported catalogue version";
        return false;
    }
    const Json source = env->value("source", Json::object());
    const std::string vendor = source.is_object() ? str(source, "vendor") : std::string();
    const auto mats = env->find("materials");
    if (mats == env->end() || !mats->is_object()) return true;
    for (auto it = mats->begin(); it != mats->end(); ++it) {
        const Json& raw = it.value();
        if (!raw.is_object()) continue;
        const Json ui = raw.value("ui", Json::object());
        CatalogueMaterial m;
        m.key = it.key();
        m.displayName = str(raw, "display_name");
        m.catalogueRef = str(raw, "catalogue_ref");
        m.vendor = vendor;
        m.tags = tagsOf(raw);
        m.dispersion = raw.value("dispersion", Json::object());
        if (ui.is_object()) {
            m.nd = optNumber(ui, "nd");
            m.vd = optNumber(ui, "vd");
            const auto wr = ui.find("wavelength_range_nm");
            if (wr != ui.end() && wr->is_array() && wr->size() == 2 && (*wr)[0].is_number() &&
                (*wr)[1].is_number())
                m.wavelengthRangeNm =
                    std::make_pair((*wr)[0].get<double>(), (*wr)[1].get<double>());
            m.glassCode = str(ui, "glass_code");
            m.glassStatus = str(ui, "glass_status");
            m.densityGcm3 = optNumber(ui, "density_g_cm3");
            m.description = str(ui, "description");
            m.comments = str(ui, "comments");
            m.references = str(ui, "references");
            m.sourceFile = str(ui, "source_file");
        }
        add(std::move(m));
    }
    return true;
}

MaterialCatalogue MaterialCatalogue::load(const std::filesystem::path& bundledDir,
                                          const std::filesystem::path& userFile,
                                          std::vector<std::string>* problems) {
    MaterialCatalogue cat;
    auto tryFile = [&](const std::filesystem::path& f) {
        std::string problem;
        if (!cat.addFile(f, &problem) && problems) problems->push_back(problem);
    };
    for (const auto& f : jsonFiles(bundledDir)) tryFile(f);
    std::error_code ec;
    if (!userFile.empty() && std::filesystem::is_regular_file(userFile, ec)) tryFile(userFile);
    return cat;
}

const CatalogueMaterial* MaterialCatalogue::byKey(const std::string& key) const {
    const auto it = byKey_.find(key);
    return it == byKey_.end() ? nullptr : &items_[it->second];
}

const CatalogueMaterial* MaterialCatalogue::byRef(const std::string& ref) const {
    const auto it = byRef_.find(ref);
    return it == byRef_.end() ? nullptr : &items_[it->second];
}

const CatalogueMaterial* MaterialCatalogue::resolve(const std::string& key) const {
    if (key.empty() || key.rfind("Custom_", 0) == 0) return nullptr;
    if (const auto* m = byKey(key)) return m;
    const CatalogueMaterial* best = nullptr;
    for (const auto& m : items_) {
        if (m.displayName != key) continue;
        if (!best) {
            best = &m;
            continue;
        }
        const bool mSchott = m.vendor == "Schott", bSchott = best->vendor == "Schott";
        if ((mSchott && !bSchott) || (mSchott == bSchott && m.vendor < best->vendor)) best = &m;
    }
    return best;
}

std::vector<std::string> MaterialCatalogue::vendors() const {
    std::set<std::string> seen;
    for (const auto& m : items_)
        if (!m.vendor.empty()) seen.insert(m.vendor);
    return {seen.begin(), seen.end()};
}

std::vector<const CatalogueMaterial*> MaterialCatalogue::search(const std::string& query,
                                                                const std::string& vendor,
                                                                const std::string& tag) const {
    const std::string q = lower(query), v = lower(vendor), t = lower(tag);
    std::vector<const CatalogueMaterial*> out;
    for (const auto& m : items_) {
        if (!v.empty() && lower(m.vendor) != v) continue;
        if (!t.empty() && std::none_of(m.tags.begin(), m.tags.end(),
                                       [&](const std::string& x) { return lower(x) == t; }))
            continue;
        if (!q.empty()) {
            std::string hay = m.key + " " + m.displayName + " " + m.catalogueRef + " " +
                              m.description + " " + m.comments;
            for (const auto& x : m.tags) hay += " " + x;
            if (!contains(hay, q)) continue;
        }
        out.push_back(&m);
    }
    return out;
}

std::pair<std::optional<double>, std::optional<double>> dispersionNdVd(const Json& disp) {
    if (!disp.is_object()) return {};
    const std::string model = lower(str(disp, "model"));
    if (model == "abbe") {
        std::optional<double> vd = optNumber(disp, "Vd");
        if (!vd) vd = optNumber(disp, "vd");  // older files spelled it in lower case
        return {optNumber(disp, "nd"), vd};
    }
    if (model == "sellmeier") {
        const auto nd = sellmeierN(disp, kLambdaD);
        const auto nF = sellmeierN(disp, kLambdaF);
        const auto nC = sellmeierN(disp, kLambdaC);
        if (!nd || !nF || !nC) return {};
        if (*nF == *nC) return {nd, std::nullopt};
        return {nd, (*nd - 1.0) / (*nF - *nC)};
    }
    return {};
}

std::string newCustomGlassKey() {
    static std::mt19937 rng{std::random_device{}()};
    char hex[9];
    std::snprintf(hex, sizeof hex, "%08x", static_cast<unsigned>(rng()));
    return std::string("Custom_") + hex;
}

Json abbeGlass(const std::string& name, double nd, double vd) {
    return Json{{"name", name}, {"dispersion", {{"model", "abbe"}, {"nd", nd}, {"Vd", vd}}}};
}

GlassInfo describeGlass(const Json& lens, const MaterialCatalogue& catalogue,
                        const std::string& key) {
    GlassInfo g;
    g.key = key;
    if (key.empty() || key == "air" || key == "AIR") {
        g.air = true;
        g.name = "air";
        g.nd = 1.0;
        return g;
    }
    if (const auto* m = catalogue.resolve(key)) {
        g.name = m->displayName;
        g.vendor = m->vendor;
        g.nd = m->nd;
        g.vd = m->vd;
        if (!g.nd || !g.vd) {
            const auto [nd, vd] = dispersionNdVd(m->dispersion);
            if (!g.nd) g.nd = nd;
            if (!g.vd) g.vd = vd;
        }
        return g;
    }
    g.custom = true;
    g.vendor = kCustomDesigner;
    g.name = kCustomDesigner;  // as the old Designer showed it; the key is a hash
    const auto cat = lens.find("glass_catalogue");
    if (cat != lens.end() && cat->is_object() && cat->contains(key)) {
        const Json& entry = (*cat)[key];
        const std::string named = entry.value("name", std::string());
        if (!named.empty() && named.rfind("Custom_", 0) != 0) g.name = named;
        const auto [nd, vd] = dispersionNdVd(entry.value("dispersion", Json::object()));
        g.nd = nd;
        g.vd = vd;
    }
    return g;
}

// --- Coatings ---

void CoatingCatalogue::add(CatalogueCoating c) {
    const auto it = byKey_.find(c.key);
    if (it != byKey_.end()) {
        items_[it->second] = std::move(c);
        return;
    }
    byKey_.emplace(c.key, items_.size());
    items_.push_back(std::move(c));
}

bool CoatingCatalogue::addFile(const std::filesystem::path& file, std::string* problem) {
    auto env = readJson(file, problem);
    if (!env) return false;
    if (!env->is_object()) {
        if (problem) *problem = file.string() + ": not a coating catalogue";
        return false;
    }
    const std::string vendor = str(*env, "source", "Built-in");
    const auto list = env->find("coatings");
    if (list == env->end() || !list->is_array()) return true;
    for (const auto& entry : *list) {
        if (!entry.is_object()) continue;
        const std::string key = str(entry, "key");
        const auto payload = entry.find("payload");
        if (key.empty() || payload == entry.end() || !payload->is_object())
            continue;  // skipped, as before
        CatalogueCoating c;
        c.key = key;
        c.displayName = str(entry, "display_name", key);
        c.vendor = str(entry, "source_vendor", vendor);
        c.tags = tagsOf(entry);
        c.description = str(entry, "description");
        c.payload = *payload;
        add(std::move(c));
    }
    return true;
}

CoatingCatalogue CoatingCatalogue::load(const std::filesystem::path& bundledDir,
                                        const std::filesystem::path& userFile,
                                        std::vector<std::string>* problems) {
    CoatingCatalogue cat;
    auto tryFile = [&](const std::filesystem::path& f) {
        std::string problem;
        if (!cat.addFile(f, &problem) && problems) problems->push_back(problem);
    };
    for (const auto& f : jsonFiles(bundledDir)) tryFile(f);
    std::error_code ec;
    if (!userFile.empty() && std::filesystem::is_regular_file(userFile, ec)) tryFile(userFile);
    return cat;
}

const CatalogueCoating* CoatingCatalogue::byKey(const std::string& key) const {
    const auto it = byKey_.find(key);
    return it == byKey_.end() ? nullptr : &items_[it->second];
}

std::vector<const CatalogueCoating*> CoatingCatalogue::search(const std::string& query,
                                                              const std::string& vendor,
                                                              const std::string& tag) const {
    const std::string q = lower(query), v = lower(vendor), t = lower(tag);
    std::vector<const CatalogueCoating*> out;
    for (const auto& c : items_) {
        if (!v.empty() && lower(c.vendor) != v) continue;
        if (!t.empty() && std::none_of(c.tags.begin(), c.tags.end(),
                                       [&](const std::string& x) { return lower(x) == t; }))
            continue;
        if (!q.empty()) {
            std::string hay = c.key + " " + c.displayName + " " + c.description;
            for (const auto& x : c.tags) hay += " " + x;
            if (!contains(hay, q)) continue;
        }
        out.push_back(&c);
    }
    return out;
}

}  // namespace gl::design
