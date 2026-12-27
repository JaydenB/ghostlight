#include "gl/design/coating_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <sstream>

namespace gl::design {

namespace {

double clamp01(double v) {
    return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : 0.0;
}

std::string modelOf(const Json& c) {
    return c.is_object() ? c.value("model", std::string("simple")) : std::string("simple");
}

double num(const Json& j, const char* key, double fallback) {
    const auto it = j.find(key);
    return it != j.end() && it->is_number() ? it->get<double>() : fallback;
}

bool parseNumber(std::string s, double& out) {
    const auto a = s.find_first_not_of(" \t\r\"");
    const auto b = s.find_last_not_of(" \t\r\"");
    if (a == std::string::npos) return false;
    s = s.substr(a, b - a + 1);
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end && *end == '\0' && std::isfinite(out);
}

std::vector<std::vector<std::string>> csvRows(const std::string& text) {
    std::vector<std::vector<std::string>> rows;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> cells;
        std::string cell;
        std::istringstream ls(line);
        while (std::getline(ls, cell, ',')) cells.push_back(cell);
        if (!line.empty() && line.back() == ',') cells.emplace_back();
        bool blank = true;
        for (const auto& c : cells)
            if (c.find_first_not_of(" \t\r") != std::string::npos) blank = false;
        if (!blank) rows.push_back(std::move(cells));
    }
    return rows;
}

Json withRange(Json c, bool discardOutside) {
    if (discardOutside) c["out_of_range"] = "discard";
    return c;
}

}  // namespace

CoatingUi coatingUiOf(const Json& coating) {
    const std::string m = modelOf(coating);
    if (m == "artist") return CoatingUi::Artist;
    if (m == "spectral") return CoatingUi::Spectral;
    if (m == "angular") return CoatingUi::Angular;
    if (m == "spectral_angular") return CoatingUi::SpectralAngular;
    if (m == "layers") return CoatingUi::LayerStack;
    if (m == "attenuator_gaussian") return CoatingUi::Attenuator;
    return CoatingUi::Simple;
}

const char* coatingUiLabel(CoatingUi ui) {
    switch (ui) {
        case CoatingUi::Simple:
            return "Simple (AR)";
        case CoatingUi::Artist:
            return "Artist";
        case CoatingUi::Spectral:
            return "Spectral";
        case CoatingUi::Angular:
            return "Angular";
        case CoatingUi::SpectralAngular:
            return "Spectral x Angular";
        case CoatingUi::LayerStack:
            return "Layer stack";
        case CoatingUi::Attenuator:
            return "Attenuator";
    }
    return "";
}

Json seedCoating(CoatingUi ui, double clearRadius) {
    switch (ui) {
        case CoatingUi::Simple:
            return {{"type", "coating"}, {"model", "simple"}, {"ar_layers", 1}};
        case CoatingUi::Artist:
            return artistCoating({1.0, 1.0, 1.0}, 0.04);
        case CoatingUi::Spectral:
            return tableCoating(ui, {{400.0, 0.02}, {700.0, 0.02}}, false);
        case CoatingUi::Angular:
            return tableCoating(ui, {{0.0, 0.02}, {80.0, 0.10}}, false, 1.0);
        case CoatingUi::SpectralAngular:
            return gridCoating({{400.0, 700.0}, {0.0, 80.0}, {{0.02, 0.10}, {0.02, 0.10}}}, false,
                               1.0);
        case CoatingUi::LayerStack: {
            const auto& mgf2 = thinFilmMaterials().front();
            return layersCoating({{mgf2.first, 550.0 / (4.0 * 1.38), mgf2.second}});
        }
        case CoatingUi::Attenuator: {
            Attenuator a;
            a.sigma = std::max(clearRadius * 0.5, 1.0);
            return attenuatorCoating(a);
        }
    }
    return nullptr;
}

std::string coatingCellText(const Json& c) {
    const CoatingUi ui = coatingUiOf(c);
    if (ui == CoatingUi::Simple) {
        const int n = c.is_object() ? c.value("ar_layers", 0) : 0;
        if (n <= 0) return "Uncoated";
        return "AR, " + std::to_string(n) + (n == 1 ? " layer" : " layers");
    }
    if (ui == CoatingUi::Artist) return "Artist";
    return std::string(coatingUiLabel(ui)) + " (" + coatingSummary(c) + ")";
}

std::string coatingSummary(const Json& c) {
    char buf[64];
    switch (coatingUiOf(c)) {
        case CoatingUi::Spectral:
            std::snprintf(buf, sizeof buf, "%zu-pt \xCE\xBB table", tableRows(c).size());
            return buf;
        case CoatingUi::Angular:
            std::snprintf(buf, sizeof buf, "%zu-pt angle table", tableRows(c).size());
            return buf;
        case CoatingUi::SpectralAngular: {
            const Grid g = gridOf(c);
            std::snprintf(buf, sizeof buf, "%zux%zu table", g.wavelengthsNm.size(),
                          g.anglesDeg.size());
            return buf;
        }
        case CoatingUi::LayerStack: {
            const size_t n = layersOf(c).size();
            std::snprintf(buf, sizeof buf, "%zu layer%s", n, n == 1 ? "" : "s");
            return buf;
        }
        case CoatingUi::Attenuator:
            std::snprintf(buf, sizeof buf, "\xCF\x83=%.1f", attenuatorOf(c).sigma);
            return buf;
        default:
            return {};
    }
}

std::vector<TableRow> tableRows(const Json& c) {
    std::vector<TableRow> rows;
    if (!c.is_object()) return rows;
    const char* key = coatingUiOf(c) == CoatingUi::Angular ? "angle_deg" : "lambda_nm";
    for (const auto& d : c.value("data", Json::array()))
        if (d.is_object()) rows.push_back({num(d, key, 0.0), num(d, "r", 0.0)});
    return rows;
}

Json tableCoating(CoatingUi ui, std::vector<TableRow> rows, bool discardOutside,
                  double angleRefIor) {
    rows.erase(std::remove_if(rows.begin(), rows.end(),
                              [](const TableRow& r) { return !std::isfinite(r.key); }),
               rows.end());
    if (rows.empty()) return nullptr;
    std::stable_sort(rows.begin(), rows.end(),
                     [](const TableRow& a, const TableRow& b) { return a.key < b.key; });
    const bool angular = ui == CoatingUi::Angular;
    Json data = Json::array();
    for (const auto& r : rows)
        data.push_back(
            {{angular ? "angle_deg" : "lambda_nm", angular ? std::clamp(r.key, 0.0, 90.0) : r.key},
             {"r", clamp01(r.r)}});
    Json c = {{"type", "coating"}, {"model", angular ? "angular" : "spectral"}};
    c = withRange(std::move(c), discardOutside);
    if (angular) c["angle_ref_ior"] = angleRefIor > 0.0 ? angleRefIor : 1.0;
    c["data"] = std::move(data);
    return c;
}

Grid gridOf(const Json& c) {
    Grid g;
    if (!c.is_object()) return g;
    for (const auto& v : c.value("wavelengths_nm", Json::array()))
        if (v.is_number()) g.wavelengthsNm.push_back(v.get<double>());
    for (const auto& v : c.value("angles_deg", Json::array()))
        if (v.is_number()) g.anglesDeg.push_back(v.get<double>());
    for (const auto& row : c.value("r", Json::array())) {
        std::vector<double> rr;
        if (row.is_array())
            for (const auto& v : row) rr.push_back(v.is_number() ? v.get<double>() : 0.0);
        g.r.push_back(std::move(rr));
    }
    return g;
}

Json gridCoating(Grid g, bool discardOutside, double angleRefIor) {
    if (g.wavelengthsNm.empty() || g.anglesDeg.empty()) return nullptr;
    std::vector<size_t> wi(g.wavelengthsNm.size()), ai(g.anglesDeg.size());
    std::iota(wi.begin(), wi.end(), 0);
    std::iota(ai.begin(), ai.end(), 0);
    std::stable_sort(wi.begin(), wi.end(),
                     [&](size_t a, size_t b) { return g.wavelengthsNm[a] < g.wavelengthsNm[b]; });
    std::stable_sort(ai.begin(), ai.end(),
                     [&](size_t a, size_t b) { return g.anglesDeg[a] < g.anglesDeg[b]; });
    Json wl = Json::array(), ang = Json::array(), r = Json::array();
    for (size_t i : wi) wl.push_back(g.wavelengthsNm[i]);
    for (size_t j : ai) ang.push_back(std::clamp(g.anglesDeg[j], 0.0, 90.0));
    for (size_t i : wi) {
        Json row = Json::array();
        for (size_t j : ai)
            row.push_back(i < g.r.size() && j < g.r[i].size() ? clamp01(g.r[i][j]) : 0.0);
        r.push_back(std::move(row));
    }
    Json c = {{"type", "coating"}, {"model", "spectral_angular"}};
    c = withRange(std::move(c), discardOutside);
    c["angle_ref_ior"] = angleRefIor > 0.0 ? angleRefIor : 1.0;
    c["wavelengths_nm"] = std::move(wl);
    c["angles_deg"] = std::move(ang);
    c["r"] = std::move(r);
    return c;
}

std::vector<TableRow> parseTableCsv(const std::string& text) {
    std::vector<TableRow> rows;
    for (const auto& cells : csvRows(text)) {
        double k, r;
        if (cells.size() >= 2 && parseNumber(cells[0], k) && parseNumber(cells[1], r))
            rows.push_back({k, r});
    }
    return rows;
}

std::optional<Grid> parseGridCsv(const std::string& text) {
    const auto rows = csvRows(text);
    if (rows.size() < 2) return std::nullopt;
    Grid g;
    for (size_t j = 1; j < rows[0].size(); ++j) {
        double a;
        if (parseNumber(rows[0][j], a)) g.anglesDeg.push_back(a);
    }
    for (size_t i = 1; i < rows.size(); ++i) {
        double w;
        if (rows[i].empty() || !parseNumber(rows[i][0], w)) continue;
        g.wavelengthsNm.push_back(w);
        std::vector<double> rr;
        for (size_t j = 1; j <= g.anglesDeg.size(); ++j) {
            double v = 0.0;
            if (j < rows[i].size()) parseNumber(rows[i][j], v);
            rr.push_back(v);
        }
        g.r.push_back(std::move(rr));
    }
    if (g.wavelengthsNm.empty() || g.anglesDeg.empty()) return std::nullopt;
    return g;
}

const std::vector<std::pair<std::string, std::vector<NkSample>>>& thinFilmMaterials() {
    static const std::vector<std::pair<std::string, std::vector<NkSample>>> list = {
        {"MgF2", {{0.40, 1.384, 0.0}, {0.55, 1.380, 0.0}, {0.70, 1.377, 0.0}}},
        {"SiO2", {{0.40, 1.470, 0.0}, {0.55, 1.460, 0.0}, {0.70, 1.455, 0.0}}},
        {"Al2O3", {{0.40, 1.680, 0.0}, {0.55, 1.660, 0.0}, {0.70, 1.650, 0.0}}},
        {"ZrO2", {{0.40, 2.150, 0.0}, {0.55, 2.100, 0.0}, {0.70, 2.060, 0.0}}},
        {"Ta2O5", {{0.40, 2.160, 0.0}, {0.55, 2.100, 0.0}, {0.70, 2.070, 0.0}}},
        {"TiO2", {{0.40, 2.550, 0.0}, {0.55, 2.400, 0.0}, {0.70, 2.320, 0.0}}},
    };
    return list;
}

std::vector<Layer> layersOf(const Json& c) {
    std::vector<Layer> out;
    if (!c.is_object()) return out;
    for (const auto& l : c.value("layers", Json::array())) {
        if (!l.is_object()) continue;
        Layer layer;
        layer.material = l.value("material", std::string());
        layer.thicknessNm = num(l, "thickness_nm", 0.0);
        for (const auto& s : l.value("nk_table", Json::array()))
            if (s.is_object())
                layer.nk.push_back({num(s, "lambda_um", 0.55), num(s, "n", 1.0), num(s, "k", 0.0)});
        out.push_back(std::move(layer));
    }
    return out;
}

Json layersCoating(const std::vector<Layer>& layers) {
    Json list = Json::array();
    for (const auto& l : layers) {
        if (!(l.thicknessNm > 0.0) || l.nk.empty()) continue;
        Json nk = Json::array();
        for (const auto& s : l.nk)
            nk.push_back({{"lambda_um", s.lambdaUm}, {"n", s.n}, {"k", std::max(0.0, s.k)}});
        Json layer = Json::object();
        if (!l.material.empty()) layer["material"] = l.material;
        layer["thickness_nm"] = l.thicknessNm;
        layer["nk_table"] = std::move(nk);
        list.push_back(std::move(layer));
    }
    if (list.empty()) return nullptr;
    return {{"type", "coating"}, {"model", "layers"}, {"layers", std::move(list)}};
}

std::array<double, 3> tintOf(const Json& c) {
    std::array<double, 3> t{1.0, 1.0, 1.0};
    if (!c.is_object()) return t;
    const auto it = c.find("tint");
    if (it != c.end() && it->is_array())
        for (size_t i = 0; i < 3 && i < it->size(); ++i)
            if ((*it)[i].is_number()) t[i] = (*it)[i].get<double>();
    return t;
}

double strengthOf(const Json& c) {
    return c.is_object() ? num(c, "strength", 0.04) : 0.04;
}

Json artistCoating(std::array<double, 3> tint, double strength) {
    return {{"type", "coating"},
            {"model", "artist"},
            {"tint", {clamp01(tint[0]), clamp01(tint[1]), clamp01(tint[2])}},
            {"strength", clamp01(strength)}};
}

Attenuator attenuatorOf(const Json& c) {
    Attenuator a;
    if (!c.is_object()) return a;
    a.sigma = num(c, "sigma", a.sigma);
    a.background = num(c, "attenuation_background", 0.0);
    a.peak = num(c, "attenuation_peak", 0.0);
    a.decenterX = num(c, "decenter_x", 0.0);
    a.decenterY = num(c, "decenter_y", 0.0);
    return a;
}

Json attenuatorCoating(const Attenuator& a) {
    return {{"type", "coating"},
            {"model", "attenuator_gaussian"},
            {"sigma", a.sigma > 0.0 ? a.sigma : 1.0},
            {"attenuation_background", std::max(0.0, a.background)},
            {"attenuation_peak", std::max(0.0, a.peak)},
            {"decenter_x", a.decenterX},
            {"decenter_y", a.decenterY}};
}

}  // namespace gl::design
