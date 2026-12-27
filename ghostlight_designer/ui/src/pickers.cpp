#include "gl/ui/pickers.h"

#include "gl/design/coating_model.h"
#include "gl/ui/file_dialog.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace gl::ui {

namespace {

std::string readText(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// --- Glass picker state (one picker open at a time) ---
char g_glassQuery[64] = {};
std::string g_glassVendor;

}  // namespace

std::optional<std::string> glassPicker(const char* id, const design::MaterialCatalogue& catalogue,
                                       const std::string& currentKey) {
    std::optional<std::string> chosen;
    const float em = ImGui::GetFontSize();
    ImGui::SetNextWindowSize(ImVec2(34 * em, 26 * em), ImGuiCond_Appearing);
    if (!ImGui::BeginPopup(id, ImGuiWindowFlags_NoSavedSettings)) return chosen;
    if (ImGui::IsWindowAppearing()) {
        g_glassQuery[0] = '\0';
        const auto* cur = catalogue.resolve(currentKey);
        g_glassVendor = cur ? cur->vendor : std::string();
        ImGui::SetKeyboardFocusHere();
    }
    ImGui::SetNextItemWidth(14 * em);
    ImGui::InputTextWithHint("##search", "Search glass", g_glassQuery, sizeof g_glassQuery);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(9 * em);
    if (ImGui::BeginCombo("##vendor",
                          g_glassVendor.empty() ? "All vendors" : g_glassVendor.c_str())) {
        if (ImGui::Selectable("All vendors", g_glassVendor.empty())) g_glassVendor.clear();
        for (const auto& v : catalogue.vendors())
            if (ImGui::Selectable(v.c_str(), v == g_glassVendor)) g_glassVendor = v;
        ImGui::EndCombo();
    }
    const auto list = catalogue.search(g_glassQuery, g_glassVendor);
    ImGui::SameLine();
    ImGui::TextDisabled("%zu glasses", list.size());

    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                                  ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("glasses", 4, flags, ImVec2(0, -ImGui::GetFrameHeightWithSpacing()))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Glass", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Vendor", ImGuiTableColumnFlags_WidthFixed, 5 * em);
        ImGui::TableSetupColumn("nd", ImGuiTableColumnFlags_WidthFixed, 4.5f * em);
        ImGui::TableSetupColumn("Vd", ImGuiTableColumnFlags_WidthFixed, 4 * em);
        ImGui::TableHeadersRow();
        ImGuiListClipper clip;
        clip.Begin(static_cast<int>(list.size()));
        while (clip.Step()) {
            for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
                const auto* m = list[i];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::PushID(m->key.c_str());
                if (ImGui::Selectable(m->displayName.c_str(), m->key == currentKey,
                                      ImGuiSelectableFlags_SpanAllColumns)) {
                    chosen = m->key;
                    ImGui::CloseCurrentPopup();
                }
                if (!m->description.empty() || !m->comments.empty())
                    ImGui::SetItemTooltip(
                        "%s", (m->description.empty() ? m->comments : m->description).c_str());
                ImGui::PopID();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(m->vendor.c_str());
                ImGui::TableNextColumn();
                if (m->nd) ImGui::Text("%.4f", *m->nd);
                ImGui::TableNextColumn();
                if (m->vd) ImGui::Text("%.2f", *m->vd);
            }
        }
        ImGui::EndTable();
    }
    // Esc closes the picker even while the search box has the keyboard.
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return chosen;
}

std::optional<design::StructuralEdit> glassDesignerCombo(const char* id,
                                                         const design::GlassInfo& glass,
                                                         const design::MaterialCatalogue& catalogue,
                                                         const std::string& element, int index) {
    std::optional<design::StructuralEdit> edit;
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (!ImGui::BeginCombo(id, glass.air ? "air" : glass.vendor.c_str())) return edit;
    for (const auto& v : catalogue.vendors()) {
        if (!ImGui::Selectable(v.c_str(), v == glass.vendor) || v == glass.vendor) continue;
        const auto list = catalogue.search({}, v);
        if (!list.empty())
            edit =
                design::SetMaterial{element, index, list.front()->key, list.front()->lensEntry()};
    }
    if (ImGui::Selectable(design::kCustomDesigner, glass.custom) && !glass.custom) {
        const double nd = glass.nd && !glass.air ? *glass.nd : design::kDefaultCustomNd;
        const double vd = glass.vd ? *glass.vd : design::kDefaultCustomVd;
        const std::string key = design::newCustomGlassKey();
        edit = design::SetMaterial{element, index, key, design::abbeGlass(key, nd, vd)};
    }
    ImGui::EndCombo();
    return edit;
}

design::StructuralEdit customGlassEdit(const std::string& element, int index,
                                       const std::string& key, double nd, double vd) {
    return design::SetMaterial{element, index, key, design::abbeGlass(key, nd, vd)};
}

// --- Coating editor ---

namespace {

// The popup edits typed values and builds the JSON on OK.
struct CoatingDraft {
    design::CoatingUi ui = design::CoatingUi::Simple;
    int arLayers = 0;
    float tint[3] = {1, 1, 1};
    double strength = 0.04;
    std::vector<design::TableRow> rows;
    design::Grid grid;
    std::vector<design::Layer> layers;
    design::Attenuator att;
    bool discard = false;
    double refIor = 1.0;
    std::string message;

    void load(const design::Json& c) {
        ui = design::coatingUiOf(c);
        arLayers = c.is_object() ? c.value("ar_layers", 0) : 0;
        const auto t = design::tintOf(c);
        for (int i = 0; i < 3; ++i) tint[i] = static_cast<float>(t[i]);
        strength = design::strengthOf(c);
        rows = design::tableRows(c);
        grid = design::gridOf(c);
        layers = design::layersOf(c);
        att = design::attenuatorOf(c);
        discard = c.is_object() && c.value("out_of_range", std::string()) == "discard";
        refIor = c.is_object() ? c.value("angle_ref_ior", 1.0) : 1.0;
        message.clear();
    }

    design::Json build() const {
        using design::CoatingUi;
        switch (ui) {
            case CoatingUi::Simple:
                return {{"type", "coating"},
                        {"model", "simple"},
                        {"ar_layers", std::clamp(arLayers, 0, design::kMaxArLayers)}};
            case CoatingUi::Artist:
                return design::artistCoating({tint[0], tint[1], tint[2]}, strength);
            case CoatingUi::Spectral:
            case CoatingUi::Angular:
                return design::tableCoating(ui, rows, discard, refIor);
            case CoatingUi::SpectralAngular:
                return design::gridCoating(grid, discard, refIor);
            case CoatingUi::LayerStack:
                return design::layersCoating(layers);
            case CoatingUi::Attenuator:
                return design::attenuatorCoating(att);
        }
        return nullptr;
    }
};

CoatingDraft g_draft;

void tableEditor(CoatingDraft& d) {
    const bool angular = d.ui == design::CoatingUi::Angular;
    const float em = ImGui::GetFontSize();
    ImGui::TextUnformatted("Reflectance table (straight lines between rows):");
    int remove = -1;
    if (ImGui::BeginTable(
            "rows", 3,
            ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_BordersInnerV,
            ImVec2(0, 12 * em))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn(angular ? "Angle (deg)" : "Wavelength (nm)");
        ImGui::TableSetupColumn("Reflectance (0-1)");
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 2 * em);
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < d.rows.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::InputDouble("##k", &d.rows[i].key, 0, 0, "%g");
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::InputDouble("##r", &d.rows[i].r, 0, 0, "%g");
            ImGui::TableNextColumn();
            if (ImGui::SmallButton("x")) remove = static_cast<int>(i);
            ImGui::SetItemTooltip("Remove this row");
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (remove >= 0) d.rows.erase(d.rows.begin() + remove);
    if (ImGui::Button("Add row"))
        d.rows.push_back({d.rows.empty() ? (angular ? 0.0 : 400.0) : d.rows.back().key, 0.0});
    ImGui::SameLine();
    if (ImGui::Button("Import CSV...")) {
        if (auto p = openFileDialog("CSV (key, r per row)", "csv")) {
            auto rows = design::parseTableCsv(readText(*p));
            if (rows.empty())
                d.message = "No rows of two numbers in that file.";
            else
                d.rows = std::move(rows);
        }
    }
    ImGui::Checkbox("Discard rays outside the table range", &d.discard);
    if (angular) {
        ImGui::SetNextItemWidth(8 * em);
        ImGui::InputDouble("Angle reference index", &d.refIor, 0.01, 0.1, "%.4f");
        d.refIor = std::clamp(d.refIor, 0.1, 5.0);
    }
}

void gridEditor(CoatingDraft& d) {
    auto& g = d.grid;
    const float em = ImGui::GetFontSize();
    ImGui::TextUnformatted("Rows: wavelength (nm). Columns: angle (deg). Cells: reflectance 0-1.");
    for (auto& row : g.r) row.resize(g.anglesDeg.size(), 0.0);
    g.r.resize(g.wavelengthsNm.size(), std::vector<double>(g.anglesDeg.size(), 0.02));
    const int cols = static_cast<int>(g.anglesDeg.size()) + 1;
    if (cols < 64 && ImGui::BeginTable("grid", cols,
                                       ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY |
                                           ImGuiTableFlags_BordersInner,
                                       ImVec2(0, 12 * em))) {
        for (int c = 0; c < cols; ++c)
            ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 4.5f * em);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextDisabled("nm \\ deg");
        for (size_t j = 0; j < g.anglesDeg.size(); ++j) {
            ImGui::TableNextColumn();
            ImGui::PushID(static_cast<int>(1000 + j));
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::InputDouble("##a", &g.anglesDeg[j], 0, 0, "%g");
            ImGui::PopID();
        }
        for (size_t i = 0; i < g.wavelengthsNm.size(); ++i) {
            ImGui::TableNextRow();
            ImGui::PushID(static_cast<int>(i));
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::InputDouble("##w", &g.wavelengthsNm[i], 0, 0, "%g");
            for (size_t j = 0; j < g.anglesDeg.size(); ++j) {
                ImGui::TableNextColumn();
                ImGui::PushID(static_cast<int>(j));
                ImGui::SetNextItemWidth(-FLT_MIN);
                ImGui::InputDouble("##r", &g.r[i][j], 0, 0, "%g");
                ImGui::PopID();
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (ImGui::Button("Add wavelength")) {
        g.wavelengthsNm.push_back(g.wavelengthsNm.empty() ? 400.0 : g.wavelengthsNm.back() + 50.0);
        g.r.push_back(g.r.empty() ? std::vector<double>(g.anglesDeg.size(), 0.02) : g.r.back());
    }
    ImGui::SameLine();
    if (ImGui::Button("Add angle")) {
        g.anglesDeg.push_back(g.anglesDeg.empty() ? 0.0
                                                  : std::min(90.0, g.anglesDeg.back() + 10.0));
        for (auto& row : g.r) row.push_back(row.empty() ? 0.02 : row.back());
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove last wavelength") && g.wavelengthsNm.size() > 1) {
        g.wavelengthsNm.pop_back();
        g.r.pop_back();
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove last angle") && g.anglesDeg.size() > 1) {
        g.anglesDeg.pop_back();
        for (auto& row : g.r) row.pop_back();
    }
    if (ImGui::Button("Import CSV...")) {
        if (auto p = openFileDialog("CSV grid", "csv")) {
            if (auto grid = design::parseGridCsv(readText(*p)))
                g = std::move(*grid);
            else
                d.message = "Could not read a grid: first row angles, then one row per wavelength.";
        }
    }
    ImGui::Checkbox("Discard rays outside the table range", &d.discard);
    ImGui::SetNextItemWidth(8 * em);
    ImGui::InputDouble("Angle reference index", &d.refIor, 0.01, 0.1, "%.4f");
    d.refIor = std::clamp(d.refIor, 0.1, 5.0);
}

void layerEditor(CoatingDraft& d) {
    const float em = ImGui::GetFontSize();
    const auto& films = design::thinFilmMaterials();
    ImGui::TextUnformatted("Layers, outer medium first (the lens glass is underneath):");
    int remove = -1;
    if (ImGui::BeginTable("layers", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
        ImGui::TableSetupColumn("Material");
        ImGui::TableSetupColumn("Thickness (nm)");
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 2 * em);
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < d.layers.size(); ++i) {
            auto& l = d.layers[i];
            ImGui::PushID(static_cast<int>(i));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::BeginCombo("##m", l.material.empty() ? "(unnamed)" : l.material.c_str())) {
                for (const auto& [name, nk] : films)
                    if (ImGui::Selectable(name.c_str(), name == l.material)) {
                        l.material = name;
                        l.nk = nk;
                    }
                ImGui::EndCombo();
            }
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::InputDouble("##t", &l.thicknessNm, 1.0, 10.0, "%.2f");
            ImGui::TableNextColumn();
            if (ImGui::SmallButton("x")) remove = static_cast<int>(i);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (remove >= 0) d.layers.erase(d.layers.begin() + remove);
    if (ImGui::Button("Add layer"))
        d.layers.push_back({films.front().first, 99.6, films.front().second});
}

}  // namespace

std::optional<design::Json> coatingEditor(const char* id, const design::Json& current,
                                          const design::CoatingCatalogue& presets,
                                          double clearRadius) {
    using design::CoatingUi;
    std::optional<design::Json> result;
    const float em = ImGui::GetFontSize();
    ImGui::SetNextWindowSize(ImVec2(30 * em, 0), ImGuiCond_Appearing);
    if (!ImGui::BeginPopupModal(id, nullptr, ImGuiWindowFlags_NoSavedSettings)) return result;
    CoatingDraft& d = g_draft;
    if (ImGui::IsWindowAppearing()) d.load(current);

    ImGui::SetNextItemWidth(14 * em);
    if (ImGui::BeginCombo("Preset", "Apply a preset...")) {
        for (const auto& p : presets.all()) {
            if (ImGui::Selectable(p.displayName.c_str())) d.load(p.payload);
            if (!p.description.empty()) ImGui::SetItemTooltip("%s", p.description.c_str());
        }
        ImGui::EndCombo();
    }
    ImGui::SetNextItemWidth(14 * em);
    if (ImGui::BeginCombo("Model", design::coatingUiLabel(d.ui))) {
        for (CoatingUi ui : design::kCoatingUis)
            if (ImGui::Selectable(design::coatingUiLabel(ui), ui == d.ui) && ui != d.ui)
                d.load(design::seedCoating(ui, clearRadius));
        ImGui::EndCombo();
    }
    ImGui::Separator();
    switch (d.ui) {
        case CoatingUi::Simple:
            ImGui::SetNextItemWidth(10 * em);
            ImGui::SliderInt("AR layers", &d.arLayers, 0, design::kMaxArLayers);
            ImGui::SetItemTooltip("0 is bare glass, 1 a single MgF2 layer, more is a multi-coat");
            break;
        case CoatingUi::Artist:
            ImGui::ColorEdit3("Tint", d.tint, ImGuiColorEditFlags_Float);
            ImGui::SetNextItemWidth(10 * em);
            ImGui::DragScalar("Strength", ImGuiDataType_Double, &d.strength, 0.001f, nullptr,
                              nullptr, "%.4f");
            d.strength = std::clamp(d.strength, 0.0, 1.0);
            ImGui::SetItemTooltip(
                "Peak reflectance: about 0.04 is bare glass, 0.005-0.02 a good coating");
            break;
        case CoatingUi::Spectral:
        case CoatingUi::Angular:
            tableEditor(d);
            break;
        case CoatingUi::SpectralAngular:
            gridEditor(d);
            break;
        case CoatingUi::LayerStack:
            layerEditor(d);
            break;
        case CoatingUi::Attenuator: {
            ImGui::SetNextItemWidth(10 * em);
            ImGui::InputDouble("Width, sigma (mm)", &d.att.sigma, 0.1, 1.0, "%.2f");
            ImGui::SetNextItemWidth(10 * em);
            ImGui::InputDouble("Background", &d.att.background, 0.01, 0.1, "%.3f");
            ImGui::SetNextItemWidth(10 * em);
            ImGui::InputDouble("Peak", &d.att.peak, 0.01, 0.1, "%.3f");
            ImGui::SetNextItemWidth(10 * em);
            ImGui::InputDouble("Shift X (mm)", &d.att.decenterX, 0.1, 1.0, "%.2f");
            ImGui::SetNextItemWidth(10 * em);
            ImGui::InputDouble("Shift Y (mm)", &d.att.decenterY, 0.1, 1.0, "%.2f");
            break;
        }
    }
    if (!d.message.empty())
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.3f, 1.0f), "%s", d.message.c_str());
    ImGui::Separator();
    if (ImGui::Button("OK", ImVec2(6 * em, 0))) {
        design::Json built = d.build();
        if (built.is_null()) {
            d.message = "Add at least one row or layer first.";
        } else {
            result = std::move(built);
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(6 * em, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape))
        ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return result;
}

}  // namespace gl::ui
