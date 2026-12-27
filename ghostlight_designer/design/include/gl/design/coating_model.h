#pragma once

// Coating models as the editor offers them, ported from the old Designer's
// coating row and dialogs (row_schemas.py, coating_dialogs.py): the same
// seven choices, the same starting values, the same table rules (sorted,
// reflectance clamped to 0..1) and the same CSV layouts. Everything here
// builds the coating modifier JSON a surface stores.

#include "gl/design/lens_json.h"

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gl::design {

enum class CoatingUi { Simple, Artist, Spectral, Angular, SpectralAngular, LayerStack, Attenuator };
inline constexpr CoatingUi kCoatingUis[] = {
    CoatingUi::Simple,          CoatingUi::Artist,     CoatingUi::Spectral,  CoatingUi::Angular,
    CoatingUi::SpectralAngular, CoatingUi::LayerStack, CoatingUi::Attenuator};
inline constexpr int kMaxArLayers = 8;

// The model of a surface's coating modifier. No coating reads as Simple
// (with 0 AR layers: bare glass).
CoatingUi coatingUiOf(const Json& coating);
const char* coatingUiLabel(CoatingUi ui);
// A fresh coating of that model with the old Designer's starting values.
// The attenuator's width starts at half the clear radius (at least 1 mm).
Json seedCoating(CoatingUi ui, double clearRadius);
// One line for a coating cell: "Uncoated", "AR, 2 layers", "Artist",
// "Layer stack (3 layers)".
std::string coatingCellText(const Json& coating);
// Short text for the Data cell: "7-pt λ table", "3x3 table", "2 layers", "σ=5.0".
std::string coatingSummary(const Json& coating);

// --- Tables ---

struct TableRow {
    double key = 0.0;  // wavelength nm (spectral) or angle deg (angular)
    double r = 0.0;    // reflectance 0..1
};
std::vector<TableRow> tableRows(const Json& coating);  // spectral or angular
// Rows sorted by key, reflectance clamped. Empty rows -> null (refused).
Json tableCoating(CoatingUi ui, std::vector<TableRow> rows, bool discardOutside,
                  double angleRefIor = 1.0);

struct Grid {
    std::vector<double> wavelengthsNm;
    std::vector<double> anglesDeg;
    std::vector<std::vector<double>> r;  // r[wavelength][angle]
};
Grid gridOf(const Json& coating);
// Both axes sorted, reflectance clamped, missing cells 0. Empty -> null.
Json gridCoating(Grid grid, bool discardOutside, double angleRefIor = 1.0);

// CSV as the old dialogs read it. Tables: one "key, r" pair per row; rows
// that aren't two numbers are skipped. Grids: first row angles (first cell
// blank), then one row per wavelength.
std::vector<TableRow> parseTableCsv(const std::string& text);
std::optional<Grid> parseGridCsv(const std::string& text);

// --- Layer stacks ---

struct NkSample {
    double lambdaUm = 0.55;
    double n = 1.38;
    double k = 0.0;
};
struct Layer {
    std::string material;
    double thicknessNm = 100.0;
    std::vector<NkSample> nk;
};
// The six thin-film materials the old editor offered (MgF2, SiO2, Al2O3,
// ZrO2, Ta2O5, TiO2), with flat n,k across the visible.
const std::vector<std::pair<std::string, std::vector<NkSample>>>& thinFilmMaterials();
std::vector<Layer> layersOf(const Json& coating);
// Layers with no thickness are dropped. None left -> null.
Json layersCoating(const std::vector<Layer>& layers);

// --- Artist and attenuator ---

std::array<double, 3> tintOf(const Json& coating);
double strengthOf(const Json& coating);
// Tint and strength clamped to 0..1, as the schema requires.
Json artistCoating(std::array<double, 3> tint, double strength);

struct Attenuator {
    double sigma = 5.0;
    double background = 0.2;
    double peak = 0.8;
    double decenterX = 0.0;
    double decenterY = 0.0;
};
Attenuator attenuatorOf(const Json& coating);
Json attenuatorCoating(const Attenuator& a);

}  // namespace gl::design
