// parameters.jsonc and the code agree: every setting has a field and a sane
// declaration, the structs start at the file's defaults, and saving, loading
// and range-limiting go through the registry.
#include <doctest/doctest.h>

#include "ghostlight/settings/settings_json.h"

#include <set>

using namespace ghostlight::settings;

namespace {

// Every setting the layout draws, widget and inline rows included.
std::vector<const Param*> drawn() {
    std::vector<const Param*> out;
    for (const auto& tab : registry().tabs)
        for (const auto& sec : tab.sections)
            for (const auto& row : sec.rows) {
                if (row.param) out.push_back(row.param);
                for (const Param* p : row.params) out.push_back(p);
            }
    return out;
}

}  // namespace

TEST_CASE("parameters.jsonc loads and matches the code") {
    REQUIRE_NOTHROW(registry());
    CHECK(registry().params.size() == 45);
    CHECK(registry().find("render.veil_spread") != nullptr);
    CHECK(registry().find("render.no_such_thing") == nullptr);
}

TEST_CASE("Every setting is drawn exactly once") {
    const auto rows = drawn();
    std::set<std::string> seen;
    for (const Param* p : rows) CHECK_MESSAGE(seen.insert(p->id).second, p->id, " is drawn twice");
    CHECK(rows.size() == registry().params.size());
}

TEST_CASE("Each declaration is usable: a label, sane limits, the slider inside them") {
    for (const Param& p : registry().params) {
        CAPTURE(p.id);
        CHECK_FALSE(p.label.empty());
        if (!p.hasLimits) continue;
        CHECK(p.min <= p.max);
        CHECK(p.sliderMin >= p.min);
        CHECK(p.sliderMax <= p.max);
    }
}

TEST_CASE("The structs start at parameters.jsonc's defaults") {
    const Settings s;
    for (const Param& p : registry().params) {
        CAPTURE(p.id);
        // Stored as float, so compare as float.
        const Json have = p.get(s);
        const Json& want = p.defaultValue;
        if (want.is_number_float()) {
            CHECK(have.get<float>() == want.get<float>());
        } else if (want.is_object() || want.is_array()) {
            for (auto it = want.begin(); it != want.end(); ++it) {
                const Json& h = want.is_object() ? have.at(it.key()) : have.at(static_cast<std::size_t>(it - want.begin()));
                if (it->is_number()) CHECK(h.get<float>() == it->get<float>());
                else CHECK(h == *it);
            }
        } else {
            CHECK(have == want);
        }
    }
}

TEST_CASE("Range rules: limits, zero-or-at-least, options") {
    Settings s;
    REQUIRE(setSetting(s, "lens.shape.blades", 1));
    CHECK(s.lens.shape.blades == 3);
    REQUIRE(setSetting(s, "lens.shape.blades", 0));
    CHECK(s.lens.shape.blades == 0);
    REQUIRE(setSetting(s, "render.starburst_grid", 3000));
    CHECK(s.render.starburstGrid == 2048);
    REQUIRE(setSetting(s, "render.quality.width", 10));
    CHECK(s.render.quality.width == 64);
    REQUIRE(setSetting(s, "render.veil_falloff", 9.0));
    CHECK(s.render.veilFalloff == 3.0f);
    REQUIRE(setSetting(s, "render.colour", {-1.0, 0.5, 500.0}));
    CHECK(s.render.colour == Colour{0.0f, 0.5f, 100.0f});
}

TEST_CASE("Conditions follow the settings") {
    const Param* spread = registry().find("render.gate_groove_aniso");
    const Param* width = registry().find("render.source.width_deg");
    REQUIRE(spread);
    REQUIRE(width);
    Settings s;
    CHECK(holds(spread->enabledWhen, s));
    s.render.gateLobe = GateLobeChoice::CauchyIso;
    CHECK_FALSE(holds(spread->enabledWhen, s));

    CHECK_FALSE(holds(width->visibleWhen, s));  // a point has no size
    s.render.source.shape = SourceShape::Rect;
    CHECK(holds(width->visibleWhen, s));
    CHECK(width->labelFor(s) == "width (deg)");
    s.render.source.shape = SourceShape::Circle;
    CHECK(width->labelFor(s) == "light size (deg)");
}

TEST_CASE("Choices are listed in the file's order and set by index") {
    const Param* lobe = registry().find("render.gate_lobe");
    REQUIRE(lobe);
    REQUIRE(lobe->choices.size() == 2);
    CHECK(lobe->choices[1].label == "smooth (Cauchy)");
    Settings s;
    lobe->setChoiceIndex(s, 1);
    CHECK(s.render.gateLobe == GateLobeChoice::CauchyIso);
    CHECK(lobe->choiceIndex(s) == 1);
}

TEST_CASE("JSON round-trips, and bad values change nothing") {
    Settings s;
    s.lens.shape = {true, 7, 15.0f, 0.2f};
    s.lens.texturePath = "dust.png";
    s.sensor = {"Custom", 30.0f, 15.0f};
    s.render.source.shape = SourceShape::Polygon;
    s.render.colour = {1.0f, 0.5f, 0.25f};
    s.render.quality.preset = QualityPreset::Custom;
    Settings back;
    REQUIRE(fromJson(toJson(s), back));
    CHECK(back == s);

    const Settings before = s;
    std::string error;
    CHECK_FALSE(setSetting(s, "render.starburst_engine", "laser", &error));
    CHECK(error == "unknown name \"laser\"");
    CHECK_FALSE(setSetting(s, "render.veil_spread", "wide", &error));
    CHECK(s == before);
}
