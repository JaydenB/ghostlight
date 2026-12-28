#pragma once

// The registry: parameters.jsonc, read once, with each setting tied to its
// field in Settings. Hosts walk it to draw their controls (the Designer's
// System Properties, later the Nuke knobs and OpenFX parameters), and
// settings_json.h saves, loads and range-limits through it.

#include "ghostlight/settings/types.h"

#include "nlohmann/json.hpp"

#include <array>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ghostlight::settings {

using Json = nlohmann::json;
using Colour = std::array<float, 3>;

enum class ParamType { Bool, Int, Float, Choice, Colour, Text, Path, FlareType, Override };

// "enabled_when" and friends: every clause must hold.
struct Condition {
    struct Clause {
        enum class Op { On, Off, Is, IsNot, In };
        std::string path;  // a setting's id, or id.on / id.solo for a flare type or override
        Op op = Op::On;
        std::vector<std::string> names;  // Is / IsNot: one; In: several
    };
    std::vector<Clause> clauses;
    bool empty() const { return clauses.empty(); }
};

struct ChoiceItem {
    std::string name;   // saved
    std::string label;  // shown
    int value = 0;      // the enum's value
};

// A thrown "unknown name" for a choice: fromJson reports it as the error.
struct UnknownName : std::runtime_error {
    using std::runtime_error::runtime_error;
};

namespace detail {
template <class T>
using Getter = T* (*)(Settings&);
struct ChoiceRef {
    int (*get)(const Settings&);
    void (*set)(Settings&, int);
    const char* const* names;  // in enum order
    int count;
};
using Ref = std::variant<std::monostate, Getter<bool>, Getter<int>, Getter<float>,
                         Getter<std::string>, Getter<Colour>, Getter<FlareType>,
                         Getter<Override<float>>, Getter<Override<int>>, ChoiceRef>;
}  // namespace detail

// One setting, as parameters.jsonc declares it.
struct Param {
    std::string id;
    std::string label;
    std::string tip;
    ParamType type = ParamType::Bool;
    ParamType valueType = ParamType::Float;  // an override's value: Int or Float
    bool hasLimits = false;
    double min = 0.0, max = 0.0;              // brought back inside these
    double sliderMin = 0.0, sliderMax = 0.0;  // the slider's range
    std::string format;
    double step = 0.0;  // per pixel of dragging; 0 = the host's choice
    int zeroOrAtLeast = 0;
    std::vector<int> options;
    std::vector<ChoiceItem> choices;  // in the order shown
    std::string lensValue;
    std::string fileTypes;
    std::vector<std::pair<std::string, Json>> setOnChange;
    std::string whenDisabledShow;
    Condition enabledWhen;
    Condition visibleWhen;
    std::vector<std::pair<Condition, std::string>> labelWhen;
    Json defaultValue;

    // The field, or null when the setting isn't of that type.
    template <class T>
    T* ref(Settings& s) const {
        const auto* g = std::get_if<detail::Getter<T>>(&binding);
        return g ? (*g)(s) : nullptr;
    }
    template <class T>
    const T* ref(const Settings& s) const {
        return ref<T>(const_cast<Settings&>(s));
    }
    // A choice's current item, as an index into `choices`.
    int choiceIndex(const Settings& s) const;
    void setChoiceIndex(Settings& s, int index) const;

    // The value as saved. `set` reads a saved value: a wrong type throws
    // nlohmann's error, an unknown choice name UnknownName. A flare type or
    // override may name only some of its parts.
    Json get(const Settings& s) const;
    void set(Settings& s, const Json& value) const;
    // Brings the value inside its limits (and onto its options).
    void clamp(Settings& s) const;
    // The label, after "label_when".
    const std::string& labelFor(const Settings& s) const;

    detail::Ref binding;
};

struct Row {
    enum class Kind { Setting, Placeholder, Widget, Inline };
    Kind kind = Kind::Setting;
    const Param* param = nullptr;  // Setting
    std::string label;             // Placeholder, Widget, Inline
    std::string tip;
    std::string placeholder;  // the greyed value; empty in a flare_types section
    std::string widget;
    std::vector<const Param*> params;  // a Widget's settings, an Inline row's items
};

struct Section {
    std::string title;
    std::string note;
    std::string layout;  // "" or "flare_types"
    Condition enabledWhen;
    Condition visibleWhen;
    std::vector<Row> rows;
};

struct Tab {
    std::string name;
    std::string widget;  // a tab the host draws by hand
    std::vector<Section> sections;
};

struct Registry {
    std::deque<Param> params;  // every setting, in file order
    std::vector<Tab> tabs;
    const Param* find(const std::string& id) const;
};

// The registry from the parameters.jsonc baked into this build. Throws
// std::logic_error, listing every problem, if the file and the code disagree
// (an id with no field, a field with no id, a type or choice mismatch).
const Registry& registry();

// Whether `c` holds for `s` (an empty condition always does).
bool holds(const Condition& c, const Settings& s);

}  // namespace ghostlight::settings
