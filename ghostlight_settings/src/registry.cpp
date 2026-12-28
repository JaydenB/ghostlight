#include "ghostlight/settings/registry.h"

#include "bindings.h"
#include "ghostlight/settings/parameters_text.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>

namespace ghostlight::settings {

namespace {

template <class T>
T clampv(T v, T lo, T hi) {
    if (!(v == v)) return lo;  // NaN
    return std::clamp(v, lo, hi);
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t");
    const auto b = s.find_last_not_of(" \t");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::vector<std::string> split(const std::string& s, const std::string& sep) {
    std::vector<std::string> out;
    std::size_t at = 0;
    for (;;) {
        const auto next = s.find(sep, at);
        out.push_back(trim(s.substr(at, next - at)));
        if (next == std::string::npos) return out;
        at = next + sep.size();
    }
}

Condition parseCondition(const std::string& text) {
    using Op = Condition::Clause::Op;
    Condition c;
    if (trim(text).empty()) return c;
    for (const std::string& part : split(text, " and ")) {
        Condition::Clause clause;
        std::size_t at;
        if ((at = part.find(" == ")) != std::string::npos) {
            clause = {trim(part.substr(0, at)), Op::Is, {trim(part.substr(at + 4))}};
        } else if ((at = part.find(" != ")) != std::string::npos) {
            clause = {trim(part.substr(0, at)), Op::IsNot, {trim(part.substr(at + 4))}};
        } else if ((at = part.find(" in ")) != std::string::npos) {
            std::string list = trim(part.substr(at + 4));
            if (list.size() >= 2 && list.front() == '[' && list.back() == ']')
                list = list.substr(1, list.size() - 2);
            clause = {trim(part.substr(0, at)), Op::In, split(list, ",")};
        } else if (!part.empty() && part[0] == '!') {
            clause = {trim(part.substr(1)), Op::Off, {}};
        } else {
            clause = {part, Op::On, {}};
        }
        c.clauses.push_back(std::move(clause));
    }
    return c;
}

ParamType typeOf(const std::string& t) {
    static const std::map<std::string, ParamType> kTypes = {
        {"bool", ParamType::Bool},       {"int", ParamType::Int},
        {"float", ParamType::Float},     {"choice", ParamType::Choice},
        {"colour", ParamType::Colour},   {"text", ParamType::Text},
        {"path", ParamType::Path},       {"flare_type", ParamType::FlareType},
        {"override", ParamType::Override}};
    const auto it = kTypes.find(t);
    if (it == kTypes.end()) throw std::invalid_argument("unknown type \"" + t + "\"");
    return it->second;
}

// Whether the field the code ties to an id is the kind the file declares.
bool fits(const Param& p) {
    const auto& b = p.binding;
    switch (p.type) {
        case ParamType::Bool:
            return std::holds_alternative<detail::Getter<bool>>(b);
        case ParamType::Int:
            return std::holds_alternative<detail::Getter<int>>(b);
        case ParamType::Float:
            return std::holds_alternative<detail::Getter<float>>(b);
        case ParamType::Choice:
            return std::holds_alternative<detail::ChoiceRef>(b);
        case ParamType::Colour:
            return std::holds_alternative<detail::Getter<Colour>>(b);
        case ParamType::Text:
        case ParamType::Path:
            return std::holds_alternative<detail::Getter<std::string>>(b);
        case ParamType::FlareType:
            return std::holds_alternative<detail::Getter<FlareType>>(b);
        case ParamType::Override:
            return p.valueType == ParamType::Int
                       ? std::holds_alternative<detail::Getter<Override<int>>>(b)
                       : std::holds_alternative<detail::Getter<Override<float>>>(b);
    }
    return false;
}

class Loader {
public:
    Registry reg;
    std::vector<std::string> problems;

    void load() {
        const Json doc = Json::parse(
            generated::kParametersJson,
            generated::kParametersJson + generated::kParametersJsonSize, nullptr, true, true);
        for (const auto& [id, ref] : detail::bindings()) refs_[id] = ref;
        for (const auto& t : doc.at("tabs")) {
            Tab tab;
            tab.name = t.at("name").get<std::string>();
            tab.widget = t.value("widget", "");
            if (const auto s = t.find("sections"); s != t.end())
                for (const auto& sj : *s) tab.sections.push_back(section(sj));
            reg.tabs.push_back(std::move(tab));
        }
        for (const auto& [id, ref] : refs_)
            if (!used_.count(id))
                problems.push_back(id + ": the code has this setting; parameters.jsonc doesn't");
    }

private:
    std::map<std::string, detail::Ref> refs_;
    std::set<std::string> used_;

    Section section(const Json& j) {
        Section s;
        s.title = j.value("title", "");
        s.note = j.value("note", "");
        s.layout = j.value("layout", "");
        s.enabledWhen = parseCondition(j.value("enabled_when", ""));
        s.visibleWhen = parseCondition(j.value("visible_when", ""));
        if (const auto rows = j.find("rows"); rows != j.end())
            for (const auto& r : *rows) s.rows.push_back(row(r));
        return s;
    }

    Row row(const Json& j) {
        Row r;
        r.label = j.value("label", "");
        r.tip = j.value("tip", "");
        if (j.contains("id")) {
            r.kind = Row::Kind::Setting;
            r.param = param(j);
        } else if (j.contains("placeholder")) {
            r.kind = Row::Kind::Placeholder;
            const Json& v = j["placeholder"];
            r.placeholder = v.is_string() ? v.get<std::string>() : std::string();
        } else if (j.contains("widget")) {
            r.kind = Row::Kind::Widget;
            r.widget = j["widget"].get<std::string>();
            if (const auto s = j.find("settings"); s != j.end())
                for (const auto& p : *s) r.params.push_back(param(p));
        } else {
            r.kind = Row::Kind::Inline;
            for (const auto& p : j.at("inline")) r.params.push_back(param(p));
        }
        return r;
    }

    const Param* param(const Json& j) {
        Param p;
        p.id = j.at("id").get<std::string>();
        p.label = j.value("label", "");
        p.tip = j.value("tip", "");
        try {
            p.type = typeOf(j.at("type").get<std::string>());
        } catch (const std::exception& e) {
            problems.push_back(p.id + ": " + e.what());
        }
        if (p.type == ParamType::Override)
            p.valueType = j.value("value_type", "") == "int" ? ParamType::Int : ParamType::Float;
        if (const auto l = j.find("limits"); l != j.end()) {
            p.hasLimits = true;
            p.min = (*l)[0].get<double>();
            p.max = (*l)[1].get<double>();
        }
        if (const auto o = j.find("options"); o != j.end()) {
            p.options = o->get<std::vector<int>>();
            if (!p.hasLimits && !p.options.empty()) {
                p.hasLimits = true;
                p.min = *std::min_element(p.options.begin(), p.options.end());
                p.max = *std::max_element(p.options.begin(), p.options.end());
            }
        }
        p.sliderMin = p.min;
        p.sliderMax = p.max;
        if (const auto s = j.find("slider"); s != j.end()) {
            p.sliderMin = (*s)[0].get<double>();
            p.sliderMax = (*s)[1].get<double>();
        }
        p.format = j.value("format", p.type == ParamType::Int ? "%.0f" : "%.3f");
        p.step = j.value("step", 0.0);
        p.zeroOrAtLeast = j.value("zero_or_at_least", 0);
        p.lensValue = j.value("lens_value", "");
        p.fileTypes = j.value("file_types", "");
        p.whenDisabledShow = j.value("when_disabled_show", "");
        if (const auto s = j.find("set_on_change"); s != j.end())
            for (auto it = s->begin(); it != s->end(); ++it) p.setOnChange.emplace_back(it.key(), it.value());
        p.enabledWhen = parseCondition(j.value("enabled_when", ""));
        p.visibleWhen = parseCondition(j.value("visible_when", ""));
        if (const auto l = j.find("label_when"); l != j.end())
            for (auto it = l->begin(); it != l->end(); ++it)
                p.labelWhen.emplace_back(parseCondition(it.key()), it.value().get<std::string>());
        p.defaultValue = j.value("default", Json());

        const auto ref = refs_.find(p.id);
        if (ref == refs_.end()) {
            problems.push_back(p.id + ": parameters.jsonc has this setting; the code doesn't");
        } else {
            p.binding = ref->second;
            used_.insert(p.id);
            if (!fits(p)) problems.push_back(p.id + ": its \"type\" doesn't match the code's field");
        }
        if (const auto* c = std::get_if<detail::ChoiceRef>(&p.binding)) {
            std::set<std::string> code(c->names, c->names + c->count), file;
            for (const auto& item : j.at("choices")) {
                ChoiceItem ci{item.at("name").get<std::string>(), item.at("label").get<std::string>(), 0};
                const auto at = std::find(c->names, c->names + c->count, ci.name);
                if (at == c->names + c->count) {
                    problems.push_back(p.id + ": choice \"" + ci.name + "\" isn't in the code");
                    continue;
                }
                ci.value = static_cast<int>(at - c->names);
                file.insert(ci.name);
                p.choices.push_back(std::move(ci));
            }
            for (const auto& n : code)
                if (!file.count(n)) problems.push_back(p.id + ": choice \"" + n + "\" is missing from parameters.jsonc");
        }
        reg.params.push_back(std::move(p));
        return &reg.params.back();
    }
};

// The value at `path` (an id, or an id plus one part), or null.
Json valueAt(const std::string& path, const Settings& s) {
    const Registry& reg = registry();
    if (const Param* p = reg.find(path)) return p->get(s);
    const auto dot = path.rfind('.');
    if (dot == std::string::npos) return nullptr;
    if (const Param* p = reg.find(path.substr(0, dot))) {
        const Json whole = p->get(s);
        const auto it = whole.find(path.substr(dot + 1));
        if (it != whole.end()) return *it;
    }
    return nullptr;
}

}  // namespace

const Param* Registry::find(const std::string& id) const {
    for (const auto& p : params)
        if (p.id == id) return &p;
    return nullptr;
}

const Registry& registry() {
    static const Registry reg = [] {
        Loader l;
        try {
            l.load();
        } catch (const std::exception& e) {
            l.problems.push_back(std::string("parameters.jsonc: ") + e.what());
        }
        if (!l.problems.empty()) {
            std::ostringstream msg;
            msg << "ghostlight_settings: parameters.jsonc and the code disagree:";
            for (const auto& p : l.problems) msg << "\n  " << p;
            throw std::logic_error(msg.str());
        }
        return std::move(l.reg);
    }();
    return reg;
}

bool holds(const Condition& c, const Settings& s) {
    using Op = Condition::Clause::Op;
    for (const auto& clause : c.clauses) {
        const Json v = valueAt(clause.path, s);
        bool ok = false;
        switch (clause.op) {
            case Op::On:
                ok = v.is_boolean() && v.get<bool>();
                break;
            case Op::Off:
                ok = v.is_boolean() && !v.get<bool>();
                break;
            case Op::Is:
                ok = v.is_string() && v.get<std::string>() == clause.names[0];
                break;
            case Op::IsNot:
                ok = v.is_string() && v.get<std::string>() != clause.names[0];
                break;
            case Op::In:
                ok = v.is_string() && std::find(clause.names.begin(), clause.names.end(),
                                                v.get<std::string>()) != clause.names.end();
                break;
        }
        if (!ok) return false;
    }
    return true;
}

int Param::choiceIndex(const Settings& s) const {
    const auto* c = std::get_if<detail::ChoiceRef>(&binding);
    if (!c) return 0;
    const int v = c->get(s);
    for (std::size_t i = 0; i < choices.size(); ++i)
        if (choices[i].value == v) return static_cast<int>(i);
    return 0;
}

void Param::setChoiceIndex(Settings& s, int index) const {
    const auto* c = std::get_if<detail::ChoiceRef>(&binding);
    if (c && index >= 0 && index < static_cast<int>(choices.size())) c->set(s, choices[index].value);
}

namespace {

// Reads `key` into `out` when present; a wrong type throws.
template <class T>
void readPart(const Json& j, const char* key, T& out) {
    if (const auto it = j.find(key); it != j.end()) out = it->template get<T>();
}

struct GetVisit {
    const Settings& s;
    Json operator()(std::monostate) const { return nullptr; }
    Json operator()(const detail::ChoiceRef& c) const {
        const int v = c.get(s);
        return v >= 0 && v < c.count ? Json(c.names[v]) : Json(c.names[0]);
    }
    Json operator()(detail::Getter<FlareType> g) const {
        const FlareType& f = *g(const_cast<Settings&>(s));
        return {{"on", f.on}, {"solo", f.solo}, {"gain", f.gain}};
    }
    Json operator()(detail::Getter<Override<float>> g) const {
        const auto& o = *g(const_cast<Settings&>(s));
        return {{"on", o.on}, {"value", o.value}};
    }
    Json operator()(detail::Getter<Override<int>> g) const {
        const auto& o = *g(const_cast<Settings&>(s));
        return {{"on", o.on}, {"value", o.value}};
    }
    template <class T>
    Json operator()(detail::Getter<T> g) const {
        return *g(const_cast<Settings&>(s));
    }
};

struct SetVisit {
    Settings& s;
    const Json& v;
    void operator()(std::monostate) const {}
    void operator()(const detail::ChoiceRef& c) const {
        const std::string name = v.get<std::string>();
        const auto at = std::find(c.names, c.names + c.count, name);
        if (at == c.names + c.count) throw UnknownName("unknown name \"" + name + "\"");
        c.set(s, static_cast<int>(at - c.names));
    }
    void operator()(detail::Getter<FlareType> g) const {
        FlareType& f = *g(s);
        readPart(v, "on", f.on);
        readPart(v, "solo", f.solo);
        readPart(v, "gain", f.gain);
    }
    void operator()(detail::Getter<Override<float>> g) const {
        auto& o = *g(s);
        readPart(v, "on", o.on);
        readPart(v, "value", o.value);
    }
    void operator()(detail::Getter<Override<int>> g) const {
        auto& o = *g(s);
        readPart(v, "on", o.on);
        readPart(v, "value", o.value);
    }
    template <class T>
    void operator()(detail::Getter<T> g) const {
        *g(s) = v.get<T>();
    }
};

}  // namespace

Json Param::get(const Settings& s) const {
    return std::visit(GetVisit{s}, binding);
}


void Param::set(Settings& s, const Json& v) const {
    std::visit(SetVisit{s, v}, binding);
}

namespace {

int clampInt(int v, const Param& p) {
    if (!p.options.empty()) {
        // Snap to the nearest; a tie goes to the first listed.
        int best = p.options[0];
        for (int o : p.options)
            if (std::abs(o - v) < std::abs(best - v)) best = o;
        return best;
    }
    v = clampv(v, static_cast<int>(p.min), static_cast<int>(p.max));
    if (p.zeroOrAtLeast > 0 && v > 0 && v < p.zeroOrAtLeast) v = p.zeroOrAtLeast;
    return v;
}

float clampFloat(float v, const Param& p) {
    return clampv(v, static_cast<float>(p.min), static_cast<float>(p.max));
}

}  // namespace

void Param::clamp(Settings& s) const {
    if (!hasLimits) return;
    if (int* v = ref<int>(s)) *v = clampInt(*v, *this);
    if (float* v = ref<float>(s)) *v = clampFloat(*v, *this);
    if (Colour* c = ref<Colour>(s))
        for (float& v : *c) v = clampFloat(v, *this);
    if (FlareType* f = ref<FlareType>(s)) f->gain = clampFloat(f->gain, *this);
    if (auto* o = ref<Override<float>>(s)) o->value = clampFloat(o->value, *this);
    if (auto* o = ref<Override<int>>(s)) o->value = clampInt(o->value, *this);
}

const std::string& Param::labelFor(const Settings& s) const {
    for (const auto& [when, text] : labelWhen)
        if (holds(when, s)) return text;
    return label;
}

}  // namespace ghostlight::settings
